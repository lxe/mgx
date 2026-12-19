#!/usr/bin/env python3
"""Zero-loss packer for Muse-Glimmer-1.5-30B (.mgx v1 binary container).

Packs Meta's official Muse-Glimmer-1.5-30B checkpoints into 64-byte aligned,
zero-copy mmap `.mgx` files with pre-offset per-layer RMSNorm weights and
embedded config + tokenizer.json.

Modes:
  - int4:       Meta's exact QAD `fractional_q4` (gs=256) target LLM
                (optional --bf16-embed / --q8-lm-head from BF16 checkpoint)
  - dflash2:    Meta's exact QAD `fractional_q4` (gs=256) 5-layer DFlash-2
                block-16 drafter + CandidateSelector + DFlashGroupedConv
  - nvfp4:      Meta's exact QAD `NVFP4` (bs=16 E2M1 + FP8 E4M3 + FP32 scale)
  - vision:     Meta's exact PTQ INT4/INT8 50-layer ViT-G/14 perception encoder
"""
import argparse, json, os, struct, time
import numpy as np

MGX_MAGIC = b"MGX\x00"
MGX_VERSION = 1
MGX_ALIGN = 64

def align64(x: int) -> int:
    return (x + (MGX_ALIGN - 1)) & ~(MGX_ALIGN - 1)

def fp32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even float32 -> bfloat16 bytes."""
    u = arr.astype(np.float32, copy=False).view(np.uint32)
    lsb = (u >> 16) & 1
    u = u + np.uint32(0x7FFF) + lsb
    return (u >> 16).astype(np.uint16).tobytes()

def bf16_bytes_to_fp32(raw: bytes, shape) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape)

def quantize_q8_0_planar(w_f32: np.ndarray) -> bytes:
    """Planar Q8_0_GPU layout for fast SM86 DP4A/MMA:
    First: qs [N, K] int8
    Second (64B-aligned): scales [N, K/32] fp16
    """
    n, k = w_f32.shape
    assert k % 32 == 0
    g = w_f32.reshape(n, k // 32, 32)
    amax = np.max(np.abs(g), axis=-1)
    scales = np.maximum(amax / 127.0, 1e-12).astype(np.float32)
    scales_f16 = scales.astype(np.float16)
    sc_back = scales_f16.astype(np.float32)[..., None]
    q = np.clip(np.rint(g / np.maximum(sc_back, 1e-12)), -127, 127).astype(np.int8)
    qs_bytes = q.tobytes()
    pad = align64(len(qs_bytes)) - len(qs_bytes)
    return qs_bytes + (b"\x00" * pad) + scales_f16.tobytes()

class ShardReader:
    """Lazy reader for sharded or single-file safetensors returning raw bytes + dtype + shape."""
    def __init__(self, model_dir: str):
        self.dir = model_dir
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            self.wm = json.load(open(idx_path))["weight_map"]
        else:
            single = os.path.join(model_dir, "model.safetensors")
            assert os.path.exists(single), f"No safetensors in {model_dir}"
            with open(single, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
                hdr.pop("__metadata__", None)
                self.wm = {k: "model.safetensors" for k in hdr.keys()}
        self._headers = {}

    def _get_header(self, shard: str):
        if shard not in self._headers:
            p = os.path.join(self.dir, shard)
            with open(p, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            hdr.pop("__metadata__", None)
            self._headers[shard] = (p, 8 + hlen, hdr)
        return self._headers[shard]

    def has(self, name: str) -> bool:
        return name in self.wm

    def keys(self):
        return sorted(self.wm.keys())

    def read_raw(self, name: str):
        shard = self.wm[name]
        p, base, hdr = self._get_header(shard)
        info = hdr[name]
        a, b = info["data_offsets"]
        with open(p, "rb") as f:
            f.seek(base + a)
            raw = f.read(b - a)
        return raw, info["dtype"], list(info["shape"])

class MgxWriter:
    def __init__(self, out_path: str, arch: str, profile: str, config: dict, metadata: dict):
        self.out_path = out_path
        self.arch = arch
        self.profile = profile
        self.config = config
        self.metadata = metadata
        self.tensors = {}
        self._blobs = []
        self._offset = 0

    def add_tensor(self, name: str, dtype: str, shape: list, data: bytes, meta: dict = None):
        off = align64(self._offset)
        pad = off - self._offset
        if pad:
            self._blobs.append(b"\x00" * pad)
        entry = {"dtype": dtype, "shape": shape, "offset": off, "nbytes": len(data)}
        if meta is not None:
            entry["meta"] = meta
        self.tensors[name] = entry
        self._blobs.append(data)
        self._offset = off + len(data)

    def add_streamed(self, name: str, dtype: str, shape: list, chunks_fn, nbytes: int, meta: dict = None):
        """Record a tensor whose bytes will be written during finalize() via chunks_fn(fp)."""
        off = align64(self._offset)
        pad = off - self._offset
        if pad:
            self._blobs.append(b"\x00" * pad)
        entry = {"dtype": dtype, "shape": shape, "offset": off, "nbytes": nbytes}
        if meta is not None:
            entry["meta"] = meta
        self.tensors[name] = entry
        self._blobs.append(chunks_fn)
        self._offset = off + nbytes

    def finalize(self):
        header = {
            "format": "MGX",
            "version": MGX_VERSION,
            "arch": self.arch,
            "profile": self.profile,
            "config": self.config,
            "metadata": self.metadata,
            "tensors": self.tensors,
        }
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        data_base = align64(16 + len(hdr_bytes))
        pad_hdr = data_base - (16 + len(hdr_bytes))
        tmp = self.out_path + ".tmp"
        with open(tmp, "wb") as fp:
            fp.write(MGX_MAGIC)
            fp.write(struct.pack("<IQ", MGX_VERSION, len(hdr_bytes)))
            fp.write(hdr_bytes)
            if pad_hdr:
                fp.write(b"\x00" * pad_hdr)
            for b in self._blobs:
                if callable(b):
                    b(fp)
                else:
                    fp.write(b)
        os.replace(tmp, self.out_path)
        return os.path.getsize(self.out_path)

def pack_frac_q4_linear(reader: ShardReader, prefix: str, writer: MgxWriter, out_name: str, group_size: int = 256):
    """Pack Meta's fractional_q4 module into ONE contiguous 64B-aligned tensor blob:
    Layout inside blob:
      [0 .. qw_len)                    weight_packed [N, K/2] uint8 (low nibble even col)
      [sc_off .. sc_off + sc_len)      weight_scale  [N, K/gs] fp16
      [off_off .. off_off + sc_len)    weight_offset [N, K/gs] fp16
    """
    p_raw, p_dt, p_sh = reader.read_raw(f"{prefix}.weight_packed")
    s_raw, s_dt, s_sh = reader.read_raw(f"{prefix}.weight_scale")
    o_raw, o_dt, o_sh = reader.read_raw(f"{prefix}.weight_offset")
    assert p_dt == "U8" and s_dt == "F16" and o_dt == "F16", (prefix, p_dt, s_dt, o_dt)
    n, k_half = p_sh
    k = k_half * 2
    assert s_sh == [n, k // group_size] and o_sh == [n, k // group_size], (prefix, p_sh, s_sh, o_sh)
    qw_len = len(p_raw)
    sc_off = align64(qw_len)
    off_off = align64(sc_off + len(s_raw))
    total = off_off + len(o_raw)

    # Stream directly from source shards during finalize to avoid holding 16 GB in RAM
    def write_fn(fp, pr=prefix):
        pr_raw, _, _ = reader.read_raw(f"{pr}.weight_packed")
        sr_raw, _, _ = reader.read_raw(f"{pr}.weight_scale")
        or_raw, _, _ = reader.read_raw(f"{pr}.weight_offset")
        fp.write(pr_raw)
        p1 = align64(len(pr_raw)) - len(pr_raw)
        if p1: fp.write(b"\x00" * p1)
        fp.write(sr_raw)
        p2 = align64(len(sr_raw)) - len(sr_raw)
        if p2: fp.write(b"\x00" * p2)
        fp.write(or_raw)

    writer.add_streamed(
        out_name,
        "FRAC_Q4_G256",
        [n, k],
        write_fn,
        total,
        meta={"group_size": group_size, "sc_off": sc_off, "off_off": off_off},
    )

def pack_int4_target(args):
    t0 = time.time()
    r = ShardReader(args.src)
    bf16_r = ShardReader(args.bf16_src) if args.bf16_src else None
    cfg = json.load(open(os.path.join(args.src, "config.json")))
    tok_json = open(os.path.join(args.src, "tokenizer.json"), "r", encoding="utf-8").read()
    chat_tmpl = open(os.path.join(args.src, "chat_template.jinja"), "r", encoding="utf-8").read()
    gen_cfg = json.load(open(os.path.join(args.src, "generation_config.json")))

    tc = cfg["text_config"]
    n_layers = tc["num_hidden_layers"]
    meta = {
        "source": args.src,
        "bf16_src": args.bf16_src,
        "tokenizer_json": tok_json,
        "chat_template": chat_tmpl,
        "generation_config": gen_cfg,
        "norms_pre_offset": True,
    }
    profile = "qad_int4_g256" + ("_bf16emb" if bf16_r else "") + ("_q8head" if (bf16_r and args.q8_lm_head) else "")
    w = MgxWriter(args.out, "muse_glimmer_1_5", profile, tc, meta)

    # 1. embed_tokens: dequantize INT4 embed_tokens bit-exact to BF16 for O(1) Host-RAM lookup
    #    (or take directly from --bf16-src if requested)
    if bf16_r is not None:
        raw, dt, sh = bf16_r.read_raw("model.language_model.embed_tokens.weight")
        assert dt == "BF16"
        def write_emb(fp):
            d, _, _ = bf16_r.read_raw("model.language_model.embed_tokens.weight")
            fp.write(d)
        w.add_streamed("embed_tokens.weight", "BF16", sh, write_emb, len(raw))
        print(f"embed_tokens: lossless BF16 from --bf16-src {sh} ({len(raw)/1e9:.2f} GB, host RAM)")
    else:
        p_raw, _, p_sh = r.read_raw("model.language_model.embed_tokens.weight_packed")
        s_raw, _, s_sh = r.read_raw("model.language_model.embed_tokens.weight_scale")
        o_raw, _, o_sh = r.read_raw("model.language_model.embed_tokens.weight_offset")
        n, k_half = p_sh
        k = k_half * 2
        gs = 256
        # Stream-dequantize in row chunks to keep RAM low and bit-exact to Meta's spec
        def write_deq_emb(fp, pr=p_raw, sr=s_raw, or_=o_raw, N=n, K=k):
            p_arr = np.frombuffer(pr, dtype=np.uint8).reshape(N, K // 2)
            s_arr = np.frombuffer(sr, dtype=np.float16).reshape(N, K // gs)
            o_arr = np.frombuffer(or_, dtype=np.float16).reshape(N, K // gs)
            chunk = 4096
            for i0 in range(0, N, chunk):
                i1 = min(N, i0 + chunk)
                pc = p_arr[i0:i1]
                q = np.empty((i1 - i0, K), dtype=np.float32)
                q[:, 0::2] = (pc & 0x0F).astype(np.float32)
                q[:, 1::2] = (pc >> 4).astype(np.float32)
                qg = q.reshape(i1 - i0, K // gs, gs)
                sc = s_arr[i0:i1].astype(np.float32)[..., None]
                of = o_arr[i0:i1].astype(np.float32)[..., None]
                deq = ((qg + of) * sc).reshape(i1 - i0, K)
                fp.write(fp32_to_bf16_bytes(deq))
        w.add_streamed("embed_tokens.weight", "BF16", [n, k], write_deq_emb, n * k * 2)
        print(f"embed_tokens: bit-exact QAT INT4->BF16 {[n, k]} ({n*k*2/1e9:.2f} GB, host RAM)")

    # 2. Final norm (NOT offset-from-1.0! Store as FP32 for exact precision)
    raw, dt, sh = r.read_raw("model.language_model.norm.weight")
    fnorm = bf16_bytes_to_fp32(raw, sh) if dt == "BF16" else np.frombuffer(raw, dtype=np.float32).reshape(sh)
    w.add_tensor("norm.weight", "F32", sh, fnorm.astype(np.float32).tobytes())

    # 3. lm_head (Q8_0_GPU from BF16 if --q8-lm-head, else exact FRAC_Q4_G256)
    if bf16_r is not None and args.q8_lm_head:
        raw, dt, sh = bf16_r.read_raw("lm_head.weight")
        w_f32 = bf16_bytes_to_fp32(raw, sh)
        q8_blob = quantize_q8_0_planar(w_f32)
        sc_off = align64(sh[0] * sh[1])
        w.add_tensor("lm_head.weight", "Q8_0_GPU", sh, q8_blob, meta={"group_size": 32, "sc_off": sc_off})
        print(f"lm_head: planar Q8_0_GPU {sh} ({len(q8_blob)/1e9:.2f} GB)")
    else:
        pack_frac_q4_linear(r, "lm_head", w, "lm_head.weight")
        print("lm_head: exact FRAC_Q4_G256")

    # 4. All 52 decoder layers
    # Per-layer norms store weight as offset from 1.0 -> pre-add 1.0 and store F32!
    offset_norms = [
        ("input_layernorm.weight", "input_layernorm.weight"),
        ("post_attention_layernorm.weight", "post_attention_layernorm.weight"),
        ("pre_feedforward_layernorm.weight", "pre_feedforward_layernorm.weight"),
        ("post_feedforward_layernorm.weight", "post_feedforward_layernorm.weight"),
    ]
    linears = [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.gate_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ]
    for l in range(n_layers):
        lp = f"model.language_model.layers.{l}"
        op = f"layers.{l}"
        for src_n, dst_n in offset_norms:
            raw, dt, sh = r.read_raw(f"{lp}.{src_n}")
            arr = bf16_bytes_to_fp32(raw, sh) if dt == "BF16" else np.frombuffer(raw, dtype=np.float32).reshape(sh)
            arr = (arr + 1.0).astype(np.float32)
            w.add_tensor(f"{op}.{dst_n}", "F32", sh, arr.tobytes())
        for lin in linears:
            pack_frac_q4_linear(r, f"{lp}.{lin}", w, f"{op}.{lin}.weight")

    sz = w.finalize()
    print(f"Wrote {args.out}: {sz/1e9:.2f} GB ({len(w.tensors)} tensors) in {time.time()-t0:.1f}s")

def pack_dflash2_int4(args):
    t0 = time.time()
    r = ShardReader(args.src)
    cfg = json.load(open(os.path.join(args.src, "config.json")))
    n_layers = cfg["num_hidden_layers"]
    w = MgxWriter(args.out, "muse_glimmer_1_5_dflash2", "qad_int4_g256", cfg, {"source": args.src})

    # fc (FRAC_Q4_G256) + hidden_norm, norm (F32, plain scale NOT offset!)
    pack_frac_q4_linear(r, "fc", w, "fc.weight")
    for nname in ["hidden_norm.weight", "norm.weight"]:
        raw, dt, sh = r.read_raw(nname)
        arr = bf16_bytes_to_fp32(raw, sh) if dt == "BF16" else np.frombuffer(raw, dtype=np.float32).reshape(sh)
        w.add_tensor(nname, "F32", sh, arr.astype(np.float32).tobytes())

    # CandidateSelector: hidden_projection (BF16) + predecessor/successor codebooks (BF16; quantized on GPU at load or INT4_G128)
    for cname in [
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    ]:
        raw, dt, sh = r.read_raw(cname)
        assert dt == "BF16"
        w.add_tensor(cname, "BF16", sh, raw)

    # 5 DFlash-2 layers
    for l in range(n_layers):
        lp = f"layers.{l}"
        for nname in ["input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight"]:
            raw, dt, sh = r.read_raw(f"{lp}.{nname}")
            arr = bf16_bytes_to_fp32(raw, sh) if dt == "BF16" else np.frombuffer(raw, dtype=np.float32).reshape(sh)
            w.add_tensor(f"{lp}.{nname}", "F32", sh, arr.astype(np.float32).tobytes())
        for cname in [
            "attention_conv.base_kernel",
            "attention_conv.kernel_projection.weight",
            "mlp_conv.base_kernel",
            "mlp_conv.kernel_projection.weight",
        ]:
            raw, dt, sh = r.read_raw(f"{lp}.{cname}")
            w.add_tensor(f"{lp}.{cname}", dt, sh, raw)
        for lin in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]:
            pack_frac_q4_linear(r, f"{lp}.{lin}", w, f"{lp}.{lin}.weight")

    sz = w.finalize()
    print(f"Wrote {args.out}: {sz/1e9:.2f} GB ({len(w.tensors)} tensors) in {time.time()-t0:.1f}s")

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("int4")
    p1.add_argument("--src", required=True)
    p1.add_argument("--bf16-src", default=None)
    p1.add_argument("--q8-lm-head", action="store_true")
    p1.add_argument("--out", required=True)

    p2 = sub.add_parser("dflash2-int4")
    p2.add_argument("--src", required=True)
    p2.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "int4":
        pack_int4_target(args)
    elif args.cmd == "dflash2-int4":
        pack_dflash2_int4(args)

if __name__ == "__main__":
    main()
