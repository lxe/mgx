#!/usr/bin/env python3
"""Exact BF16 Teacher vs QAD INT4 (W4A8 & W4A16) vs QAD NVFP4 KL Divergence evaluation.

Streams each of the 52 layers of Muse-Glimmer-1.5-30B on GPU so all 3 official Meta checkpoints
(BF16, INT4, NVFP4) run cleanly on a single 32 GB GPU with exact math and zero approximation.
Computes mean KL(BF16 || quant), Top-1 agreement, and Perplexity across a multi-domain corpus
(Python code, 3D math, structured tool-call JSON, and technical prose).
"""
import json, math, os, struct, time
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

MODELS_DIR = os.environ.get("MGX_MODELS_DIR", "./models/muse-glimmer-1.5")
FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


class SafetensorsReader:
    def __init__(self, model_dir: str):
        self.dir = model_dir
        self.wm = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
        self._hdrs = {}
        self._fps = {}

    def _get(self, shard: str):
        if shard not in self._hdrs:
            p = os.path.join(self.dir, shard)
            fp = open(p, "rb")
            hlen = struct.unpack("<Q", fp.read(8))[0]
            hdr = json.loads(fp.read(hlen))
            hdr.pop("__metadata__", None)
            self._hdrs[shard] = (8 + hlen, hdr)
            self._fps[shard] = fp
        return self._fps[shard], self._hdrs[shard]

    def read_tensor(self, name: str, device="cuda") -> torch.Tensor:
        shard = self.wm[name]
        fp, (base, hdr) = self._get(shard)
        info = hdr[name]
        a, b = info["data_offsets"]
        fp.seek(base + a)
        raw = fp.read(b - a)
        dt = info["dtype"]
        sh = info["shape"]
        if dt == "BF16":
            arr = np.frombuffer(raw, dtype=np.uint16).copy().reshape(sh)
            return torch.from_numpy(arr).view(torch.bfloat16).to(device)
        if dt == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(sh)
            return torch.from_numpy(arr).to(device)
        if dt == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).copy().reshape(sh)
            return torch.from_numpy(arr).to(device)
        if dt == "U8":
            arr = np.frombuffer(raw, dtype=np.uint8).copy().reshape(sh)
            return torch.from_numpy(arr).to(device)
        if dt == "F8_E4M3":
            arr = np.frombuffer(raw, dtype=np.uint8).copy().reshape(sh)
            return torch.from_numpy(arr).view(torch.float8_e4m3fn).to(device)
        raise ValueError(f"Unsupported dtype {dt} for {name}")


def rms_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if w is not None:
        y = y * w.float()
    return y.to(torch.bfloat16)


def apply_rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    half = x.shape[-1] // 2
    inv = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    ang = positions.float()[:, None] * inv[None, :]
    cs, sn = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]
    xf = x.float()
    return torch.cat([xf[..., :half] * cs - xf[..., half:] * sn,
                      xf[..., half:] * cs + xf[..., :half] * sn], dim=-1).to(x.dtype)


def deq_frac_q4_rows(r: SafetensorsReader, prefix: str, r0: int, r1: int, device="cuda") -> torch.Tensor:
    p = r.read_tensor(f"{prefix}.weight_packed", "cpu")[r0:r1].to(device)
    sc = r.read_tensor(f"{prefix}.weight_scale", "cpu")[r0:r1].to(device).float().unsqueeze(-1)
    of = r.read_tensor(f"{prefix}.weight_offset", "cpu")[r0:r1].to(device).float().unsqueeze(-1)
    n, kh = p.shape
    k = kh * 2
    q = torch.empty((n, k), device=device, dtype=torch.bfloat16)
    q[:, 0::2] = (p & 0x0F).to(torch.bfloat16)
    q[:, 1::2] = (p >> 4).to(torch.bfloat16)
    return ((q.reshape(n, k // 256, 256).float() + of) * sc).reshape(n, k).to(torch.bfloat16)


def deq_nvfp4_rows(r: SafetensorsReader, prefix: str, r0: int, r1: int, lut: torch.Tensor, device="cuda") -> torch.Tensor:
    p = r.read_tensor(f"{prefix}.weight", "cpu")[r0:r1].to(device)
    sc = r.read_tensor(f"{prefix}.weight_scale", "cpu")[r0:r1].to(device).float().unsqueeze(-1)
    sc2 = r.read_tensor(f"{prefix}.weight_scale_2", device).float().reshape(1, 1, 1)
    n, kh = p.shape
    k = kh * 2
    q = torch.empty((n, k), device=device, dtype=torch.bfloat16)
    q[:, 0::2] = lut[(p & 0x0F).long()].to(torch.bfloat16)
    q[:, 1::2] = lut[(p >> 4).long()].to(torch.bfloat16)
    return (q.reshape(n, k // 16, 16).float() * sc * sc2).reshape(n, k).to(torch.bfloat16)


def deq_frac_q4(r: SafetensorsReader, prefix: str, device="cuda") -> torch.Tensor:
    p = r.read_tensor(f"{prefix}.weight_packed", device)
    sc = r.read_tensor(f"{prefix}.weight_scale", device).float().unsqueeze(-1)
    of = r.read_tensor(f"{prefix}.weight_offset", device).float().unsqueeze(-1)
    n, kh = p.shape
    k = kh * 2
    q = torch.empty((n, k), device=device, dtype=torch.float32)
    q[:, 0::2] = (p & 0x0F).float()
    q[:, 1::2] = (p >> 4).float()
    return ((q.reshape(n, k // 256, 256) + of) * sc).reshape(n, k).to(torch.bfloat16)


def deq_nvfp4(r: SafetensorsReader, prefix: str, lut: torch.Tensor, device="cuda") -> torch.Tensor:
    p = r.read_tensor(f"{prefix}.weight", device)
    sc = r.read_tensor(f"{prefix}.weight_scale", device).float().unsqueeze(-1)  # [N, K/16, 1]
    sc2 = r.read_tensor(f"{prefix}.weight_scale_2", device).float().reshape(1, 1, 1)
    n, kh = p.shape
    k = kh * 2
    q = torch.empty((n, k), device=device, dtype=torch.float32)
    q[:, 0::2] = lut[(p & 0x0F).long()]
    q[:, 1::2] = lut[(p >> 4).long()]
    # NVFP4: effective weight = e2m1 * e4m3_block_scale * fp32_global_scale
    return (q.reshape(n, k // 16, 16) * sc * sc2).reshape(n, k).to(torch.bfloat16)


def lin(x: torch.Tensor, w: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "w4a8":
        xf = x.float()
        sc = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
        xq = torch.clamp(torch.round(xf / sc), -127, 127) * sc
        return F.linear(xq.to(torch.bfloat16), w)
    return F.linear(x, w)


@torch.no_grad()
def run_checkpoint(model_dir: str, kind: str, ids: torch.Tensor, device="cuda") -> torch.Tensor:
    t0 = time.time()
    r = SafetensorsReader(model_dir)
    cfg = json.load(open(os.path.join(model_dir, "config.json")))["text_config"]
    lut = FP4_LUT.to(device)

    T = ids.shape[0]
    pos = torch.arange(T, device=device)
    n_q, n_kv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    scale = 3.87 / math.sqrt(hd)
    eps = cfg["rms_norm_eps"]
    post_eps = 1e-8
    out_mult = cfg["output_multiplier"]

    # Embeddings
    if kind == "bf16":
        emb_w = r.read_tensor("model.language_model.embed_tokens.weight", "cpu")
        h = emb_w[ids.cpu()].to(device)
        del emb_w
    elif kind in ("int4_w4a8", "int4_w4a16"):
        # Dequantize only the needed rows on CPU to save VRAM!
        p = r.read_tensor("model.language_model.embed_tokens.weight_packed", "cpu")[ids.cpu()].to(device)
        sc = r.read_tensor("model.language_model.embed_tokens.weight_scale", "cpu")[ids.cpu()].to(device).float().unsqueeze(-1)
        of = r.read_tensor("model.language_model.embed_tokens.weight_offset", "cpu")[ids.cpu()].to(device).float().unsqueeze(-1)
        k = p.shape[1] * 2
        q = torch.empty((T, k), device=device, dtype=torch.float32)
        q[:, 0::2] = (p & 0x0F).float()
        q[:, 1::2] = (p >> 4).float()
        h = ((q.reshape(T, k // 256, 256) + of) * sc).reshape(T, k).to(torch.bfloat16)
    elif kind == "nvfp4":
        p = r.read_tensor("model.language_model.embed_tokens.weight", "cpu")[ids.cpu()].to(device)
        sc = r.read_tensor("model.language_model.embed_tokens.weight_scale", "cpu")[ids.cpu()].to(device).float().unsqueeze(-1)
        sc2 = r.read_tensor("model.language_model.embed_tokens.weight_scale_2", device).float().reshape(1, 1, 1)
        k = p.shape[1] * 2
        q = torch.empty((T, k), device=device, dtype=torch.float32)
        q[:, 0::2] = lut[(p & 0x0F).long()]
        q[:, 1::2] = lut[(p >> 4).long()]
        h = (q.reshape(T, k // 16, 16) * sc * sc2).reshape(T, k).to(torch.bfloat16)

    h = rms_norm(h, None, eps)
    lmode = "w4a8" if kind == "int4_w4a8" else "bf16"

    def load_w(pref):
        if kind == "bf16":
            return r.read_tensor(f"{pref}.weight", device)
        if kind in ("int4_w4a8", "int4_w4a16"):
            return deq_frac_q4(r, pref, device)
        return deq_nvfp4(r, pref, lut, device)

    for l in range(cfg["num_hidden_layers"]):
        lp = f"model.language_model.layers.{l}"
        is_sliding = (l % 4 != 3)
        in_w = r.read_tensor(f"{lp}.input_layernorm.weight", device).float() + 1.0
        xn = rms_norm(h, in_w, eps)
        q = lin(xn, load_w(f"{lp}.self_attn.q_proj"), lmode).view(T, n_q, hd)
        k = lin(xn, load_w(f"{lp}.self_attn.k_proj"), lmode).view(T, n_kv, hd)
        v = lin(xn, load_w(f"{lp}.self_attn.v_proj"), lmode).view(T, n_kv, hd)
        g = lin(xn, load_w(f"{lp}.self_attn.gate_proj"), lmode).view(T, n_q * hd)
        q = rms_norm(q, None, eps)
        k = rms_norm(k, None, eps)
        if is_sliding:
            q = apply_rope(q, pos, 500000.0)
            k = apply_rope(k, pos, 500000.0)
        k_exp = k.repeat_interleave(n_q // n_kv, dim=1)
        v_exp = v.repeat_interleave(n_q // n_kv, dim=1)
        scores = torch.einsum("thd,shd->hts", q.float(), k_exp.float()) * scale
        mask = pos[None, :] > pos[:, None]
        if is_sliding:
            mask = mask | ((pos[:, None] - pos[None, :]) >= 2048)
        scores = scores.masked_fill(mask[None, :, :], -1e9)
        o = torch.einsum("hts,shd->thd", torch.softmax(scores, dim=-1), v_exp.float()).to(torch.bfloat16).reshape(T, n_q * hd)
        o = (o.float() * torch.sigmoid(g.float())).to(torch.bfloat16)
        o = lin(o, load_w(f"{lp}.self_attn.o_proj"), lmode)
        pa_w = r.read_tensor(f"{lp}.post_attention_layernorm.weight", device).float() + 1.0
        h = (h.float() + rms_norm(o, pa_w, post_eps).float()).to(torch.bfloat16)

        pf_w = r.read_tensor(f"{lp}.pre_feedforward_layernorm.weight", device).float() + 1.0
        xn = rms_norm(h, pf_w, eps)
        mg = lin(xn, load_w(f"{lp}.mlp.gate_proj"), lmode)
        mu = lin(xn, load_w(f"{lp}.mlp.up_proj"), lmode)
        act = (F.silu(mg.float()) * mu.float()).to(torch.bfloat16)
        dn = lin(act, load_w(f"{lp}.mlp.down_proj"), lmode)
        pff_w = r.read_tensor(f"{lp}.post_feedforward_layernorm.weight", device).float() + 1.0
        h = (h.float() + rms_norm(dn, pff_w, post_eps).float()).to(torch.bfloat16)

    fn_w = r.read_tensor("model.language_model.norm.weight", device).float()
    h = rms_norm(h, fn_w, eps)
    # Chunk lm_head in 4 slices of 50,512 rows to keep peak VRAM < 2 GB!
    V = cfg["vocab_size"]
    chunk = 50512
    parts = []
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        if kind == "bf16":
            w_sub = r.read_tensor("lm_head.weight", "cpu")[r0:r1].to(device)
        elif kind in ("int4_w4a8", "int4_w4a16"):
            w_sub = deq_frac_q4_rows(r, "lm_head", r0, r1, device)
        else:
            w_sub = deq_nvfp4_rows(r, "lm_head", r0, r1, lut, device)
        raw_sub = lin(h, w_sub, lmode).float()
        parts.append((20.0 * torch.tanh((raw_sub * out_mult) / 20.0)).cpu())
        del w_sub, raw_sub
        torch.cuda.empty_cache()
    logits = torch.cat(parts, dim=-1)
    print(f"  [{kind:<10}] finished {T} tokens in {time.time()-t0:.1f}s", flush=True)
    return logits


def main():
    tok = Tokenizer.from_file(os.path.join(MODELS_DIR, "INT4/tokenizer.json"))
    corpus = (
        "<|begin_of_text|><|start|>system\n<|message|>You are a precise software engineer and mathematician.<|eot|>"
        "<|start|>user\n<|message|>Implement a Python 3 B-tree insert routine, prove the Rodrigues 3D rotation formula, "
        "and emit a structured JSON tool call for running pytest.<|eot|>"
        "<|start|>assistant to=user\n<|message|>"
        "```python\nclass BTreeNode:\n    def __init__(self, t: int, leaf: bool = False):\n"
        "        self.t = t\n        self.leaf = leaf\n        self.keys: list[int] = []\n"
        "        self.children: list['BTreeNode'] = []\n\n"
        "    def split_child(self, i: int) -> None:\n"
        "        t = self.t\n        y = self.children[i]\n        z = BTreeNode(t, y.leaf)\n"
        "        self.children.insert(i + 1, z)\n        self.keys.insert(i, y.keys[t - 1])\n"
        "        z.keys = y.keys[t:]\n        y.keys = y.keys[:t - 1]\n"
        "        if not y.leaf:\n            z.children = y.children[t:]\n            y.children = y.children[:t]\n```\n\n"
        "For Rodrigues' rotation formula around unit axis $k = (k_x, k_y, k_z)$ by angle $\\theta$, let $K$ be the "
        "skew-symmetric cross-product matrix with $K v = k \\times v$. Since $K^3 = -K$, the matrix exponential "
        "$R = \\exp(\\theta K) = I + \\sin(\\theta) K + (1 - \\cos(\\theta)) K^2$ yields an orthogonal matrix in $SO(3)$ "
        "preserving lengths and orientation. Finally, invoke the test runner:\n"
        "{\"tool\": \"run_pytest\", \"args\": {\"path\": \"tests/test_btree.py\", \"flags\": [\"-q\", \"--tb=short\"]}}"
    )
    ids = torch.tensor(tok.encode(corpus, add_special_tokens=False).ids, dtype=torch.long)
    print(f"Evaluating BF16 vs QAD INT4 vs QAD NVFP4 on {len(ids)} multi-domain tokens...")

    ref = run_checkpoint(os.path.join(MODELS_DIR, "BF16"), "bf16", ids)
    ref_lp = F.log_softmax(ref[:-1], dim=-1)
    ref_p = ref_lp.exp()
    ref_top1 = ref[:-1].argmax(dim=-1)
    ref_ppl = math.exp(F.cross_entropy(ref[:-1], ids[1:]).item())
    print(f"\nTeacher BF16: PPL = {ref_ppl:.4f}")

    summary = {"n_tokens": int(len(ids)), "bf16_ppl": round(ref_ppl, 4), "candidates": {}}
    for kind, sub in [("int4_w4a8", "INT4"), ("int4_w4a16", "INT4"), ("nvfp4", "NVFP4")]:
        cand = run_checkpoint(os.path.join(MODELS_DIR, sub), kind, ids)
        cand_lp = F.log_softmax(cand[:-1], dim=-1)
        kl = (ref_p * (ref_lp - cand_lp)).sum(dim=-1).mean().item()
        top1 = (cand[:-1].argmax(dim=-1) == ref_top1).float().mean().item() * 100.0
        ppl = math.exp(F.cross_entropy(cand[:-1], ids[1:]).item())
        print(f"  {kind:<12}: KL(BF16||q) = {kl:.5f} | Top-1 = {top1:.2f}% | PPL = {ppl:.4f} (dPPL = {ppl-ref_ppl:+.4f})")
        summary["candidates"][kind] = {
            "kl_div": round(kl, 6),
            "top1_pct": round(top1, 2),
            "ppl": round(ppl, 4),
            "delta_ppl": round(ppl - ref_ppl, 4),
        }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "teacher_kl_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved KL Pareto results to {out_path}")


if __name__ == "__main__":
    main()
