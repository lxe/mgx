#!/usr/bin/env python3
"""Exact PyTorch golden reference for Muse-Glimmer-1.5-30B-INT4 (W4A16 and W4A8).

Reads our packed `muse-glimmer-1.5-30b-int4.mgx` directly so it verifies BOTH
the `.mgx` container AND every single mathematical equation:
  - Normalized embeddings (`RMSNorm(6656, eps=1e-5, no weight)`)
  - Pre-offset per-layer RMSNorms (`eps=1e-5` pre, `eps=1e-8` post)
  - Fused QKV + Output Gate (`sigmoid(gate) * attn_out`)
  - Parameter-free QK-Norm (`RMSNorm(128, eps=1e-5)`)
  - NeoX half-split RoPE (`theta=500000`) on sliding layers (`i % 4 != 3`), NoPE on global (`i % 4 == 3`)
  - Exact `scaling = 3.87 / sqrt(128)`
  - Sliding window 2048 on local layers, full causal on global layers
  - SwiGLU MLP + final plain RMSNorm + `lm_head * 0.196116...` + `20 * tanh(x / 20)`

Outputs a compact JSON/binary golden fixture for `mgx-cuda` exact parity testing!
"""
import argparse, json, math, mmap, os, struct, time
import torch
import torch.nn.functional as F

def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps)
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)

def apply_neox_rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    # x: [T, H, D], positions: [T]
    d = x.shape[-1]
    half = d // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    freqs = positions.float()[:, None] * inv_freq[None, :]  # [T, half]
    cos = freqs.cos()[:, None, :]
    sin = freqs.sin()[:, None, :]
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.to(x.dtype)

class MgxReader:
    def __init__(self, path: str):
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        assert self.mm[0:4] == b"MGX\x00"
        ver, hlen = struct.unpack("<IQ", self.mm[4:16])
        assert ver == 1
        self.hdr = json.loads(self.mm[16:16 + hlen])
        self.base = (16 + hlen + 63) & ~63
        self.cfg = self.hdr["config"]

    def raw(self, name: str):
        t = self.hdr["tensors"][name]
        s = self.base + t["offset"]
        return t, memoryview(self.mm)[s:s + t["nbytes"]]

    def f32(self, name: str, device):
        t, mv = self.raw(name)
        return torch.frombuffer(bytearray(mv), dtype=torch.float32).reshape(t["shape"]).to(device)

    def embed_rows(self, ids: list[int], device):
        t, mv = self.raw("embed_tokens.weight")
        h = t["shape"][1]
        out = torch.empty((len(ids), h), dtype=torch.bfloat16)
        for i, tok in enumerate(ids):
            off = tok * h * 2
            out[i] = torch.frombuffer(bytearray(mv[off:off + h * 2]), dtype=torch.bfloat16)
        return out.to(device)

    def dequant_fq4(self, name: str, device) -> torch.Tensor:
        t, mv = self.raw(name)
        n, k = t["shape"]
        gs = t["meta"]["group_size"]
        sc_off = t["meta"]["sc_off"]
        off_off = t["meta"]["off_off"]
        qw = torch.frombuffer(bytearray(mv[:n * (k // 2)]), dtype=torch.uint8).reshape(n, k // 2).to(device)
        sc = torch.frombuffer(bytearray(mv[sc_off:sc_off + n * (k // gs) * 2]), dtype=torch.float16).reshape(n, k // gs).to(device)
        of = torch.frombuffer(bytearray(mv[off_off:off_off + n * (k // gs) * 2]), dtype=torch.float16).reshape(n, k // gs).to(device)
        q_even = (qw & 0x0F).to(torch.float32)
        q_odd = (qw >> 4).to(torch.float32)
        q = torch.stack([q_even, q_odd], dim=-1).reshape(n, k // gs, gs)
        w = ((q + of.float().unsqueeze(-1)) * sc.float().unsqueeze(-1)).reshape(n, k)
        return w.to(torch.bfloat16)

    def linear_fq4(self, x: torch.Tensor, name: str, w4a8: bool) -> torch.Tensor:
        w = self.dequant_fq4(name, x.device)
        if w4a8:
            # Dynamic per-token symmetric INT8 activation quantization (Meta's exact QAT recipe)
            xf = x.float()
            amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            x_scale = amax / 127.0
            xq = torch.round(xf / x_scale).clamp(-127.0, 127.0)
            xd = (xq * x_scale).to(torch.bfloat16)
            return F.linear(xd, w)
        return F.linear(x, w)

@torch.no_grad()
def run_ref(mgx_path: str, token_ids: list[int], w4a8: bool, device: str):
    t0 = time.time()
    r = MgxReader(mgx_path)
    c = r.cfg
    T = len(token_ids)
    positions = torch.arange(T, device=device)
    nq, nkv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    scale = c["qk_scale_factor"] / math.sqrt(hd)
    swa = c["sliding_window"]

    h = r.embed_rows(token_ids, device)
    h = rms_norm(h, None, c["rms_norm_eps"])
    checkpoints = {"embed_norm_last8": h[-1, :8].float().cpu().tolist()}
    taps = {}

    for l in range(c["num_hidden_layers"]):
        if l in (1, 13, 25, 37, 49):
            taps[str(l)] = h[-1, :8].float().cpu().tolist()
        lp = f"layers.{l}"
        res = h
        hn = rms_norm(h, r.f32(f"{lp}.input_layernorm.weight", device), c["rms_norm_eps"])
        q = r.linear_fq4(hn, f"{lp}.self_attn.q_proj.weight", w4a8).view(T, nq, hd)
        k = r.linear_fq4(hn, f"{lp}.self_attn.k_proj.weight", w4a8).view(T, nkv, hd)
        v = r.linear_fq4(hn, f"{lp}.self_attn.v_proj.weight", w4a8).view(T, nkv, hd)
        gate = r.linear_fq4(hn, f"{lp}.self_attn.gate_proj.weight", w4a8)

        # Parameter-free QK-norm
        q = rms_norm(q, None, c["rms_norm_eps"])
        k = rms_norm(k, None, c["rms_norm_eps"])

        # RoPE on sliding layers, NoPE on global layers
        theta = c["layer_rope_theta"][l]
        if theta and theta > 0:
            q = apply_neox_rope(q, positions, theta)
            k = apply_neox_rope(k, positions, theta)

        # GQA causal (+ SWA) attention in FP32 for exact reference
        g = nq // nkv
        k_exp = k.repeat_interleave(g, dim=1)  # [T, nq, hd]
        v_exp = v.repeat_interleave(g, dim=1)
        # [nq, T, T]
        scores = torch.einsum("thd,shd->hts", q.float(), k_exp.float()) * scale
        mask = torch.triu(torch.ones((T, T), device=device, dtype=torch.bool), diagonal=1)
        if c["layer_types"][l] == "sliding_attention":
            too_old = torch.tril(torch.ones((T, T), device=device, dtype=torch.bool), diagonal=-swa)
            mask = mask | too_old
        scores = scores.masked_fill(mask[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.einsum("hts,shd->thd", probs, v_exp.float()).to(torch.bfloat16).reshape(T, nq * hd)
        # Match sglang/reference: round O to BF16 before multiplying by sigmoid(gate)
        attn_out = (attn_out.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
        attn_out = r.linear_fq4(attn_out, f"{lp}.self_attn.o_proj.weight", w4a8)
        h = (res.float() + rms_norm(attn_out, r.f32(f"{lp}.post_attention_layernorm.weight", device), c["post_norm_eps"]).float()).to(torch.bfloat16)

        res = h
        fn = rms_norm(h, r.f32(f"{lp}.pre_feedforward_layernorm.weight", device), c["rms_norm_eps"])
        mg = r.linear_fq4(fn, f"{lp}.mlp.gate_proj.weight", w4a8)
        mu = r.linear_fq4(fn, f"{lp}.mlp.up_proj.weight", w4a8)
        act = (F.silu(mg.float()) * mu.float()).to(torch.bfloat16)
        md = r.linear_fq4(act, f"{lp}.mlp.down_proj.weight", w4a8)
        h = (res.float() + rms_norm(md, r.f32(f"{lp}.post_feedforward_layernorm.weight", device), c["post_norm_eps"]).float()).to(torch.bfloat16)

        if l in (0, 3, 51):
            checkpoints[f"L{l}_last8"] = h[-1, :8].float().cpu().tolist()
        if (l + 1) % 13 == 0:
            print(f"  layer {l+1}/52 ({time.time()-t0:.1f}s) h_rms={h[-1].float().pow(2).mean().sqrt():.4f}", flush=True)

    h = rms_norm(h, r.f32("norm.weight", device), c["rms_norm_eps"])
    checkpoints["final_norm_last8"] = h[-1, :8].float().cpu().tolist()
    logits = r.linear_fq4(h[-1:], "lm_head.weight", w4a8).float()[0]
    logits = logits * c["output_multiplier"]
    cap = c["final_logit_softcapping"]
    logits = cap * torch.tanh(logits / cap)
    vals, ids = torch.topk(logits, 16)
    print(f"DONE ({'W4A8' if w4a8 else 'W4A16'}) in {time.time()-t0:.1f}s; top-5: {list(zip(ids[:5].tolist(), [round(x, 4) for x in vals[:5].tolist()]))}")
    return {
        "mode": "w4a8" if w4a8 else "w4a16",
        "token_ids": token_ids,
        "checkpoints": checkpoints,
        "taps": taps,
        "top16_ids": ids.tolist(),
        "top16_vals": vals.tolist(),
    }, logits.cpu()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mgx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    # Exact tokenized prompt: BOS + simple factual & code prompt
    # Use tokenizers from HF to encode a clean test prompt
    from tokenizers import Tokenizer
    r = MgxReader(args.mgx)
    tok = Tokenizer.from_str(r.hdr["metadata"]["tokenizer_json"])
    prompt = (
        "<|begin_of_text|><|start|>system<|message|>"
        "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
        "Knowledge cutoff: 2026-02-28.\n\nReasoning strength: 8.\n\n"
        "Use the appropriate recipient for each message:\n\n"
        "- \"self\": private reasoning and tool planning.\n"
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
        "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>"
        "<|start|>user<|message|>What is the capital of France? Answer in one word.<|eot|>"
        "<|start|>assistant to=user<|message|>"
    )
    ids = tok.encode(prompt, add_special_tokens=False).ids
    print(f"Prompt tokens ({len(ids)}): head={ids[:6]} tail={ids[-6:]}")

    res_a8, log_a8 = run_ref(args.mgx, ids, True, args.device)
    torch.cuda.empty_cache()
    res_a16, log_a16 = run_ref(args.mgx, ids, False, args.device)

    # Check decoded top-5 tokens!
    print("W4A8  top-5 tokens:", [(i, tok.decode([i]), round(v, 3)) for i, v in zip(res_a8["top16_ids"][:5], res_a8["top16_vals"][:5])])
    print("W4A16 top-5 tokens:", [(i, tok.decode([i]), round(v, 3)) for i, v in zip(res_a16["top16_ids"][:5], res_a16["top16_vals"][:5])])
    # KL between W4A8 and W4A16
    p16 = torch.softmax(log_a16, dim=-1)
    kl = (p16 * (torch.log_softmax(log_a16, dim=-1) - torch.log_softmax(log_a8, dim=-1))).sum().item()
    print(f"KL(W4A16 || W4A8) on last token = {kl:.6f}")

    json.dump({"w4a8": res_a8, "w4a16": res_a16, "kl_a16_a8": kl}, open(args.out, "w"), indent=2)
    print(f"Saved golden fixture -> {args.out}")

if __name__ == "__main__":
    main()
