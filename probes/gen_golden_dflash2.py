#!/usr/bin/env python3
"""PyTorch golden reference & live acceptance verifier for Muse-Glimmer-1.5-30B + DFlash-2.

Reads the packed `.mgx` target and `.mgx` dflash2 files directly, runs:
  1. Target prefill on a realistic coding prompt, capturing exact taps BEFORE layers [1, 13, 25, 37, 49].
  2. DFlash-2 context KV materialization (`hidden_norm(fc(concat(taps)))` -> layer k_proj/v_proj + k_norm + RoPE).
  3. 16-token bidirectional draft forward (`[anchor_tok, MASK x 15]`) with DFlashGroupedConv (2-tap, gs=16).
  4. Full target `lm_head` (out_mult=1.0, NO softcap!) -> top-16 candidates per slot 1..15.
  5. CandidateSelector bilinear 16x16 lattice + greedy path walk.
  6. Target verification of the 16-token block -> exact accepted length!
  Tests BOTH raw `embed_tokens` vs `embed_norm(embed_tokens)` for draft inputs so we are 100% certain.
"""
import argparse, json, math, struct, time
import numpy as np
import torch
import torch.nn.functional as F

MASK_TOKEN_ID = 201818
TARGET_TAPS = [1, 13, 25, 37, 49]


class MgxReader:
    def __init__(self, path: str):
        self.path = path
        self.fp = open(path, "rb")
        magic = self.fp.read(4)
        assert magic == b"MGX\x00"
        ver, hlen = struct.unpack("<IQ", self.fp.read(12))
        self.header = json.loads(self.fp.read(hlen))
        self.data_base = (16 + hlen + 63) & ~63
        self.tensors = self.header["tensors"]

    def read_bytes(self, name: str) -> bytes:
        info = self.tensors[name]
        self.fp.seek(self.data_base + info["offset"])
        return self.fp.read(info["nbytes"])

    def read_f32(self, name: str, device="cuda") -> torch.Tensor:
        info = self.tensors[name]
        raw = self.read_bytes(name)
        arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(info["shape"])
        return torch.from_numpy(arr).to(device=device, dtype=torch.float32)

    def read_bf16(self, name: str, device="cuda") -> torch.Tensor:
        info = self.tensors[name]
        raw = self.read_bytes(name)
        arr = np.frombuffer(raw, dtype=np.uint16).copy().reshape(info["shape"])
        return torch.from_numpy(arr).view(torch.bfloat16).to(device=device)

    def read_fq4_deq(self, name: str, device="cuda") -> torch.Tensor:
        """Dequantize FRAC_Q4_G256 -> BF16 [N, K] on GPU."""
        info = self.tensors[name]
        n, k = info["shape"]
        gs = info["meta"]["group_size"]
        sc_off = info["meta"]["sc_off"]
        off_off = info["meta"]["off_off"]
        raw = self.read_bytes(name)
        p_u8 = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8, count=n * (k // 2), offset=0).copy()).to(device)
        sc = torch.from_numpy(np.frombuffer(raw, dtype=np.float16, count=n * (k // gs), offset=sc_off).copy()).to(device, dtype=torch.float32).reshape(n, k // gs, 1)
        of = torch.from_numpy(np.frombuffer(raw, dtype=np.float16, count=n * (k // gs), offset=off_off).copy()).to(device, dtype=torch.float32).reshape(n, k // gs, 1)
        p_u8 = p_u8.reshape(n, k // 2)
        q = torch.empty((n, k), device=device, dtype=torch.float32)
        q[:, 0::2] = (p_u8 & 0x0F).float()
        q[:, 1::2] = (p_u8 >> 4).float()
        w = ((q.reshape(n, k // gs, gs) + of) * sc).reshape(n, k)
        return w.to(torch.bfloat16)


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * r
    if weight is not None:
        y = y * weight.float()
    return y.to(torch.bfloat16)


def apply_rope_neox(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    # x: [T, H, D]
    D = x.shape[-1]
    half = D // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    ang = positions.float()[:, None] * inv_freq[None, :]
    cs = torch.cos(ang)[:, None, :]
    sn = torch.sin(ang)[:, None, :]
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat([x1 * cs - x2 * sn, x2 * cs + x1 * sn], dim=-1)
    return out.to(x.dtype)


def linear_w4a8(x_bf16: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor:
    # Simulate exact dynamic per-token symmetric INT8 activation quant
    xf = x_bf16.float()
    sc = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
    xq = torch.clamp(torch.round(xf / sc), -127, 127) * sc
    return F.linear(xq.to(torch.bfloat16), w_bf16)


def grouped_conv(x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, block_size: int = 16, group_size: int = 16, taps: int = 2) -> torch.Tensor:
    # x: [B_tot, H], delta: [B_tot, taps, num_groups], base: [taps, H]
    num_groups = x.shape[-1] // group_size
    blocks = x.float().unflatten(-1, (num_groups, group_size))
    coeffs = base.float().view(1, taps, num_groups, group_size) + delta.float().unsqueeze(-1)
    out = coeffs[:, 0] * blocks
    pos = torch.arange(x.shape[0], device=x.device) % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        shifted = torch.where((pos >= tap).view(-1, 1, 1), shifted, 0.0)
        out = out + coeffs[:, tap] * shifted
    return out.flatten(-2).to(torch.bfloat16)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda:0"
    tm = MgxReader(args.target)
    dm = MgxReader(args.draft)
    tcfg = tm.header["config"]
    dcfg = dm.header["config"]

    from tokenizers import Tokenizer
    tok = Tokenizer.from_str(tm.header["metadata"]["tokenizer_json"])

    prompt_text = (
        "<|begin_of_text|><|start|>system\n<|message|>"
        "You are a helpful coding assistant.<|eot|>"
        "<|start|>user\n<|message|>"
        "Write a clean Python function `def quicksort(arr):` that sorts a list of integers in ascending order.<|eot|>"
        "<|start|>assistant to=user\n<|message|>"
    )
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False).ids
    print(f"Prompt len={len(prompt_ids)} tokens")

    # Helper to gather BF16 embed rows from target .mgx
    emb_info = tm.tensors["embed_tokens.weight"]
    emb_H = emb_info["shape"][1]
    emb_base = tm.data_base + emb_info["offset"]
    def get_embeds(ids_list):
        rows = []
        for tid in ids_list:
            tm.fp.seek(emb_base + tid * emb_H * 2)
            raw = tm.fp.read(emb_H * 2)
            rows.append(np.frombuffer(raw, dtype=np.uint16).copy())
        arr = np.stack(rows, axis=0)
        return torch.from_numpy(arr).view(torch.bfloat16).to(device)

    # 1. Run target forward on prompt_ids, storing KV + capturing taps [1, 13, 25, 37, 49]
    def run_target(ids_list, kv_cache=None, start_pos=0, lm_w=None):
        T = len(ids_list)
        positions = torch.arange(start_pos, start_pos + T, device=device)
        h = rms_norm(get_embeds(ids_list), None, tcfg["rms_norm_eps"])
        if kv_cache is None:
            kv_cache = [None] * tcfg["num_hidden_layers"]
        taps = []
        n_q = tcfg["num_attention_heads"]
        n_kv = tcfg["num_key_value_heads"]
        hd = tcfg["head_dim"]
        scale = 3.87 / math.sqrt(hd)
        eps = tcfg["rms_norm_eps"]
        post_eps = 1e-8

        for l in range(tcfg["num_hidden_layers"]):
            if l in TARGET_TAPS:
                taps.append(h.clone())
            is_sliding = (l % 4 != 3)
            lp = f"layers.{l}"
            xn = rms_norm(h, tm.read_f32(f"{lp}.input_layernorm.weight", device), eps)
            q = linear_w4a8(xn, tm.read_fq4_deq(f"{lp}.self_attn.q_proj.weight", device)).view(T, n_q, hd)
            k = linear_w4a8(xn, tm.read_fq4_deq(f"{lp}.self_attn.k_proj.weight", device)).view(T, n_kv, hd)
            v = linear_w4a8(xn, tm.read_fq4_deq(f"{lp}.self_attn.v_proj.weight", device)).view(T, n_kv, hd)
            g = linear_w4a8(xn, tm.read_fq4_deq(f"{lp}.self_attn.gate_proj.weight", device)).view(T, n_q * hd)
            q = rms_norm(q, None, eps)
            k = rms_norm(k, None, eps)
            if is_sliding:
                q = apply_rope_neox(q, positions, 500000.0)
                k = apply_rope_neox(k, positions, 500000.0)
            if kv_cache[l] is None:
                k_all, v_all = k, v
            else:
                k_all = torch.cat([kv_cache[l][0], k], dim=0)
                v_all = torch.cat([kv_cache[l][1], v], dim=0)
            kv_cache[l] = (k_all, v_all)

            # Causal attention (+ SWA 2048)
            S = k_all.shape[0]
            k_exp = k_all.repeat_interleave(n_q // n_kv, dim=1)
            v_exp = v_all.repeat_interleave(n_q // n_kv, dim=1)
            scores = torch.einsum("thd,shd->hts", q.float(), k_exp.float()) * scale
            q_pos = positions[:, None]
            k_pos = torch.arange(S, device=device)[None, :]
            mask = k_pos > q_pos
            if is_sliding:
                mask = mask | ((q_pos - k_pos) >= 2048)
            scores = scores.masked_fill(mask[None, :, :], -1e9)
            probs = torch.softmax(scores, dim=-1)
            o = torch.einsum("hts,shd->thd", probs, v_exp.float()).to(torch.bfloat16).reshape(T, n_q * hd)
            o = (o.float() * torch.sigmoid(g.float())).to(torch.bfloat16)
            o = linear_w4a8(o, tm.read_fq4_deq(f"{lp}.self_attn.o_proj.weight", device))
            h = (h.float() + rms_norm(o, tm.read_f32(f"{lp}.post_attention_layernorm.weight", device), post_eps).float()).to(torch.bfloat16)

            xn = rms_norm(h, tm.read_f32(f"{lp}.pre_feedforward_layernorm.weight", device), eps)
            mg = linear_w4a8(xn, tm.read_fq4_deq(f"{lp}.mlp.gate_proj.weight", device))
            mu = linear_w4a8(xn, tm.read_fq4_deq(f"{lp}.mlp.up_proj.weight", device))
            act = (F.silu(mg.float()) * mu.float()).to(torch.bfloat16)
            dn = linear_w4a8(act, tm.read_fq4_deq(f"{lp}.mlp.down_proj.weight", device))
            h = (h.float() + rms_norm(dn, tm.read_f32(f"{lp}.post_feedforward_layernorm.weight", device), post_eps).float()).to(torch.bfloat16)

        h_final = rms_norm(h, tm.read_f32("norm.weight", device), eps)
        if lm_w is None:
            lm_w = tm.read_fq4_deq("lm_head.weight", device)
        raw_logits = linear_w4a8(h_final, lm_w).float()
        logits = 20.0 * torch.tanh((raw_logits * tcfg["output_multiplier"]) / 20.0)
        taps_cat = torch.cat(taps, dim=-1)  # [T, 5*H]
        return logits, taps_cat, kv_cache, lm_w

    t0 = time.time()
    logits, taps_cat, kv_cache, lm_w = run_target(prompt_ids)
    anchor_tok = int(logits[-1].argmax().item())
    print(f"Target prefill done in {time.time()-t0:.1f}s; anchor_tok={anchor_tok} ({tok.decode([anchor_tok])!r})")

    # 2. Load DFlash-2 weights & materialize context KV
    fc_w = dm.read_fq4_deq("fc.weight", device)
    hidden_norm_w = dm.read_f32("hidden_norm.weight", device)
    d_norm_w = dm.read_f32("norm.weight", device)
    sel_hproj = dm.read_bf16("candidate_selector.hidden_projection.weight", device)
    sel_pred = dm.read_bf16("candidate_selector.predecessor_codebook", device)
    sel_succ = dm.read_bf16("candidate_selector.successor_codebook", device)

    d_layers = []
    for l in range(dcfg["num_hidden_layers"]):
        lp = f"layers.{l}"
        d_layers.append({
            "in_norm": dm.read_f32(f"{lp}.input_layernorm.weight", device),
            "post_norm": dm.read_f32(f"{lp}.post_attention_layernorm.weight", device),
            "q_norm": dm.read_f32(f"{lp}.self_attn.q_norm.weight", device),
            "k_norm": dm.read_f32(f"{lp}.self_attn.k_norm.weight", device),
            "attn_base": dm.read_bf16(f"{lp}.attention_conv.base_kernel", device),
            "attn_kproj": dm.read_bf16(f"{lp}.attention_conv.kernel_projection.weight", device),
            "mlp_base": dm.read_bf16(f"{lp}.mlp_conv.base_kernel", device),
            "mlp_kproj": dm.read_bf16(f"{lp}.mlp_conv.kernel_projection.weight", device),
            "q_proj": dm.read_fq4_deq(f"{lp}.self_attn.q_proj.weight", device),
            "k_proj": dm.read_fq4_deq(f"{lp}.self_attn.k_proj.weight", device),
            "v_proj": dm.read_fq4_deq(f"{lp}.self_attn.v_proj.weight", device),
            "o_proj": dm.read_fq4_deq(f"{lp}.self_attn.o_proj.weight", device),
            "gate_proj": dm.read_fq4_deq(f"{lp}.mlp.gate_proj.weight", device),
            "up_proj": dm.read_fq4_deq(f"{lp}.mlp.up_proj.weight", device),
            "down_proj": dm.read_fq4_deq(f"{lp}.mlp.down_proj.weight", device),
        })

    # Project context taps -> hidden_norm(fc(taps))
    ctx_hidden = rms_norm(linear_w4a8(taps_cat, fc_w), hidden_norm_w, dcfg["rms_norm_eps"])
    ctx_pos = torch.arange(len(prompt_ids), device=device)
    d_nq, d_nkv, d_hd = dcfg["num_attention_heads"], dcfg["num_key_value_heads"], dcfg["head_dim"]
    d_scale = 1.0 / math.sqrt(d_hd)

    # Materialize context K, V for all 5 draft layers
    ctx_kv = []
    for l, dl in enumerate(d_layers):
        kc = linear_w4a8(ctx_hidden, dl["k_proj"]).view(-1, d_nkv, d_hd)
        vc = linear_w4a8(ctx_hidden, dl["v_proj"]).view(-1, d_nkv, d_hd)
        kc = apply_rope_neox(rms_norm(kc, dl["k_norm"], dcfg["rms_norm_eps"]), ctx_pos, 500000.0)
        ctx_kv.append((kc, vc))

    def run_dflash2_block(anchor_id: int, start_pos: int, normalize_embed: bool, use_selector: bool):
        block_ids = [anchor_id] + [MASK_TOKEN_ID] * 15
        bpos = torch.arange(start_pos, start_pos + 16, device=device)
        x = get_embeds(block_ids)
        if normalize_embed:
            x = rms_norm(x, None, tcfg["rms_norm_eps"])
        res = None
        for l, dl in enumerate(d_layers):
            if res is None:
                res = x
                x = rms_norm(x, dl["in_norm"], dcfg["rms_norm_eps"])
            else:
                res = (res.float() + x.float()).to(torch.bfloat16)
                x = rms_norm(res, dl["in_norm"], dcfg["rms_norm_eps"])

            # Attention grouped conv prepare
            a_coeff = F.linear(x, dl["attn_kproj"]).view(16, 2, 2, 6656 // 16)
            x_conv = grouped_conv(x, a_coeff[:, 0], dl["attn_base"][0])

            q = linear_w4a8(x_conv, dl["q_proj"]).view(16, d_nq, d_hd)
            k = linear_w4a8(x_conv, dl["k_proj"]).view(16, d_nkv, d_hd)
            v = linear_w4a8(x_conv, dl["v_proj"]).view(16, d_nkv, d_hd)
            q = apply_rope_neox(rms_norm(q, dl["q_norm"], dcfg["rms_norm_eps"]), bpos, 500000.0)
            k = apply_rope_neox(rms_norm(k, dl["k_norm"], dcfg["rms_norm_eps"]), bpos, 500000.0)

            k_all = torch.cat([ctx_kv[l][0], k], dim=0)
            v_all = torch.cat([ctx_kv[l][1], v], dim=0)
            k_exp = k_all.repeat_interleave(d_nq // d_nkv, dim=1)
            v_exp = v_all.repeat_interleave(d_nq // d_nkv, dim=1)
            # Bidirectional within block! (all 16 queries see all ctx + all 16 block tokens)
            scores = torch.einsum("thd,shd->hts", q.float(), k_exp.float()) * d_scale
            probs = torch.softmax(scores, dim=-1)
            o = torch.einsum("hts,shd->thd", probs, v_exp.float()).to(torch.bfloat16).reshape(16, d_nq * d_hd)
            o = linear_w4a8(o, dl["o_proj"])
            o = grouped_conv(o, a_coeff[:, 1], dl["attn_base"][1])

            res = (res.float() + o.float()).to(torch.bfloat16)
            x = rms_norm(res, dl["post_norm"], dcfg["rms_norm_eps"])

            # MLP grouped conv prepare
            m_coeff = F.linear(x, dl["mlp_kproj"]).view(16, 2, 2, 6656 // 16)
            x_conv = grouped_conv(x, m_coeff[:, 0], dl["mlp_base"][0])
            mg = linear_w4a8(x_conv, dl["gate_proj"])
            mu = linear_w4a8(x_conv, dl["up_proj"])
            act = (F.silu(mg.float()) * mu.float()).to(torch.bfloat16)
            dn = linear_w4a8(act, dl["down_proj"])
            x = grouped_conv(dn, m_coeff[:, 1], dl["mlp_base"][1])

        res = (res.float() + x.float()).to(torch.bfloat16)
        h_out = rms_norm(res, d_norm_w, dcfg["rms_norm_eps"])  # [16, H]
        # Only slots 1..15 predict tokens!
        h_slots = h_out[1:]  # [15, H]
        # Full target lm_head with out_mult=1.0, NO softcap!
        u_logits = linear_w4a8(h_slots, lm_w).float()  # [15, V]
        vals, cids = torch.topk(u_logits, k=16, dim=-1)  # [15, 16]

        if not use_selector:
            return cids[:, 0].tolist(), cids, vals, h_slots

        # CandidateSelector bilinear lattice + greedy walk!
        proj_h = F.linear(h_slots, sel_hproj).float()  # [15, 256]
        keys = sel_succ[cids].float()                  # [15, 16, 256]
        anchor_row = torch.full((1, 16), anchor_id, device=device, dtype=torch.long)
        pred_ids = torch.cat([anchor_row, cids[:-1]], dim=0)  # [15, 16]
        preds = sel_pred[pred_ids].float()             # [15, 16, 256]
        scores = vals[:, None, :] + torch.einsum("lpr,lcr->lpc", preds * proj_h[:, None, :], keys)  # [15, 16, 16]

        path = []
        idx = int(scores[0, 0].argmax().item())
        path.append(int(cids[0, idx].item()))
        for e in range(1, 15):
            idx = int(scores[e, idx].argmax().item())
            path.append(int(cids[e, idx].item()))
        return path, cids, vals, h_slots

    # Test BOTH normalize_embed=False vs True, and selector=False vs True!
    best_cfg = None
    best_data = None
    for norm_emb in [False, True]:
        for use_sel in [False, True]:
            draft_ids, cids, vals, h_slots = run_dflash2_block(anchor_tok, len(prompt_ids), norm_emb, use_sel)
            # Verify with target (without mutating kv_cache)
            kv_copy = [(k.clone(), v.clone()) for k, v in kv_cache]
            verify_block = [anchor_tok] + draft_ids
            v_logits, _, _, _ = run_target(verify_block, kv_copy, len(prompt_ids), lm_w=lm_w)
            t_greedy = v_logits.argmax(dim=-1).tolist()
            n_acc = 0
            for j in range(15):
                if t_greedy[j] == draft_ids[j]:
                    n_acc += 1
                else:
                    break
            print(
                f"norm_emb={str(norm_emb):<5} selector={str(use_sel):<5} -> accepted={n_acc}/15 "
                f"draft={tok.decode(draft_ids)!r}"
            )
            if best_cfg is None or (use_sel and n_acc > best_cfg[0]):
                best_cfg = (n_acc, norm_emb, use_sel)
                best_data = {
                    "prompt_ids": prompt_ids,
                    "anchor_tok": anchor_tok,
                    "normalize_embed": norm_emb,
                    "draft_ids_selector": draft_ids,
                    "accepted_count": n_acc,
                    "target_verify_greedy": t_greedy,
                    "slot0_top8_ids": cids[0, :8].tolist(),
                    "slot0_top8_vals": [round(float(x), 4) for x in vals[0, :8].tolist()],
                    "ctx_hidden_last_h8": [round(float(x), 5) for x in ctx_hidden[-1, :8].tolist()],
                    "draft_slot0_h8": [round(float(x), 5) for x in h_slots[0, :8].tolist()],
                }

    with open(args.out, "w") as f:
        json.dump(best_data, f, indent=2)
    print(f"Saved golden DFlash-2 fixture to {args.out}: best accepted={best_cfg[0]}/15 (norm_emb={best_cfg[1]})")


if __name__ == "__main__":
    main()
