#!/usr/bin/env python3
"""Generate exact PyTorch BF16 golden reference for Muse-Glimmer-1.5-30B Vision Tower.

Tests a non-square multi-window image (grid_h=36, grid_w=40 -> 1440 patches, 4 ragged windows
of sizes 1024, 256, 128, 32 -> 360 merged visual tokens of dim 6656), exercising:
  - patch_embed (temporal_patch_size=2 folded vs unfolded)
  - non-square bilinear align_corners=False padding=zeros pos_embed with (w, h) swap
  - ln_pre + window_index gather + 1-indexed (w, h) axial 2D RoPE
  - 50 ViT-G/14 layers (37 window_attention + 13 full_attention)
  - reverse_index + ln_post + channel-major 2x2 pixel_shuffle
  - double-GELU vision_adapter (6144->4096->4096) + vision_projection (4096->6656) + perception_emb_norm
"""
import argparse, json, math, os, struct
import numpy as np
import torch
import torch.nn.functional as F


def load_vision_weights(src_dir: str):
    p = os.path.join(src_dir, "model-00012-of-00012.safetensors")
    with open(p, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen
        hdr.pop("__metadata__", None)
        out = {}
        for k, info in hdr.items():
            if "vision" not in k:
                continue
            a, b = info["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            assert info["dtype"] == "BF16"
            u16 = np.frombuffer(raw, dtype=np.uint16).copy()
            t = torch.from_numpy(u16).view(torch.bfloat16).reshape(info["shape"])
            out[k] = t
    return out


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def get_pos_embed(pos_table: torch.Tensor, grid_h: int, grid_w: int, side: int = 32) -> torch.Tensor:
    # Exact match to modeling_muse_glimmer.py: grid_thw[:, [0, 2, 1]] (swapped h/w!)
    H, W = grid_w, grid_h
    h_grid = (torch.arange(H, dtype=torch.float32) + 0.5) * (side / H) - 0.5
    w_grid = (torch.arange(W, dtype=torch.float32) + 0.5) * (side / W) - 0.5
    h0 = torch.floor(h_grid).long()
    w0 = torch.floor(w_grid).long()
    h1, w1 = h0 + 1, w0 + 1
    dh, dw = h_grid - h0.float(), w_grid - w0.float()
    vh0, vh1 = (h0 >= 0) & (h0 < side), (h1 >= 0) & (h1 < side)
    vw0, vw1 = (w0 >= 0) & (w0 < side), (w1 >= 0) & (w1 < side)
    h0c, h1c = h0.clamp(0, side - 1), h1.clamp(0, side - 1)
    w0c, w1c = w0.clamp(0, side - 1), w1.clamp(0, side - 1)

    taps = [
        ((h0c[:, None] * side + w0c[None, :]).reshape(-1), ((1 - dh)[:, None] * (1 - dw)[None, :] * (vh0[:, None] & vw0[None, :])).reshape(-1)),
        ((h0c[:, None] * side + w1c[None, :]).reshape(-1), ((1 - dh)[:, None] * dw[None, :] * (vh0[:, None] & vw1[None, :])).reshape(-1)),
        ((h1c[:, None] * side + w0c[None, :]).reshape(-1), (dh[:, None] * (1 - dw)[None, :] * (vh1[:, None] & vw0[None, :])).reshape(-1)),
        ((h1c[:, None] * side + w1c[None, :]).reshape(-1), (dh[:, None] * dw[None, :] * (vh1[:, None] & vw1[None, :])).reshape(-1)),
    ]
    tbl = pos_table.float()
    out = torch.zeros((H * W, tbl.shape[1]), dtype=torch.float32)
    for idx, wt in taps:
        out += tbl[idx] * wt[:, None]
    return out


def get_window_index(grid_h: int, grid_w: int, wside: int = 32):
    idx = torch.arange(grid_h * grid_w).reshape(grid_h, grid_w)
    pad_h = (-grid_h) % wside
    pad_w = (-grid_w) % wside
    nh = (grid_h + pad_h) // wside
    nw = (grid_w + pad_w) // wside
    padded = F.pad(idx, (0, pad_w, 0, pad_h), value=-100)
    padded = padded.reshape(nh, wside, nw, wside).permute(0, 2, 1, 3)
    lens = (padded != -100).sum(dim=(2, 3)).reshape(-1).tolist()
    flat = padded.reshape(-1)
    win_idx = flat[flat != -100]
    cu = [0]
    for l in lens:
        if l > 0:
            cu.append(cu[-1] + l)
    return win_idx, cu


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid-h", type=int, default=36)
    ap.add_argument("--grid-w", type=int, default=40)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.src, "config.json")))
    vc = cfg["vision_config"]
    W = load_vision_weights(args.src)

    gh, gw = args.grid_h, args.grid_w
    N = gh * gw
    # Deterministic synthetic RGB image in [-1, 1], shape [3, gh*14, gw*14]
    rng = np.random.default_rng(12345)
    img_u8 = rng.integers(0, 256, size=(gh * 14, gw * 14, 3), dtype=np.uint8)
    img_f32 = (img_u8.astype(np.float32) / 255.0 - 0.5) / 0.5  # [H, W, 3]
    # Patchify: [3, gh, 14, gw, 14] -> [gh, gw, 3, 14, 14] -> [N, 588]
    p1 = img_f32.transpose(2, 0, 1).reshape(3, gh, 14, gw, 14).transpose(1, 3, 0, 2, 4).reshape(N, 588)
    pv = torch.from_numpy(np.concatenate([p1, p1], axis=1)).to(torch.bfloat16)  # [N, 1176]

    x = F.linear(pv, W["model.vision_tower.patch_embedder.patch_embedding.weight"])
    pos = get_pos_embed(W["model.vision_tower.patch_embedder.position_embedding_table.weight"], gh, gw, 32)
    x = x + pos.to(torch.bfloat16)
    x = F.layer_norm(x, (1536,), W["model.vision_tower.ln_pre.weight"], W["model.vision_tower.ln_pre.bias"], eps=1e-5)

    win_idx, cu_win = get_window_index(gh, gw, 32)
    cu_full = [0, N]
    x = x[win_idx]

    # Position IDs: (w+1, h+1) after flip(-1) + 1
    rows, cols = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij")
    pos_ids = torch.stack([cols.reshape(-1), rows.reshape(-1)], dim=-1) + 1
    pos_ids = pos_ids[win_idx]
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 48, 2, dtype=torch.float32) / 48.0))
    fw = pos_ids[:, 0:1].float() * inv_freq[None, :]
    fh = pos_ids[:, 1:2].float() * inv_freq[None, :]
    freqs = torch.cat([fw, fh, fw, fh], dim=-1)
    cos = freqs.cos()[:, None, :]  # [N, 1, 96]
    sin = freqs.sin()[:, None, :]

    scale = 96.0 ** -0.5
    layer_types = vc["layer_types"]
    for l in range(vc["num_hidden_layers"]):
        lp = f"model.vision_tower.layers.{l}"
        h = F.layer_norm(x, (1536,), W[f"{lp}.norm1.weight"], W[f"{lp}.norm1.bias"], eps=1e-5)
        q = F.linear(h, W[f"{lp}.attn.q_proj.weight"], W[f"{lp}.attn.q_proj.bias"]).reshape(N, 16, 96)
        k = F.linear(h, W[f"{lp}.attn.k_proj.weight"], W[f"{lp}.attn.k_proj.bias"]).reshape(N, 16, 96)
        v = F.linear(h, W[f"{lp}.attn.v_proj.weight"], W[f"{lp}.attn.v_proj.bias"]).reshape(N, 16, 96)
        q = (q.float() * cos + rotate_half(q.float()) * sin).to(torch.bfloat16)
        k = (k.float() * cos + rotate_half(k.float()) * sin).to(torch.bfloat16)

        cu = cu_full if layer_types[l] == "full_attention" else cu_win
        outs = []
        for s0, s1 in zip(cu[:-1], cu[1:]):
            qc = q[s0:s1].transpose(0, 1).unsqueeze(0)  # [1, 16, L, 96]
            kc = k[s0:s1].transpose(0, 1).unsqueeze(0)
            vc_ = v[s0:s1].transpose(0, 1).unsqueeze(0)
            oc = F.scaled_dot_product_attention(qc, kc, vc_, scale=scale)
            outs.append(oc.squeeze(0).transpose(0, 1).reshape(s1 - s0, 1536))
        attn_out = torch.cat(outs, dim=0)
        x = x + F.linear(attn_out, W[f"{lp}.attn.proj.weight"], W[f"{lp}.attn.proj.bias"])

        h2 = F.layer_norm(x, (1536,), W[f"{lp}.norm2.weight"], W[f"{lp}.norm2.bias"], eps=1e-5)
        ff = F.gelu(F.linear(h2, W[f"{lp}.mlp.fc1.weight"], W[f"{lp}.mlp.fc1.bias"]), approximate="none")
        x = x + F.linear(ff, W[f"{lp}.mlp.fc2.weight"], W[f"{lp}.mlp.fc2.bias"])
        if l in (0, 3, 49):
            print(f"layer {l:2d} ({layer_types[l]:16s}): first 4 = {[round(float(v), 5) for v in x[0, :4]]}")

    rev = torch.argsort(win_idx)
    x = x[rev]
    x = F.layer_norm(x, (1536,), W["model.vision_tower.ln_post.weight"], W["model.vision_tower.ln_post.bias"], eps=1e-5)

    # Channel-major pixel_shuffle: [gh/2, 2, gw/2, 2, 1536] -> [gh/2, gw/2, 1536, 2, 2] -> [N/4, 6144]
    x = x.reshape(gh // 2, 2, gw // 2, 2, 1536).permute(0, 2, 4, 1, 3).reshape(N // 4, 6144)

    # Adapter + projection + perception_emb_norm
    x = F.gelu(F.linear(x, W["model.vision_adapter.fc1.weight"]), approximate="none")
    x = F.gelu(F.linear(x, W["model.vision_adapter.fc2.weight"]), approximate="none")
    x = F.linear(x, W["model.vision_projection.weight"])
    xf = x.float()
    x = (xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + 1e-5, -0.5)).to(torch.bfloat16)

    out_f32 = x.float().numpy()
    sample_rows = [0, 1, 17, 180, N // 4 - 1]
    golden = {
        "grid_h": gh,
        "grid_w": gw,
        "n_patches": N,
        "n_tokens": N // 4,
        "hidden_size": 6656,
        "seed": 12345,
        "cu_win": cu_win,
        "sample_rows": {
            str(r): [round(float(v), 6) for v in out_f32[r, :16]] for r in sample_rows
        },
        "row_norms": [round(float(np.linalg.norm(out_f32[r])), 5) for r in sample_rows],
        "global_mean": round(float(out_f32.mean()), 6),
        "global_std": round(float(out_f32.std()), 6),
    }
    with open(args.out, "w") as f:
        json.dump(golden, f, indent=2)
    print(f"Wrote {args.out}: tokens={N//4}, row0[:6]={golden['sample_rows']['0'][:6]}, norms={golden['row_norms']}")


if __name__ == "__main__":
    main()
