<h1 align="center">mgx</h1>

<p align="center">
  <b>Native Rust + CUDA (<code>sm_86</code>) inference engine for <a href="https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B">Meta Muse-Glimmer-1.5-30B</a> on dual consumer GPUs</b>
</p>

<p align="center">
  <a href="https://huggingface.co/lxe/Muse-Glimmer-1.5-30B-mgx"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-Muse--Glimmer--1.5--30B--mgx-yellow" alt="HF Checkpoint"></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-stable-orange?logo=rust" alt="Rust"></a>
  <a href="https://developer.nvidia.com/cuda-toolkit"><img src="https://img.shields.io/badge/CUDA-sm__86-76B900?logo=nvidia" alt="CUDA sm_86"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="License: MIT"></a>
</p>

`mgx` runs **Meta's `Muse-Glimmer-1.5-30B`** (29.6B dense hybrid SWA-2048 / Global-NoPE LLM + official 5-layer **DFlash-2** block-16 drafter) natively in **zero-Python Rust + CUDA (`sm_86`)** on dual RTX 3090 desktops — including asymmetric PCIe 4.0 x16 + PCIe 3.0 x4 PCH slots with no NVLink and no NCCL.

<p align="center">
  <img src="assets/mgx-buckyball-ze-turn1.png" width="96%" alt="mgx Turn 1: 3D C60 Buckyball in 44x20 ANSI Braille PTY (204.0 tok/s, exact ZE speculation at T=1.0)"><br>
  <img src="assets/mgx-buckyball-ze-turn2.png" width="96%" alt="mgx Turn 2 Burst-Edit: Golden Pentagons + Orbiting Electron + HUD (285.3 tok/s, 8.80 tok/step, exact ZE + SuffixDrafterV5 at T=1.0)">
</p>

---

## Core Features

- **Exact Meta QAD `FRAC_Q4_G256` × Dynamic INT8 (`W4A8`) Kernels (`sm_86`):** Unpacks Meta's 4-bit asymmetric group-256 weights `(q + offset_g) * scale_g` directly into signed INT8 with 1 shift + 1 mask (0.25 INT ops/weight). Achieves **0.0003 logit parity** vs PyTorch W4A8 (`16.8838` vs `16.8835`) with dedicated SM86 kernels across all regimes:
  - **Decode (`M <= 4`):** 2-row/warp coalesced `__dp4a` GEMV (~755 GB/s HBM under 230 W cap).
  - **Verify (`M = 5..32`):** 2-stage `cp.async` bank-conflict-free SM86 INT8 Tensor Core GEMM (`mma.sync.m16n8k32`).
  - **Prefill (`M >= 64`):** 8-warp `BM=64, BN=64, BK=256` 2-stage `cp.async` INT8 Tensor Core GEMM (`-60.3 ms` on `pp=512`).
  - **Fused 2-GPU Top-K `lm_head`:** 2-stage `cp.async` `BN=64` fused Top-4/CTA exact FQ4 projection (**0.60 ms** at `M=16`, zero 6.5 MB logit buffer; optional Basalt 2-bit Q2 proxy via `MGX_Q2_HEAD=1`).
- **NCCL-Free Asymmetric TP=2 + Dual-GPU CUDA Graphs:** Coherent sync flags + Write-Combined payload over pinned mapped host memory (`ld.global.cv.v4.u32` + `cuStreamWriteValue32_v2`/`cuStreamWaitValue32_v2`), adaptive BF16 (`M < 4`) / vectorized block-32 `Q8_0` (`M >= 4`), and fused All-Reduce + PostNorm + Residual + PreNorm + Dynamic INT8 Quant epilogue.
- **Grouped-Head (`G=16`) SM86 FP16 Tensor Core FlashAttention & Hybrid KV Cache:** Loads each K/V tile once across all 16 Q heads per GPU, with 2-token/CTA prefill attention (`attn_gqa16_tc_prefill2`), `__constant__` RoPE `inv_freq` LUT, lossless BF16 SWA-2048 ring buffers (39 layers), and per-token-head INT8 Global NoPE KV cache (13 layers, **0.49 GB/GPU at 131K context**).
- **Dual-GPU DFlash-2 + Zero Entropy Speculation (`ZE` / `MZE`) + Lossless `SuffixDrafterV5`:**
  - Runs the 5-layer bidirectional DFlash-2 drafter (`DFlashGroupedConv` + SM86 FP16 Tensor-Core split-KV attention + 2-GPU split FQ4 `lm_head` + lossless BF16 `CandidateSelector`) in **3.4–4.0 ms/step** (`1.80 GB` GPU0 VRAM) with target context commit overlapped on GPU0's side stream (`0.0–0.25 ms` amortized).
  - **`--spec-mode ze` (default, 100% distributionally exact):** Implements Stanford *Zero Entropy Speculation* (`arXiv:2612.25280`), turning DFlash-2's `15×16×16` bilinear Markov lattice into a **16-node speculative tree** verified inside the same `M=16` CUDA graph via deterministic Exponential-Race sampling — mathematically identical to standard `T=1.0, top_p=0.95, top_k=64` sampling.
  - **`--spec-mode mze` (opt-in, monotone):** Relaxes tree verification to accept drafted children with `p_target(child) >= p_target(race_winner)`, trading strict distributional exactness for another +15–30% speed (`230–359 tok/s`).
  - **`--burst-edit` (`SuffixDrafterV5`):** Raw Prompt Suffix Automaton (up to 32K) + Lazy JSON-escape/`+`-diff/`-`-diff Shadow SAM + O(1) Cursor Lock-On, verified **losslessly at `T=1.0`** via `ZE`/`MZE` (`285.3 tok/s`, `8.80 tok/step` on live multi-turn edits).
- **Single-Binary OpenAI & Anthropic Server + Embedded WebUI:** Serves `/v1/chat/completions`, `/v1/messages`, `/v1/models`, `/props`, `/slots`, `/health`, automatic KV prefix reuse, and an embedded llama.cpp WebUI at `/`.

---

## At a Glance (2× RTX 3090, 230 W Cap, `ctx=131072`)

### Core Engine Progression

| Benchmark (`2× RTX 3090`, 230 W cap, PCIe 4.0 x16 + PCIe 3.0 x4) | Baseline (`linear`) | `--spec-mode ze` (100% exact) | `--spec-mode mze` (opt-in) |
|---|---:|---:|---:|
| GPU0 / GPU1 VRAM (`ctx=131072` + DFlash-2) | 9.70 / 7.54 GB | **9.13 / 7.33 GB** (`-570 MB`) | **9.13 / 7.33 GB** |
| Prefill `pp=512` (TP=2) | 446 ms (1,148 tok/s) | **389.9 ms (1,313 tok/s)** | **389.9 ms (1,313 tok/s)** |
| Dense Decode `M=1` / Verify `M=16` (TP=2 Graphs) | 15.0 / 25.5 ms | **15.06 / 25.49 ms** | **15.06 / 25.49 ms** |
| DFlash-2 Draft + Ctx Commit Latency | 4.8 + 0.8 ms | **3.4–4.0 + 0.0–0.25 ms** | **3.4–4.0 + 0.0–0.25 ms** |
| Dijkstra Python (`384 tok, T=1.0, top_p=0.95, top_k=64`) | 177.4 tok/s (5.33/step) | **198.8 tok/s (6.00/step)** | **230.0 tok/s (6.98/step)** |

### Live Buckyball & Coding Gauntlet (`T=1.0, top_p=0.95, top_k=64, effort=low, --burst-edit`)

Measured end-to-end against `mgx serve` via [`probes/buckyball_gauntlet.py`](probes/buckyball_gauntlet.py):

| Task | `--spec-mode ze` (100% exact) | `--spec-mode mze` (monotone) |
|---|---:|---:|
| Turn 1: 3D C60 Buckyball (44×20 ANSI Braille PTY, 12 frames) | **PASS** — **204.0 tok/s** (`6.17/step`, 3,074 tok) | **234.2 tok/s** (`7.13/step`, 2,788 tok, 12 frames) |
| Turn 2: Live Burst-Edit (Golden Pentagons + Electron + HUD) | **PASS** — **285.3 tok/s** (**`8.80/step`**, 3,669 tok) | **265.0 tok/s** (`8.25/step`, 3,761 tok, 12 frames) |
| `planner_dp` (O(N log N) weighted interval scheduling) | **PASS** — **228.4 tok/s** (`6.78/step`, TTFT 221 ms) | **PASS** — **239.1 tok/s** (`7.11/step`, TTFT 222 ms) |
| `repair_sse` (chunked UTF-8/JSON incremental SSE parser) | **PASS** — **202.2 tok/s** (`6.02/step`, TTFT 222 ms) | **PASS** — **225.3 tok/s** (`6.71/step`, TTFT 223 ms) |
| `frame_meter` (exact 9-char progress meter + half-up rounding) | **PASS** — **210.1 tok/s** (`6.29/step`, TTFT 256 ms) | **PASS** — **358.8 tok/s** (**`10.33/step`**, TTFT 257 ms) |
| `ledger_csv` (bank/ledger integer-cent reconciliation) | **PASS** — **226.3 tok/s** (`6.69/step`, TTFT 120 ms) | **PASS** — **274.7 tok/s** (`8.15/step`, TTFT 121 ms) |

---

## Quantization Quality vs BF16 Teacher

Evaluated across 368 multi-domain tokens (Python code, 3D math, structured tool JSON, prose) via [`probes/eval_teacher_kl.py`](probes/eval_teacher_kl.py):

| Checkpoint | Precision | KL(BF16 \|\| q) | Top-1 Match | Perplexity (ΔPPL) | SM86 Tensor Core Path |
|---|---|---:|---:|---:|---|
| Official BF16 (`meta-models/Muse-Glimmer-1.5-30B`) | BF16 | 0.00000 | 100.00% | 3.3597 (ref) | — (56 GB, exceeds 2×3090) |
| **Meta QAD INT4 (`mgx`)** | **W4A8 (`FRAC_Q4_G256`)** | **0.08861** | **91.55%** | **3.2675 (-0.0922)** | **Native SM86 INT8 MMA (284 TOPS) + `__dp4a`** |
| Meta QAD INT4 | W4A16 (`FRAC_Q4_G256`) | 0.07247 | 92.37% | 3.3229 (-0.0367) | FP16 MMA (142 TFLOPS) |
| Meta QAD NVFP4 | E2M1 + E4M3 (bs=16) | 0.04046 | 94.55% | 3.4706 (+0.1109) | Software dequant only on SM86 |

---

## Quick Start

```bash
# 1. Build (sm_86 for RTX 3090; adjust CUDA_ARCHS for 4090=89 / 5090=120)
git clone https://github.com/lxe/mgx.git && cd mgx
CUDA_ARCHS=86 cargo build --release -p mgx-server --features cuda

# 2. Download pre-packed zero-loss .mgx checkpoints (target 16 GB + DFlash-2 1.7 GB)
hf download lxe/Muse-Glimmer-1.5-30B-mgx --local-dir ./mgx-models

# 3. Start the server on :8080 (exact ZE tree speculation + lossless SuffixDrafterV5 + 131K ctx)
./target/release/mgx serve \
  --model ./mgx-models/muse-glimmer-1.5-30b-int4.mgx \
  --draft ./mgx-models/muse-glimmer-1.5-30b-dflash2-int4.mgx \
  --topology tp2 --ctx 131072 --effort low --spec-mode ze --burst-edit \
  --host 0.0.0.0 --port 8080
```

Open **http://localhost:8080/** for the embedded WebUI, or point any OpenAI client at `http://localhost:8080/v1` / Anthropic client at `http://localhost:8080`.

### Packing From Official Upstream Checkpoints

If you prefer to pack the `.mgx` files yourself directly from Meta's HuggingFace checkpoints (`meta-models/Muse-Glimmer-1.5-30B-INT4` and `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`):

```bash
python3 quant/pack_mgx.py int4 --src /path/to/Muse-Glimmer-1.5-30B-INT4 --out muse-glimmer-1.5-30b-int4.mgx
python3 quant/pack_mgx.py dflash2 --src /path/to/Muse-Glimmer-1.5-30B-INT4-assistant --out muse-glimmer-1.5-30b-dflash2-int4.mgx
```

### Verification & Benchmarking

```bash
# Verify 0.0003 logit parity vs PyTorch W4A8 golden reference
./target/release/mgx verify --model ./mgx-models/muse-glimmer-1.5-30b-int4.mgx --golden probes/golden_int4.json --topology tp2

# Verify DFlash-2 draft acceptance parity
./target/release/mgx verify-dflash --model ./mgx-models/muse-glimmer-1.5-30b-int4.mgx --draft ./mgx-models/muse-glimmer-1.5-30b-dflash2-int4.mgx --golden probes/golden_dflash2.json --topology tp2

# Profile kernel timings (M=1, M=16, M=512)
./target/release/mgx bench --model ./mgx-models/muse-glimmer-1.5-30b-int4.mgx --topology tp2 --ctx 131072 --profile

# Run the live Buckyball & Coding Gauntlet
python3 probes/buckyball_gauntlet.py --url http://127.0.0.1:8080 --tag ze --effort low
```

---

## License

MIT — see [LICENSE](LICENSE). Upstream model weights ([`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), [`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4), [`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)) are Apache-2.0.
