<h1 align="center">mgx</h1>

<p align="center">
  <b>Native Rust + CUDA (<code>sm_86</code>) &amp; Apple Silicon Metal 4.1 NAX inference engine for <a href="https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B">Meta Muse-Glimmer-1.5-30B</a></b>
</p>

<p align="center">
  <a href="https://huggingface.co/lxe/Muse-Glimmer-1.5-30B-mgx"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-Muse--Glimmer--1.5--30B--mgx-yellow" alt="HF Checkpoint"></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-stable-orange?logo=rust" alt="Rust"></a>
  <a href="https://developer.nvidia.com/cuda-toolkit"><img src="https://img.shields.io/badge/CUDA-sm__86-76B900?logo=nvidia" alt="CUDA sm_86"></a>
  <a href="https://developer.apple.com/metal/"><img src="https://img.shields.io/badge/Metal-4.1%20NAX-000000?logo=apple" alt="Metal 4.1 NAX"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="License: MIT"></a>
</p>

`mgx` runs **Meta's `Muse-Glimmer-1.5-30B`** (29.6B dense hybrid SWA-2048 / Global-NoPE LLM + official 5-layer **DFlash-2** block-16 drafter) natively in **zero-Python Rust** with two hand-tuned GPU backends sharing the same `.mgx` zero-loss checkpoints, exact `ZE`/`MZE` tree speculation, `SuffixDrafterV5` burst-editing, and OpenAI/Anthropic + WebUI server:

- **Apple Silicon Metal 4.1 NAX (`--features metal`, M5 Ultra):** Single-command-buffer Metal 4.1 `matmul2d` NAX kernels with load-time `MatmulLaneQuads` weight repacking, FP16-pipe zero-SMEM register-direct FQ4 GEMMs, zero-SMEM-KV lazy-rescale FlashAttention, 8-SG Split-K NAX DFlash-2, and a **native 50-layer BF16 ViT-G/14 Vision Tower** — hitting **19.11 ms `M=16` verify** (faster than its own `M=1`!), **260–335 tok/s** exact `ZE` (`T=1.0`), **981.3 tok/s** lossless BurstEdit, **1,891 tok/s** prefill, **66.2 ms** (`504×560`, 360 tok) / **223.4 ms** (`1280×800`, 1,260 tok) lossless vision encoding (`cos_sim=0.999766`), and full **1,048,576 (1M) context** in **33.48 GB** unified memory.
- **Dual Consumer NVIDIA GPUs (`--features cuda`, 2× RTX 3090 `sm_86`):** NCCL-free asymmetric TP=2 CUDA Graphs + dual-resident PP=2 prefill over PCIe 4.0 x16 + PCIe 3.0 x4 PCH slots with W4A8 `cp.async` INT8 Tensor Core GEMMs — hitting **220–284 tok/s** exact `ZE` (`T=1.0`), **791.4 tok/s** lossless BurstEdit, and **1,952–2,010 tok/s** prefill.

<p align="center">
  <img src="assets/mgx-buckyball-m5-ultra-ze-turn1.png" width="96%" alt="mgx M5 Ultra Turn 1: 3D C60 Buckyball in 44x20 ANSI Braille PTY (272.0 tok/s, exact ZE speculation at T=1.0)"><br>
  <img src="assets/mgx-buckyball-m5-ultra-ze-turn2.png" width="96%" alt="mgx M5 Ultra Turn 2 Burst-Edit: Golden Pentagons + Orbiting Electron + HUD (330.1 tok/s, 8.24 tok/step, exact ZE + M=32 SuffixDrafterV5 at T=1.0)">
</p>

---

## Core Features

- **Exact Meta QAD `FRAC_Q4_G256` × Dynamic INT8 (`W4A8`) Kernels (`sm_86`):** Unpacks Meta's 4-bit asymmetric group-256 weights `(q + offset_g) * scale_g` directly into signed INT8 with 1 shift + 1 mask (0.25 INT ops/weight). Achieves **0.0003 logit parity** (TP=2) / **0.092 logit parity** (BF16 PP=2) vs PyTorch W4A8 with dedicated SM86 kernels across all regimes:
  - **Decode (`M <= 4`):** 2-row/warp coalesced `__dp4a` GEMV (~755 GB/s HBM under 230 W cap; **14.31 ms/tok = 69.9 tok/s** dense).
  - **Verify (`M = 16`):** **3-stage `cp.async`** SM86 INT8 Tensor Core GEMMs with coalesced group-major `sc_off_gm` (`[n_groups, N]` loaded inside `cp.async`), 1 single `__syncthreads()` per K-group, and shape-aware `BN=64` (`mlp_gu` at **743 GB/s**) / `BN=32` (`qkvg`/`o_proj`/`mlp_dn`) dispatch (**9.75 ms** total GEMMs across all 52 layers, **`22.48 ms/step`** graphed).
  - **Wide Burst-Edit Verify (`M = 32`):** `BM=32, BN=64` single-weight-read Tensor Core GEMM + 4-way split-KV attention + sliced fused Top-K `lm_head` inside a dedicated Dual-GPU CUDA Graph (**`37.53 ms/step`** -> **791.4 tok/s** pure lossless `T=1.0` code editing!).
  - **Prefill (`M >= 64`):** 8-warp `BM=64, BN=64, BK=256` 2-stage `cp.async` INT8 Tensor Core GEMM.
  - **Fused 2-GPU Top-K `lm_head`:** 2-stage `cp.async` `BN=64` coalesced `sc_off_gm` fused Top-4/CTA exact FQ4 projection (**0.52 ms** at `M=16`, zero 6.5 MB logit buffer; optional Basalt 2-bit Q2 proxy via `MGX_Q2_HEAD=1`).
- **Hybrid Dual-Resident PP=2 Prefill + NCCL-Free Asymmetric TP=2 Decode:**
  - **Prefill (PP=2, default, opt-out `MGX_PP2_PREFILL=0`):** Mirrors the complement half of each GPU's pipeline layers (`+3.28 GB/GPU` weights + `+0.24 GB/GPU` shadow KV; total **11.11 / 11.15 GB** at `ctx=131072`) so GPU0 runs full layers `0..25` and GPU1 runs full layers `26..51` across micro-batches (`MB=128`) with **zero TP=2 all-reduces** and a single ~3 ms bidirectional DMA KV sync — pushing `pp=512` to **1,952 tok/s (`1.49×`)** and `pp=2048` single-pipeline streaming to **2,010 tok/s**!
  - **Decode / Verify (TP=2 Dual-GPU CUDA Graphs):** Coherent sync flags + Write-Combined payload over pinned mapped host memory (`ld.global.cv.v4.u32` + `cuStreamWriteValue32_v2`/`cuStreamWaitValue32_v2`), adaptive BF16 (`M < 4`) / vectorized block-32 `Q8_0` (`M >= 4`; opt-in `Q4_0` via `MGX_TP2_Q4=1|2`), and fused All-Reduce + PostNorm + Residual + PreNorm + Dynamic INT8 Quant epilogue.
- **Grouped-Head (`G=16`) SM86 FP16 Tensor Core FlashAttention & Hybrid KV Cache:** Loads each K/V tile once across all 16 Q heads per GPU, with 2-token/CTA prefill attention (`attn_gqa16_tc_prefill2`), `__constant__` RoPE `inv_freq` LUT, lossless BF16 SWA-2048 ring buffers (39 layers), and per-token-head INT8 Global NoPE KV cache (13 layers, **0.49 GB/GPU at 131K context**).
- **Dual-GPU DFlash-2 + Zero Entropy Speculation (`ZE` / `MZE`) + Lossless Wide `M=32` `SuffixDrafterV5`:**
  - Runs the 5-layer bidirectional DFlash-2 drafter (`DFlashGroupedConv` + SM86 FP16 Tensor-Core split-KV attention + 2-GPU split FQ4 `lm_head` + lossless BF16 `CandidateSelector`) in **3.1 ms/step** (`1.80 GB` GPU0 VRAM) with target context commit overlapped on GPU0's side stream (`0.0–0.25 ms` amortized).
  - **`--spec-mode ze` (default, 100% distributionally exact):** Implements Stanford *Zero Entropy Speculation* (`arXiv:2612.25280`), turning DFlash-2's `15×16×16` bilinear Markov lattice into a **16-node speculative tree** verified inside the same `M=16` CUDA graph via deterministic Exponential-Race sampling — mathematically identical to standard `T=1.0, top_p=0.95, top_k=64` sampling.
  - **`--spec-mode mze` (opt-in, monotone):** Relaxes tree verification to accept drafted children with `p_target(child) >= p_target(race_winner)`, trading strict distributional exactness for another +15–35% speed (**240–368 tok/s**).
  - **`--burst-edit` (`SuffixDrafterV5` + Wide `M=32` Verify):** Raw Prompt Suffix Automaton (up to 32K) + Lazy JSON-escape/`+`-diff/` `-diff Shadow SAM + O(1) Cursor Lock-On. On high-confidence copy bursts (`cursor locked` or `>= 10`-token SAM match with `>= 31` continuation tokens), dispatches a **32-token CUDA-graphed linear verify** verified **losslessly at `T=1.0`** via `ZE`/`MZE` — hitting **791.4 tok/s (`29.96 tok/step`)** on pure code edits and **283.7–307.4 tok/s** on multi-turn reasoning + edit workloads!
- **Apple Silicon Metal 4.1 NAX Backend (`crates/mgx-metal`, `Apple10` / M5 Ultra):**
  - **Load-Time `MatmulLaneQuads` GPU Repack (`qw_nax`):** Repacks row-major `FRAC_Q4_G256` weights in-place at load time into M5-NAX-native `[N/32, n_groups, 8, 32]` of `uint4` (0 B extra weight RAM; drops the 420 MB `sc_off` mirror for **13.67 GB** target weights + **1.91 GB** BF16 KV at `ctx=131072` + **1.84 GB** DFlash-2 = **17.42 GB** total). Every SIMD lane executes a single 512B-coalesced `uint4` load per 32-K step.
  - **FP16-Pipe Zero-SMEM Register-Direct NAX (`matmul2d`):** Dequantizes 4-bit nibbles via IEEE-754 half-precision bit-insertion `(as_type<half>(0x6400 | q) - 1024.0h) * scale + offset` directly into a `half` register `cooperative_tensor` multiplied against a `device bfloat` activation tensor via native `bfloat × half` NAX — zero shared memory and zero threadgroup barriers in the K-loop, tightening golden logit parity to **0.0898** (`Top-1 "Paris"` exact):
    - **`M=1..4` Decode:** 8-SG `qw_nax` `uint4` GEMV (**19.38 ms/tok = 51.6 tok/s**, ~960 GB/s effective bandwidth; `lm_head` **0.745 ms** across 320 CTAs).
    - **`M=5..16` Verify:** 8-SG `16×32×32` NAX GEMMs (**15.85 ms** GEMMs across all 52 layers, **`19.11 ms/step` total** — faster than `M=1`!).
    - **`M=17..32` BurstEdit Verify:** 4-SG `32×32×32` NAX GEMMs + single-pass `32×32×32` `lm_head` (**`31.87 ms/step`** → **981.3 tok/s** pure lossless `T=1.0` code editing!).
    - **`M>=33` / Prefill:** 2-SG K-split `32×32×32` NAX GEMMs (**`54.26 ms`** at `M=64`, **1,873 tok/s** at `pp=512`, **1,891 tok/s** at `pp=2048`).
  - **Zero-SMEM-KV Lazy-Rescale NAX FlashAttention:** Contiguous `[n_kv=2, M, 16, 128]` `q_rot` layout (2 tokens = 32 contiguous Q rows), `device` tensor Q/K/V loads, register-resident FP32 `O`, base-2 lazy softmax rescale (`kLazyThreshold = 8.0f`, finite `-1e20f` mask), and only **2 barriers per 64-key tile** (**1.35 ms** at `M=1`, **1.88 ms** at `M=16`, **2.29 ms** at `M=32`, **13.66 ms** at `pp=512`).
  - **Single-CB Metal 4.1 NAX DFlash-2:** 8-SG Split-K `16×16×64` `device×device` NAX `kproj` (`0.320 ms` across 10 projections) + `32×64×128` NAX bidirectional FlashAttention (`0.127 ms` across 5 layers) + overlapped context commit (**3.34 ms/step**, **10/15** golden acceptance).
  - **Single-CB 50-Layer BF16 ViT-G/14 Vision Tower (`--vision`, `3.84 GB`):** Lossless BF16 vision encoder (`D=1536, 16 heads, head_dim=96, I=8960`; 37 window + 13 full attention layers) with algebraic `temporal_patch_size=2` patch folding, `128×128` 8-SG `dynamic_extent` SLC-swizzled NAX GEMMs (**121.5 TFLOPS** on `fc2`, ~91.5% of M5 Ultra peak silicon) with register-direct fused bias/residual/single-SFU `exp2` exact GELU epilogues, single-call `64×64×96` 8-SG NAX bidirectional FlashAttention, vectorized `bfloat4` 2D axial RoPE (**998 GB/s**), fused `reverse_permute + ln_post + channel-major 2×2 pixel_shuffle`, 16-entry encoded-image LRU cache, and collision-free `0x8000_0000 | hash31` multimodal KV prefix caching (**`66.23 ms`** for `504×560` / `cos_sim=0.999766` vs PyTorch BF16; **`223.40 ms`** for `1280×800` desktop screenshots).
- **Single-Binary OpenAI & Anthropic Server + Native Tool Calling + Embedded WebUI:** Serves `/v1/chat/completions`, `/v1/messages`, `/v1/models`, `/props` (`"modalities": {"vision": true}`), `/slots`, `/health`, native Muse-Glimmer `<atem:function_calls>` tool calling (with parallel calls, schema-aware coercion, and globally unique call IDs), automatic text & multimodal KV prefix reuse, and an embedded llama.cpp WebUI at `/`.

---

## At a Glance: Apple M5 Ultra (Metal 4.1 NAX) vs 2× RTX 3090 (CUDA `sm_86`)

### Core Engine Benchmarks (`ctx=131072`, `FRAC_Q4_G256` + DFlash-2)

| Benchmark | 2× RTX 3090 Wave 5 (CUDA `sm_86`, 460 W) | **Apple M5 Ultra Wave 9 (Metal 4.1 NAX)** |
|---|---:|---:|
| Resident Memory (`ctx=131072` + DFlash-2) | 24.06 GB (12.91 + 11.15 GB, PP=2) | **17.42 GB** (13.67 + 1.91 KV + 1.84 DF2) |
| Prefill `pp=512` / `pp=2048` | **262.3 ms (1,952 tok/s)** / **1,019 ms (2,010 tok/s)** *(PP=2)* | **273.3 ms (1,873 tok/s)** / **1,083 ms (1,891 tok/s)** |
| Dense Decode `M=1` | **14.31 ms** (69.9 tok/s) | 19.38 ms (51.6 tok/s, ~960 GB/s DRAM) |
| Speculative Verify `M=16` | 22.48 ms | **19.11 ms** *(+17.6% faster; faster than `M=1`!)* |
| Wide BurstEdit Verify `M=32` / `M=64` | 37.53 ms / — | **31.87 ms** *(+17.8% faster)* / **54.26 ms** |
| DFlash-2 Draft + Ctx Commit | **3.10 + 0.0–0.25 ms** | **3.34 + 0.13–0.31 ms** |
| Combined `M=16` + DFlash-2 Step | 25.78 ms | **22.64 ms** *(+13.9% faster)* |
| Dijkstra Python (`384t, T=1.0`, `--spec-mode ze`) | 220.2 tok/s (`6.00/step`) | **260.6 tok/s** (`5.91/step`, +18.3%) |
| Dijkstra Python (`384t, T=0.0`, Greedy) | — | **303.7 tok/s** (`6.86/step`) |
| Dijkstra Python (`384t, T=1.0`, `--spec-mode mze`) | 243.3 tok/s | **319.3 tok/s** (`7.25/step`, +31.2%) |
| Pure Code Burst-Edit (`T=1.0, no-think, M=32 ZE`) | 791.4 tok/s (`29.96/step`) | **981.3 tok/s** (`31.00/step`, +24.0%) |
| Vision 50L BF16 ViT-G/14 (`504×560`, 360 tok / `1280×800`, 1,260 tok) | — | **66.23 ms** (`cos_sim=0.999766`) / **223.40 ms** (**121.5 TFLOPS**) |

### Live Buckyball & Coding Gauntlet (`T=1.0, top_p=0.95, top_k=64, effort=low, --burst-edit`)

Measured end-to-end against `mgx serve` via [`probes/buckyball_gauntlet.py`](probes/buckyball_gauntlet.py):

| Task | **M5 Ultra Metal 4.1 (`ze`, 100% exact)** | 2× RTX 3090 CUDA (`ze`, 100% exact) | 2× RTX 3090 CUDA (`mze`, opt-in) |
|---|---:|---:|---:|
| Turn 1: 3D C60 Buckyball (44×20 PTY, 12 frames) | **PASS — 272.0 tok/s** (`6.33/step`, TTFT 245 ms) | PASS — 229.3 tok/s (`6.26/step`) | PASS — 252.0 tok/s (`6.91/step`) |
| Turn 2: Live Burst-Edit (Pentagons + Electron + HUD) | **PASS — 330.1 tok/s** (`8.24/step`, 20/20 lines) | PASS — 283.7 tok/s (`8.70/step`) | PASS — 307.4 tok/s (`9.44/step`) |
| `planner_dp` (O(N log N) weighted interval DP) | **PASS — 288.1 tok/s** (`6.60/step`, TTFT 180 ms) | PASS — 234.5 tok/s (`6.22/step`, 189 ms) | PASS — 314.9 tok/s (`8.34/step`, 184 ms) |
| `repair_sse` (chunked UTF-8/JSON SSE parser) | **PASS — 298.3 tok/s** (`6.84/step`, TTFT 179 ms) | PASS — 234.1 tok/s (`6.23/step`, 189 ms) | PASS — 240.2 tok/s (`6.39/step`, 193 ms) |
| `frame_meter` (9-char progress meter + half-up) | **PASS — 288.5 tok/s** (`6.61/step`, TTFT 190 ms) | PASS — 218.1 tok/s (`5.90/step`, 222 ms) | PASS — 367.8 tok/s (`10.28/step`, 214 ms) |
| `ledger_csv` (bank/ledger integer-cent diff) | **PASS — 335.8 tok/s** (`7.72/step`, TTFT 109 ms) | PASS — 246.4 tok/s (`6.57/step`, 117 ms) | PASS — 273.5 tok/s (`7.34/step`, 117 ms) |

> **Note on `Q4_0` TP=2 exchange (`MGX_TP2_Q4=1|2`, opt-in):** Block-32 symmetric `Q4_0` halves PCIe activation traffic vs `Q8_0` and drops `M=16` verify latency from `22.71 → 20.32 ms` (`-10.5%`), but its `~0.065` logit noise reduces DFlash-2 greedy acceptance by `-15.5%` (`6.40 → 5.41 tok/step`), making end-to-end speculative decode `-5.2%` slower (`235.1 → 222.8 tok/s`). Lossless `Q8_0` therefore remains the default.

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

### Apple Silicon (Metal 4.1 NAX — M5 Ultra / M5 Max, macOS 26.2+ / Xcode Metal 4)

```bash
git clone https://github.com/lxe/mgx.git && cd mgx
cargo build --release -p mgx-server --features metal

# Download pre-packed zero-loss .mgx checkpoints (target 16 GB + DFlash-2 1.7 GB + Vision 3.6 GB)
hf download lxe/Muse-Glimmer-1.5-30B-mgx --local-dir ./mgx-models

# Start the server on :8085 (1M ctx + exact ZE tree speculation + lossless SuffixDrafterV5 + 50L BF16 Vision)
./target/release/mgx serve \
  --model ./mgx-models/muse-glimmer-1.5-30b-int4.mgx \
  --draft ./mgx-models/muse-glimmer-1.5-30b-dflash2-int4.mgx \
  --vision ./mgx-models/muse-glimmer-1.5-30b-vision-bf16.mgx \
  --ctx 1048576 --effort low --spec-mode ze --burst-edit \
  --host 0.0.0.0 --port 8085
```

### NVIDIA CUDA (`sm_86` RTX 3090; adjust `CUDA_ARCHS` for 4090=89 / 5090=120)

```bash
git clone https://github.com/lxe/mgx.git && cd mgx
CUDA_ARCHS=86 cargo build --release -p mgx-server --features cuda

# Download pre-packed zero-loss .mgx checkpoints (target 16 GB + DFlash-2 1.7 GB)
hf download lxe/Muse-Glimmer-1.5-30B-mgx --local-dir ./mgx-models

# Start the server on :8080 (exact ZE tree speculation + lossless SuffixDrafterV5 + 131K ctx)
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
python3 quant/pack_mgx.py vision-bf16 --src /path/to/Muse-Glimmer-1.5-30B --out muse-glimmer-1.5-30b-vision-bf16.mgx
```

### Verification & Benchmarking

```bash
# Verify 0.0003 logit parity vs PyTorch W4A8 golden reference
./target/release/mgx verify --model ./mgx-models/muse-glimmer-1.5-30b-int4.mgx --golden probes/golden_int4.json --topology tp2

# Verify DFlash-2 draft acceptance parity
./target/release/mgx verify-dflash --model ./mgx-models/muse-glimmer-1.5-30b-int4.mgx --draft ./mgx-models/muse-glimmer-1.5-30b-dflash2-int4.mgx --golden probes/golden_dflash2.json --topology tp2

# Verify 50-layer BF16 Vision Tower parity (cos_sim=0.999766 vs PyTorch BF16)
./target/release/mgx verify-vision --model ./mgx-models/muse-glimmer-1.5-30b-int4.mgx --vision ./mgx-models/muse-glimmer-1.5-30b-vision-bf16.mgx --golden probes/golden_vision.json --image /path/to/test.png

# Profile kernel timings (M=1, M=16, M=512)
./target/release/mgx bench --model ./mgx-models/muse-glimmer-1.5-30b-int4.mgx --topology tp2 --ctx 131072 --profile

# Run the live Buckyball & Coding Gauntlet
python3 probes/buckyball_gauntlet.py --url http://127.0.0.1:8080 --tag ze --effort low
```

---

## License

MIT — see [LICENSE](LICENSE). Upstream model weights ([`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), [`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4), [`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)) are Apache-2.0.
