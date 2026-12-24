# `mgx` Architecture & Internals

This document covers the internal design of `mgx`: crate structure, Metal 4.1 NAX and CUDA `sm_86` kernels, DFlash-2 + Zero Entropy Speculation (`ZE`/`MZE`) + `SuffixDrafterV5`, the Layer-1 Sparse Engram Graft, HTTP API endpoints, and environment knobs.

---

## 1. Repository & Crate Layout

| Path | Responsibility |
|---|---|
| `crates/mgx-core` | Zero-copy 64B-aligned `.mgx` container reader, Muse-Glimmer chat template & `<atem:function_calls>` parser/renderer, vision image preprocessing (`vision.rs`), and Layer-1 Sparse Engram Graft pure-Rust `mmap` lookup bridge (`engram.rs`) |
| `crates/mgx-metal` | Apple Silicon Metal 4.1 NAX backend (`Apple10` / M5) — Objective-C++ runtime (`native/src/engine.mm`), 6 Metal shader libraries (`shaders/00_common.metal`–`05_engram.metal`), Rust FFI wrapper (`src/lib.rs`) |
| `crates/mgx-cuda` | NVIDIA CUDA `sm_86`+ backend — dual-GPU TP=2 CUDA Graphs, dual-resident PP=2 prefill, P2P/pinned-WC handoff (`handoff.rs`), DFlash-2 (`dflash2.rs`), and PTX/CUDA kernels (`src/kernels/`) |
| `crates/mgx-server` | CLI (`serve`, `verify`, `verify-dflash`, `verify-vision`, `eval-engram`, `bench`, `gen`), OpenAI + Anthropic Axum HTTP server (`server.rs`), `ZE`/`MZE` tree verifier (`sampling.rs`), `SuffixDrafterV5`, and embedded llama.cpp WebUI (`webui/`) |
| `quant/pack_mgx.py` | Zero-loss `.mgx` packer from Meta HuggingFace checkpoints (`int4`, `dflash2`, `vision-bf16`) |
| `probes/` | Golden logit/vision generators (`gen_golden_*.py`), KL teacher eval (`eval_teacher_kl.py`), and live coding gauntlet (`buckyball_gauntlet.py`) |

---

## 2. Apple Silicon Metal 4.1 NAX Backend (`crates/mgx-metal`)

Compiled with `--features metal` (requires macOS 26.2+ / Xcode Metal 4 toolchain). Both backends expose the same `MgxEngine` interface; `--topology` is accepted for CLI symmetry and maps to single unified-memory Metal execution.

### Shader Modules

| Shader | Purpose |
|---|---|
| `shaders/00_common.metal` | RMSNorm, RoPE, SiLU-gated MLP ops, sigmoid attention gating, embedding lookup, `qw_nax` load-time repacker |
| `shaders/01_fq4_gemm.metal` | Native `FRAC_Q4_G256` (`W4A16`) GEMV (`M<=4`), 8-SG `16×32×32` NAX verify (`M=5..16`), 4-SG `32×32×32` NAX BurstEdit (`M=17..32`), 2-SG K-split NAX prefill (`M>=33`), and fused `lm_head` |
| `shaders/02_attention.metal` | Zero-SMEM-KV lazy-rescale NAX FlashAttention for both SWA-2048 ring buffers (39 layers) and Global NoPE KV cache (13 layers) |
| `shaders/03_dflash2.metal` | Single-command-buffer Metal 4.1 NAX 5-layer DFlash-2 drafter (`DFlashGroupedConv`, 8-SG Split-K `16×16×64` `kproj`, `32×64×128` bidirectional FlashAttention, `CandidateSelector`) |
| `shaders/04_vision.metal` | Single-CB 50-layer lossless BF16 ViT-G/14 vision encoder (`128×128` 8-SG SLC-swizzled NAX GEMMs, fused bias/residual/exact GELU epilogues, `64×64×96` NAX FlashAttention, `bfloat4` 2D axial RoPE, fused `reverse_permute + ln_post + 2×2 pixel_shuffle`) |
| `shaders/05_engram.metal` | Layer-1 Sparse Engram Graft (`engram_norm_bf16`, multi-M `engram_bf16_gemv`, zero-SMEM `64×64` NAX `engram_bf16_gemm_nax`, fused `engram_gate_add_prenorm_gsum`) |

### Key Metal 4.1 NAX Optimizations

- **Load-Time `MatmulLaneQuads` GPU Repack (`qw_nax`):** Row-major `FRAC_Q4_G256` weights are repacked in-place on the GPU (~4 s startup, `0 B` extra weight RAM; drops the 420 MB `sc_off` mirror) into `[N/32, n_groups, 8, 32]` of `uint4`. Every SIMD lane executes a single 512B-coalesced `uint4` load per 32-K step.
- **FP16-Pipe Zero-SMEM Register-Direct NAX:** Unpacks 4-bit nibbles via IEEE-754 half bit-insertion `(as_type<half>(0x6400 | q) - 1024.0h) * scale + offset` directly into a `half` register `cooperative_tensor` multiplied against `device bfloat` activations via native `bfloat × half` NAX — zero shared memory and zero barriers in the K-loop (`0.0898` golden logit parity vs PyTorch W4A8, `"Paris"` Top-1 exact).
- **Zero-SMEM-KV Lazy-Rescale NAX FlashAttention:** Uses contiguous `[n_kv=2, M, 16, 128]` `q_rot` layout (2 tokens = 32 contiguous Q rows), `device` tensor Q/K/V loads, register-resident FP32 `O`, base-2 lazy softmax rescale (`kLazyThreshold = 8.0f`, finite `-1e20f` mask), and only **2 barriers per 64-key tile** (`1.35 ms` at `M=1`, `1.88 ms` at `M=16`, `2.29 ms` at `M=32`, `13.66 ms` at `pp=512`).
- **50-Layer BF16 ViT-G/14 Vision Tower (`--vision`, `3.84 GB`):** `D=1536, 16 heads, head_dim=96, I=8960` (37 window + 13 full attention layers) with algebraic `temporal_patch_size=2` patch folding, `128×128` NAX GEMMs hitting **121.5 TFLOPS** on `fc2` (~91.5% of M5 Ultra peak), `998 GB/s` 2D axial RoPE, 16-entry encoded-image LRU cache, and collision-free `0x8000_0000 | hash31` multimodal KV prefix hashing.

---

## 3. NVIDIA CUDA `sm_86` Backend (`crates/mgx-cuda`)

Compiled with `CUDA_ARCHS=86 cargo build --release -p mgx-server --features cuda` (set `CUDA_ARCHS=89` for RTX 4090 or `120` for RTX 5090).

### Kernel Regimes (`FRAC_Q4_G256` × Dynamic INT8 `W4A8`)

Unpacks Meta's 4-bit asymmetric group-256 weights `(q + offset_g) * scale_g` into signed INT8 with 1 shift + 1 mask (`0.25` INT ops/weight), achieving **0.0003 logit parity** (TP=2) / **0.092 logit parity** (BF16 PP=2) vs PyTorch W4A8:

- **Decode (`M <= 4`):** 2-row/warp coalesced `__dp4a` GEMV (~755 GB/s HBM under 230 W cap; `14.31 ms/tok = 69.9 tok/s`).
- **Verify (`M = 16`):** 3-stage `cp.async` SM86 INT8 Tensor Core GEMMs with coalesced group-major `sc_off_gm` (`[n_groups, N]`), 1 `__syncthreads()` per K-group, shape-aware `BN=64` (`mlp_gu` at 743 GB/s) / `BN=32` (`qkvg`/`o_proj`/`mlp_dn`) dispatch (`9.75 ms` total GEMMs across 52 layers, `22.48 ms/step` graphed).
- **Wide BurstEdit Verify (`M = 32`):** `BM=32, BN=64` single-weight-read Tensor Core GEMM + 4-way split-KV attention + sliced fused Top-K `lm_head` inside a dedicated Dual-GPU CUDA Graph (`37.53 ms/step`).
- **Prefill (`M >= 64`):** 8-warp `BM=64, BN=64, BK=256` 2-stage `cp.async` INT8 Tensor Core GEMM.
- **Fused 2-GPU Top-K `lm_head`:** 2-stage `cp.async` `BN=64` coalesced `sc_off_gm` fused Top-4/CTA exact FQ4 projection (`0.52 ms` at `M=16`, zero 6.5 MB logit buffer).
- **Grouped-Head (`G=16`) FlashAttention & Hybrid KV:** Loads each K/V tile once across all 16 Q heads per GPU, 2-token/CTA prefill (`attn_gqa16_tc_prefill2`), `__constant__` RoPE `inv_freq` LUT, lossless BF16 SWA-2048 ring buffers (39 layers), and per-token-head INT8 Global NoPE KV cache (13 layers, `0.49 GB/GPU` at 131K context).

### Hybrid Dual-Resident PP=2 Prefill + NCCL-Free Asymmetric TP=2 Decode

- **Prefill (PP=2, default):** Mirrors the complement half of each GPU's pipeline layers (`+3.28 GB/GPU` weights + `+0.24 GB/GPU` shadow KV; total `11.11 / 11.15 GB` at `ctx=131072`) so GPU0 runs full layers `0..25` and GPU1 runs full layers `26..51` across micro-batches (`MB=128`) with zero TP=2 all-reduces and a single ~3 ms bidirectional DMA KV sync (`1,952 tok/s` at `pp=512`, `2,010 tok/s` at `pp=2048`).
- **Decode / Verify (TP=2 Dual-GPU CUDA Graphs):** Coherent sync flags + Write-Combined payload over pinned mapped host memory (`ld.global.cv.v4.u32` + `cuStreamWriteValue32_v2`/`cuStreamWaitValue32_v2`), adaptive BF16 (`M < 4`) / vectorized block-32 `Q8_0` (`M >= 4`), and fused All-Reduce + PostNorm + Residual + PreNorm + Dynamic INT8 Quant epilogue.
- **`Q4_0` TP=2 Tradeoff (`MGX_TP2_Q4=1|2`, opt-in):** Block-32 symmetric `Q4_0` halves PCIe activation traffic and drops `M=16` verify latency from `22.71 → 20.32 ms` (`-10.5%`), but its `~0.065` logit noise cuts DFlash-2 acceptance by `-15.5%` (`6.40 → 5.41 tok/step`), making end-to-end speculative decode `-5.2%` slower (`235.1 → 222.8 tok/s`). Lossless `Q8_0` remains the default.

---

## 4. Speculative Decoding Pipeline (`DFlash-2` + `ZE`/`MZE` + `SuffixDrafterV5`)

- **DFlash-2 Drafter:** 5-layer bidirectional drafter (`DFlashGroupedConv` + FlashAttention + split FQ4 `lm_head` + lossless BF16 `CandidateSelector`) running in `3.10 ms` (CUDA) / `3.34 ms` (Metal) with overlapped target context commit (`0.0–0.31 ms` amortized).
- **`--spec-mode ze` (default, 100% distributionally exact):** Converts DFlash-2's `15×16×16` bilinear Markov lattice into a 16-node tree verified inside the `M=16` graph via Stanford *Zero Entropy Speculation* (`arXiv:2612.25280`) deterministic Exponential-Race sampling.
- **`--spec-mode mze` (opt-in, monotone):** Relaxes tree verification to accept drafted children with `p_target(child) >= p_target(race_winner)`, trading strict distributional exactness for +15–35% throughput.
- **`--spec-mode linear`:** Standard linear chain verification (no tree branching).
- **`--burst-edit` (`SuffixDrafterV5`):** Maintains a raw prompt Suffix Automaton (up to 32K tokens) plus lazy JSON-escape / `+`-diff / `-`-diff shadow views and an O(1) cursor lock-on. When locked on or matched (`>= 10` tokens with `>= 31` continuation tokens), dispatches a 32-token linear verify verified losslessly under `ZE`/`MZE`.

---

## 5. Layer-1 Sparse Engram Graft V3 (Metal 4.1 NAX)

Implemented in [`crates/mgx-core/src/engram.rs`](../crates/mgx-core/src/engram.rs) and [`crates/mgx-metal/shaders/05_engram.metal`](../crates/mgx-metal/shaders/05_engram.metal):

1. **Pure-Rust Tokenizer Bridge & Zero-Syscall `mmap` Lookup:** Decodes recipient Muse-Glimmer ByteLevel BPE tokens through an RFC 3629 causal UTF-8 suffix window into DeepSeek-V4.1's NFKC-normalized compressed vocabulary (`129,280 → 99,092`), hashes 24 heads of 2/3/4-grams with DeepSeek-V4.1's Layer-1 primes/multipliers, and reads FP8 E4M3FN + UE8M0 rows (`D_eng = 6144 = 24 × 256`) directly from `mmap`ed `model-00047-of-00048.safetensors` (no full-table copy into RAM).
2. **Concurrent Metal 4.1 NAX Projections + Fused Gated Residual:**
   - `engram_norm_bf16`: `e_n = rms_norm(e_raw, norm_e, eps)` (`[M, 6144]`).
   - `engram_bf16_gemv` (`M <= 4`) / `engram_bf16_gemm_nax` (`M = 5..512`, zero-SMEM `64×64` NAX): computes `k = e_n @ W_key^T` and `v = e_n @ W_val^T` (`[M, 6656]`) concurrently inside the same Metal 4.1 encoder.
   - `engram_gate_add_prenorm_gsum`: computes `g = valid * max(sigmoid(dot(hn, kn)/sqrt(H) + bias) - tau, 0)`, updates `h += (alpha * gamma * g) * v`, and fuses Layer-1's `input_norm(h) -> (x_norm, x_gsum)` in one pass.
3. **DFlash-2 Tree Compatibility:** Accepts per-node parent indices during `M=16` Verify-16 tree passes so every speculative branch looks up the exact n-gram history along its ancestor path.
4. **Bit-Exact Off-Switch:** `--engram-alpha 0.0` bypasses residual injection with `0.000000` max logit diff vs stock (verified automatically by `mgx eval-engram`).

---

## 6. HTTP Server, Tool Calling & KV Prefix Cache (`crates/mgx-server`)

| Endpoint | Description |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible chat completions (streaming SSE + non-streaming, text + base64/data-URI images, native tool calling, `reasoning_content`) |
| `POST /v1/messages` | Anthropic Messages API (streaming SSE + non-streaming, text + images, thinking blocks, native `tool_use` / `tool_result`) |
| `GET /v1/models` | Advertises all loaded resident models (primary + `--extra-model` entries) with context window and per-model `vision`/`dflash2`/`engram` capabilities |
| `GET /props` | Server capabilities; returns `"role": "router"` when multiple resident models are loaded (enabling the WebUI model switcher dropdown) and per-model props via `/props?model=<id>` |
| `POST /models/load`, `GET /models/sse` | Router-mode WebUI lifecycle endpoints for instant multi-resident model switching |
| `GET /slots` | Active slot status, `active_model`, and `loaded_models` |
| `GET /health` | Readiness health check |
| `GET /` | Embedded llama.cpp WebUI (or custom `--webui-dir`) |

- **Runtime Orthogonal Control Vector Projection (`--cvec`, Metal):** [`crates/mgx-core/src/cvec.rs`](../crates/mgx-core/src/cvec.rs) loads `llama.cpp`-format GGUF control vectors (`direction.1..51`, unit-normalized F32, `1.35 MiB`), and `postnorm_res_prenorm_gsum` in `00_common.metal` fuses `h -= (scale * dot(h, v_l)) * v_l` directly between the post-FFN residual add and the next layer's `input_norm` (zero extra kernel launches, zero reads when `scale == 0.0`). In `mgx serve`, `--cvec` exposes a zero-RAM virtual alias (`<model-name>-Uncensored`) sharing the primary model slot with automatic KV reset on scale toggle.
- **Multi-Resident Model Routing (`--extra-model`):** Each resident model (`name=/path/to/model.mgx[,draft=...][,vision=inherit|none|/path.mgx][,ctx=N][,effort=low|medium|high][,engram=none|inherit]`) holds its own `MgxEngine`, tokenizer, `SuffixDrafterV5`, and KV prefix cache inside the serialized GPU worker thread. Requests route via the `model` field (exact → case-insensitive → basename after `/` → primary fallback) with **0 ms switching** and zero cross-model KV cache eviction.
- **Native `<atem:function_calls>` Tool Calling:** Supports parallel tool calls, schema-aware argument coercion, and globally unique call IDs with progressive lookup so the KV prefix cache stays 100% hot across multi-turn tool switches.
- **Automatic KV Prefix Reuse:** Tracks the longest matching prompt token prefix (including multimodal `0x8000_0000 | hash31` image tokens) and reuses existing KV state across turns.

---

## 7. Environment Variables

| Variable | Backend | Default | Description |
|---|---|---:|---|
| `CUDA_ARCHS` | CUDA build | `86` | Target SM architectures for `nvcc` (e.g. `86`, `89`, `120`) |
| `NVCC` | CUDA build | auto | Explicit path to `nvcc` binary |
| `MGX_PP2_PREFILL` | CUDA | `1` | Dual-resident PP=2 prefill (`0` disables mirroring and uses TP=2 prefill) |
| `MGX_PP2_MB` | CUDA | `128` | PP=2 prefill micro-batch size |
| `MGX_TP2_WC` | CUDA | `1` | Use Write-Combined pinned host memory for TP=2 exchange (`0` disables) |
| `MGX_TP2_Q4` | CUDA | `0` | Opt-in block-32 `Q4_0` TP=2 exchange (`1` or `2`; faster verify, lower spec acceptance) |
| `MGX_Q2_HEAD` | CUDA | `0` | Opt-in Basalt 2-bit Q2 `lm_head` proxy (`1` enables) |
| `MGX_PROFILE_DFLASH` | Metal | unset | Print per-kernel DFlash-2 GPU timings |
| `MGX_PROFILE_VISION` | Metal | unset | Print per-stage 50L ViT-G/14 GPU timings |
