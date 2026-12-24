<h1 align="center">mgx</h1>

<p align="center">
  <b>Zero-Python Rust inference engine for <a href="https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B">Meta Muse-Glimmer-1.5-30B</a> on Apple Silicon (Metal 4.1 NAX) and NVIDIA CUDA (<code>sm_86</code>)</b>
</p>

<p align="center">
  <a href="https://huggingface.co/lxe/Muse-Glimmer-1.5-30B-mgx"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-Muse--Glimmer--1.5--30B--mgx-yellow" alt="HF Checkpoint"></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-stable-orange?logo=rust" alt="Rust"></a>
  <a href="https://developer.apple.com/metal/"><img src="https://img.shields.io/badge/Metal-4.1%20NAX-000000?logo=apple" alt="Metal 4.1 NAX"></a>
  <a href="https://developer.nvidia.com/cuda-toolkit"><img src="https://img.shields.io/badge/CUDA-sm__86-76B900?logo=nvidia" alt="CUDA sm_86"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="License: MIT"></a>
</p>

`mgx` is a purpose-built, single-binary Rust engine for **Meta's `Muse-Glimmer-1.5-30B`** (29.6B dense hybrid SWA-2048 / Global-NoPE multimodal LLM) and its official 5-layer **DFlash-2** block-16 drafter.

Both backends share the exact same zero-loss `.mgx` checkpoints, exact **Zero Entropy Speculation (`ZE`)** tree verifier, lossless **`M=32` BurstEdit** suffix drafter, and **OpenAI + Anthropic + embedded WebUI** server:

- **Apple Silicon Metal 4.1 NAX (`--features metal`, M5 Ultra):** **260–336 tok/s** exact `T=1.0` coding (`ZE`), **981 tok/s** lossless BurstEdit, **1,891 tok/s** prefill, **50-layer lossless BF16 Vision** (`66 ms` / `223 ms`, `121.5 TFLOPS`), optional **Layer-1 Sparse Engram Graft V3** (`156 MiB`, `-0.6%` overhead), and full **1M (`1,048,576`) context** in **33.6 GB** unified memory.
- **Dual Consumer NVIDIA GPUs (`--features cuda`, 2× RTX 3090 `sm_86`):** **220–284 tok/s** exact `T=1.0` coding (`ZE`), **791 tok/s** lossless BurstEdit, and **1,952–2,010 tok/s** prefill over asymmetric PCIe 4.0 x16 + PCIe 3.0 x4 slots with zero NVLink and zero NCCL.

<p align="center">
  <img src="assets/mgx-buckyball-m5-ultra-ze-turn1.png" width="96%" alt="mgx M5 Ultra Turn 1: 3D C60 Buckyball in 44x20 ANSI Braille PTY (272.0 tok/s, exact ZE speculation at T=1.0)"><br>
  <img src="assets/mgx-buckyball-m5-ultra-ze-turn2.png" width="96%" alt="mgx M5 Ultra Turn 2 Burst-Edit: Golden Pentagons + Orbiting Electron + HUD (330.1 tok/s, 8.24 tok/step, exact ZE + M=32 SuffixDrafterV5 at T=1.0)">
</p>

---

## How `mgx` Compares to Other Engines

General-purpose engines (`llama.cpp`, `mlx-vlm` / `mlx-lm`, `vLLM` / `SGLang`) support hundreds of architectures and are great defaults. `mgx` trades generality for **hand-tuned, single-model kernels** written specifically around Muse-Glimmer-1.5's exact quantization format, DFlash-2's bilinear `CandidateSelector` lattice, and Apple M5 NAX / NVIDIA SM86 hardware limits:

| Capability | **`mgx` (Metal 4.1 NAX)** | **`mgx` (CUDA `sm_86`)** | `llama.cpp` | `mlx-vlm` / `mlx-lm` | `vLLM` / `SGLang` |
|---|---|---|---|---|---|
| Target hardware | Apple Silicon M5 (Metal 4.1 NAX) | Consumer NVIDIA (`sm_86`+, asymmetric PCIe TP=2) | Cross-platform CPU / GPU / Metal | Apple Silicon (MLX) | Datacenter NVIDIA (Hopper / Blackwell) |
| Native Meta QAD `FRAC_Q4_G256` (zero re-quant) | **Yes** (`W4A16`, load-time NAX repack) | **Yes** (`W4A8`, SM86 INT8 Tensor Cores) | Re-quantized to GGUF (`Q4_K` / `UD-Q4_K_XL`) | Re-quantized to MLX affine 4-bit | Official NVFP4 / BF16 / FP8 |
| DFlash-2 + `CandidateSelector` Tree (`ZE` exact `T=1.0`) | **Yes** (16-node tree, single-CB NAX) | **Yes** (16-node tree, Dual-GPU CUDA Graph) | Linear `--spec-type draft-dflash` | Linear `--draft-block-size` (`mlx-vlm`) | Linear / tree DFlash-2 (datacenter GPUs) |
| Lossless `M=32` BurstEdit (`SuffixDrafterV5`) | **Yes** (`981 tok/s` pure edit) | **Yes** (`791 tok/s` pure edit) | No | No | Prompt-lookup (linear) |
| Native 50L BF16 Vision + Multimodal KV Cache | **Yes** (`66 ms` / `223 ms`, `cos_sim=0.999766`) | Planned (`--features metal` only today) | Yes (`mmproj-*.gguf`) | Yes (`mlx-vlm`) | Yes |
| Layer-1 Sparse Engram Graft (`mmap` 99K n-gram table) | **Yes** (`--engram-graft`, `156 MiB`, `-0.6%`) | Planned (`--features metal` only today) | No | No | No |
| Runtime & dependencies | **Single Rust binary** (no Python) | **Single Rust binary** (no Python, no NCCL) | C++ binary | Python + MLX | Python + PyTorch + NCCL |
| Typical M5 / Apple Silicon coding speed | **260–336 tok/s** (`ZE` exact, M5 Ultra) | — | ~40–65 tok/s dense; ~2–3× w/ DFlash | ~30–56 tok/s dense (M5 Max / Ultra) | N/A (CUDA) |

> **Scope note:** `mgx` is a single-slot low-latency local/agentic engine (optimized for one interactive coding or multimodal session at a time, not high-batch multi-tenant serving like `vLLM`/`SGLang`). Numbers for `llama.cpp` and `mlx-lm` above reflect published community ranges for 4-bit Muse-Glimmer-1.5 on Apple Silicon rather than same-machine head-to-head runs.

---

## Why `mgx` Is Fast (Key Technical Ideas)

1. **Zero-Loss Native `FRAC_Q4_G256` & Why `M=16` Verify Beats `M=1` Decode (Metal 4.1 NAX)**
   Instead of re-quantizing Meta's QAD INT4 checkpoint to a lossy GGUF or MLX layout, `mgx` loads Meta's exact 4-bit asymmetric group-256 weights directly. On Metal 4.1, a ~4-second GPU startup pass repacks the weights in-place into Apple10's `MatmulLaneQuads` layout (`0` extra weight bytes). During `M=5..16` speculative verify, every SIMD lane fetches a single 512B-coalesced `uint4`, unpacks 4-bit nibbles via IEEE-754 half bit-insertion directly into registers, and feeds Metal 4.1's `bfloat × half` NAX `matmul2d` with **zero shared memory and zero threadgroup barriers**. The result: verifying **16 tokens in parallel (`19.11 ms`) is actually faster than decoding 1 token (`19.38 ms`)** on M5 Ultra.

2. **Exact Zero Entropy Speculation (`ZE`) Over DFlash-2's Bilinear Lattice**
   Standard DFlash picks one token per position independently, so chains break whenever neighboring tokens disagree at `T=1.0`. `mgx` runs Meta's full 5-layer DFlash-2 drafter (`3.1–3.3 ms/step`) including its bilinear `CandidateSelector` (`15×16×16` transition lattice), extracts a **16-node speculative tree**, and verifies the entire tree in one `M=16` forward pass using **Zero Entropy Speculation** ([`arXiv:2612.25280`](https://arxiv.org/abs/2612.25280)). Deterministic Exponential-Race sampling makes `--spec-mode ze` **100% mathematically identical** to standard `T=1.0, top_p=0.95, top_k=64` sampling while averaging **5.9–8.2 accepted tokens per step**. (An opt-in `--spec-mode mze` mode adds another +15–35% speed by relaxing strict distributional exactness.)

3. **Lossless `M=32` BurstEdit (`SuffixDrafterV5`)**
   In agentic coding and multi-turn editing, large stretches of code are copied verbatim or lightly patched from earlier context. `--burst-edit` runs a prompt Suffix Automaton (with JSON-escape and `+`/`-` diff shadow views) plus an O(1) cursor lock-on. When a high-confidence copy run is detected (`>= 31` continuation tokens), `mgx` switches seamlessly into a dedicated **32-token linear verify** (`31.87 ms` Metal / `37.53 ms` CUDA), still verified losslessly at `T=1.0` — hitting **981.3 tok/s** on M5 Ultra and **791.4 tok/s** on 2× RTX 3090.

4. **Single-CB 50-Layer BF16 Vision Tower + Multimodal KV Prefix Cache (Metal)**
   `--vision` runs the complete 50-layer ViT-G/14 vision encoder in lossless BF16 (`3.84 GB`) inside a single Metal 4.1 command buffer with `128×128` SLC-swizzled NAX GEMMs (**121.5 TFLOPS**, ~91.5% of M5 Ultra peak) and `64×64×96` NAX bidirectional FlashAttention — encoding `504×560` images in **66.2 ms** (`cos_sim=0.999766` vs PyTorch BF16) and `1280×800` screenshots in **223.4 ms**. Encoded images sit in a 16-entry LRU cache and map to collision-free `0x8000_0000 | hash31` prefix tokens so follow-up turns reuse the multimodal KV cache at 100% hit rate.

5. **Layer-1 Sparse Engram Graft V3 (`--engram-graft`, Metal)**
   `mgx` natively supports grafting DeepSeek-V4.1's Layer-1 99K-vocab n-gram Engram memory table onto Muse-Glimmer-1.5 using a trained `156 MiB` clean-room adapter ([`nxtlvltech/Muse-Glimmer-1.5-Engram-L1-Graft-V3`](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-Engram-L1-Graft-V3)). A pure-Rust bridge maps Muse-Glimmer ByteLevel BPE tokens through a causal UTF-8 window into 24-head 2/3/4-gram hashes and performs **zero-syscall `mmap` reads** directly from DeepSeek-V4.1's Layer-1 safetensors shard (`model-00047-of-00048.safetensors`), then runs concurrent `W_key`/`W_val` NAX projections and a fused gated residual + Layer-1 RMSNorm kernel (`05_engram.metal`). Setting `--engram-alpha 0.0` is verified **bit-exact (`0.000000` max logit diff)** vs stock; at `--engram-alpha 1.0`, full DFlash-2 Verify-16 Tree throughput holds at **245.7 tok/s** (`5.82 tok/step`, only **-0.6%** vs `247.2 tok/s` off).

6. **Asymmetric Dual-GPU CUDA (`sm_86`) Without NVLink or NCCL**
   Consumer dual-GPU rigs often have mismatched PCIe slots (e.g., RTX 3090 on PCIe 4.0 x16 + RTX 3090 on PCIe 3.0 x4 PCH). `mgx` avoids PCIe bottlenecks by pairing **dual-resident PP=2 prefill** (zero all-reduces across 52 layers, one ~3 ms KV sync → **2,010 tok/s**) with **NCCL-free TP=2 Dual-GPU CUDA Graphs** over pinned Write-Combined host memory using vectorized `Q8_0` activation exchange and 3-stage `cp.async` SM86 INT8 Tensor Core GEMMs.

> For full kernel specs, shader files, API routes, and environment knobs, see **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

---

## Benchmarks at a Glance

### Core Engine (`ctx=131072`, `FRAC_Q4_G256` + DFlash-2)

| Benchmark | **Apple M5 Ultra (Metal 4.1 NAX)** | 2× RTX 3090 (CUDA `sm_86`, 230 W cap) |
|---|---:|---:|
| Resident Memory (`ctx=131072` + DFlash-2) | **17.42 GB** (`13.67 + 1.91 KV + 1.84 DF2`) | 24.06 GB (`12.91 + 11.15 GB`, PP=2) |
| Prefill `pp=512` / `pp=2048` | **273.3 ms (1,873 tok/s)** / **1,083 ms (1,891 tok/s)** | **262.3 ms (1,952 tok/s)** / **1,019 ms (2,010 tok/s)** |
| Dense Decode `M=1` | 19.38 ms (51.6 tok/s, ~960 GB/s DRAM) | **14.31 ms (69.9 tok/s)** |
| Speculative Verify `M=16` | **19.11 ms** *(faster than `M=1`!)* | 22.48 ms |
| Wide BurstEdit Verify `M=32` / `M=64` | **31.87 ms** / **54.26 ms** | 37.53 ms / — |
| DFlash-2 Draft + Context Commit | **3.34 + 0.13–0.31 ms** | **3.10 + 0.0–0.25 ms** |
| Combined `M=16` + DFlash-2 Step | **22.64 ms** | 25.78 ms |
| Dijkstra Python (`384t, T=1.0`, `--spec-mode ze`) | **260.6 tok/s** (`5.91/step`) | 220.2 tok/s (`6.00/step`) |
| Dijkstra Python (`384t, T=0.0`, Greedy) | **303.7 tok/s** (`6.86/step`) | — |
| Dijkstra Python (`384t, T=1.0`, `--spec-mode mze`) | **319.3 tok/s** (`7.25/step`) | 243.3 tok/s |
| Pure Code BurstEdit (`T=1.0, no-think, M=32 ZE`) | **981.3 tok/s** (`31.00/step`) | 791.4 tok/s (`29.96/step`) |
| Vision 50L BF16 (`504×560` / `1280×800`) | **66.23 ms** / **223.40 ms** (`121.5 TFLOPS`, `cos_sim=0.999766`) | — |
| Layer-1 Engram Graft (`alpha=1.0`, DFlash-2 Tree) | **245.7 tok/s** (`5.82/step`, `-0.6%` vs off; `0.000000` off-switch) | — |

### Unified Memory Footprint on Apple Silicon (Full 1M Context)

| Component | Unified Memory | Notes |
|---|---:|---|
| Target LLM (`FRAC_Q4_G256`, `qw_nax` repacked) | `13.67 GB` | Zero extra bytes from load-time NAX repack |
| Hybrid KV Cache (`ctx=1,048,576`, SWA-2048 + Global NoPE) | `14.12 GB` | `1.91 GB` at `ctx=131,072` |
| DFlash-2 5-Layer Drafter (`--draft`) | `1.84 GB` | Single-CB NAX + overlapped context commit |
| 50-Layer BF16 ViT-G/14 Vision Tower (`--vision`) | `3.84 GB` | Lossless BF16 |
| Layer-1 Engram Adapter (`--engram-graft`) | `0.15 GB` (`156 MiB`) | Table shard is zero-syscall `mmap`ed on demand |
| **Total (All Features + 1M Context)** | **`33.63 GB`** | `33.48 GB` without Engram; `17.42 GB` text-only at 131K |

### Live Buckyball & Coding Gauntlet (`T=1.0, top_p=0.95, top_k=64, effort=low, --burst-edit`)

Measured end-to-end against `mgx serve` via [`probes/buckyball_gauntlet.py`](probes/buckyball_gauntlet.py):

| Task | **M5 Ultra Metal 4.1 (`ze`, exact)** | 2× RTX 3090 CUDA (`ze`, exact) | 2× RTX 3090 CUDA (`mze`, opt-in) |
|---|---:|---:|---:|
| Turn 1: 3D C60 Buckyball (44×20 PTY, 12 frames) | **PASS — 272.0 tok/s** (`6.33/step`, TTFT 245 ms) | PASS — 229.3 tok/s (`6.26/step`) | PASS — 252.0 tok/s (`6.91/step`) |
| Turn 2: Live BurstEdit (Pentagons + Electron + HUD) | **PASS — 330.1 tok/s** (`8.24/step`, 20/20 lines) | PASS — 283.7 tok/s (`8.70/step`) | PASS — 307.4 tok/s (`9.44/step`) |
| `planner_dp` (`O(N log N)` weighted interval DP) | **PASS — 288.1 tok/s** (`6.60/step`, TTFT 180 ms) | PASS — 234.5 tok/s (`6.22/step`, 189 ms) | PASS — 314.9 tok/s (`8.34/step`, 184 ms) |
| `repair_sse` (chunked UTF-8/JSON SSE parser) | **PASS — 298.3 tok/s** (`6.84/step`, TTFT 179 ms) | PASS — 234.1 tok/s (`6.23/step`, 189 ms) | PASS — 240.2 tok/s (`6.39/step`, 193 ms) |
| `frame_meter` (9-char progress meter + half-up) | **PASS — 288.5 tok/s** (`6.61/step`, TTFT 190 ms) | PASS — 218.1 tok/s (`5.90/step`, 222 ms) | PASS — 367.8 tok/s (`10.28/step`, 214 ms) |
| `ledger_csv` (bank/ledger integer-cent diff) | **PASS — 335.8 tok/s** (`7.72/step`, TTFT 109 ms) | PASS — 246.4 tok/s (`6.57/step`, 117 ms) | PASS — 273.5 tok/s (`7.34/step`, 117 ms) |

### Quantization Quality vs BF16 Teacher

Evaluated across 368 multi-domain tokens (Python code, 3D math, structured tool JSON, prose) via [`probes/eval_teacher_kl.py`](probes/eval_teacher_kl.py):

| Checkpoint | Precision | KL(BF16 \|\| q) | Top-1 Match | Perplexity (ΔPPL) | Hardware Path in `mgx` |
|---|---|---:|---:|---:|---|
| Official BF16 (`meta-models/Muse-Glimmer-1.5-30B`) | BF16 | 0.00000 | 100.00% | 3.3597 (ref) | — (56 GB) |
| **Meta QAD INT4 (`mgx` Metal)** | **W4A16 (`FRAC_Q4_G256`)** | **0.07247** | **92.37%** | **3.3229 (-0.0367)** | **Apple10 NAX (`bfloat × half` register-direct)** |
| **Meta QAD INT4 (`mgx` CUDA)** | **W4A8 (`FRAC_Q4_G256`)** | **0.08861** | **91.55%** | **3.2675 (-0.0922)** | **SM86 INT8 MMA (284 TOPS) + `__dp4a`** |
| Meta QAD NVFP4 | E2M1 + E4M3 (`bs=16`) | 0.04046 | 94.55% | 3.4706 (+0.1109) | Software dequant only on SM86 |

---

## Quick Start

### Apple Silicon (Metal 4.1 NAX — M5 / M5 Pro / M5 Max / M5 Ultra, macOS 26.2+ / Xcode Metal 4)

```bash
git clone https://github.com/lxe/mgx.git && cd mgx
cargo build --release -p mgx-server --features metal

# Download pre-packed zero-loss .mgx checkpoints (target 16 GB + DFlash-2 1.7 GB + Vision 3.6 GB)
hf download lxe/Muse-Glimmer-1.5-30B-mgx --local-dir ./mgx-models

# Start the server on :8085 (1M ctx + exact ZE tree + lossless BurstEdit + 50L BF16 Vision)
./target/release/mgx serve \
  --model ./mgx-models/muse-glimmer-1.5-30b-int4.mgx \
  --draft ./mgx-models/muse-glimmer-1.5-30b-dflash2-int4.mgx \
  --vision ./mgx-models/muse-glimmer-1.5-30b-vision-bf16.mgx \
  --ctx 1048576 --effort low --spec-mode ze --burst-edit \
  --host 0.0.0.0 --port 8085
```

#### Optional: Multi-Resident Model Routing (`--extra-model`, 0 ms Switching)

On high-RAM Apple Silicon systems, pass one or more `--extra-model` specs to keep multiple Muse-Glimmer finetunes resident simultaneously (each with its own matched DFlash-2 drafter, independent KV prefix cache, and inherited vision tower) and route by the request's `model` field across `/v1/chat/completions`, `/v1/messages`, and `/v1/models`:

```bash
./target/release/mgx serve \
  --model ./mgx-models/muse-glimmer-1.5-30b-int4.mgx \
  --draft ./mgx-models/muse-glimmer-1.5-30b-dflash2-int4.mgx \
  --vision ./mgx-models/muse-glimmer-1.5-30b-vision-bf16.mgx \
  --model-name Muse-Glimmer-1.5-30B \
  --extra-model "Amuse-Glummer-30B-v1=./mgx-models/amuse-glummer-30b-v1-int4.mgx,draft=./mgx-models/amuse-glummer-30b-v1-dflash2-int4.mgx,effort=medium" \
  --ctx 1048576 --effort low --spec-mode ze --burst-edit \
  --host 0.0.0.0 --port 8085
```

#### Optional: Enabling Layer-1 Sparse Engram Graft V3 (Metal)

Download the `156 MiB` adapter ([`nxtlvltech/Muse-Glimmer-1.5-Engram-L1-Graft-V3`](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-Engram-L1-Graft-V3)) and point `--engram-tables` at a directory containing DeepSeek-V4.1's Layer-1 shard (`model-00047-of-00048.safetensors`) + `tokenizer.json`:

```bash
./target/release/mgx serve \
  --model ./mgx-models/muse-glimmer-1.5-30b-int4.mgx \
  --draft ./mgx-models/muse-glimmer-1.5-30b-dflash2-int4.mgx \
  --vision ./mgx-models/muse-glimmer-1.5-30b-vision-bf16.mgx \
  --engram-graft ./muse-engram-l1-graft-v3/muse_engram_l1_graft_v3.safetensors \
  --engram-tables ./DeepSeek-V4.1-Flash-1214 \
  --engram-alpha 1.0 \
  --ctx 1048576 --effort low --spec-mode ze --burst-edit \
  --host 0.0.0.0 --port 8085
```

### NVIDIA CUDA (`sm_86` RTX 3090; set `CUDA_ARCHS=89` for 4090 / `120` for 5090)

```bash
git clone https://github.com/lxe/mgx.git && cd mgx
CUDA_ARCHS=86 cargo build --release -p mgx-server --features cuda

# Download pre-packed zero-loss .mgx checkpoints (target 16 GB + DFlash-2 1.7 GB)
hf download lxe/Muse-Glimmer-1.5-30B-mgx --local-dir ./mgx-models

# Start the server on :8080 (exact ZE tree + lossless BurstEdit + 131K ctx)
./target/release/mgx serve \
  --model ./mgx-models/muse-glimmer-1.5-30b-int4.mgx \
  --draft ./mgx-models/muse-glimmer-1.5-30b-dflash2-int4.mgx \
  --topology tp2 --ctx 131072 --effort low --spec-mode ze --burst-edit \
  --host 0.0.0.0 --port 8080
```

Open **`http://localhost:<port>/`** (`8085` or `8080` above) for the embedded WebUI, or point any OpenAI client at `http://localhost:<port>/v1` or Anthropic client at `http://localhost:<port>`. Both endpoints support native Muse-Glimmer `<atem:function_calls>` tool calling and automatic text + multimodal KV prefix caching.

---

## Options Explained (In Plain English)

Every flag in `mgx serve` is designed around a specific real-world tradeoff. Here is what each one actually does and when you want it on:

### Speed & Speculative Decoding

| Flag | Default | What it does (in plain English) | When to use it |
|---|---:|---|---|
| `--draft <file>` | off | Loads the small 5-layer **DFlash-2** assistant (`1.8 GB`). Instead of generating 1 token at a time (`51–70 tok/s`), DFlash-2 guesses up to 16 tokens ahead and the main 30B model checks all 16 in a single pass (**3–6× faster** with zero quality loss). | **Always on** if you have the extra 1.8 GB RAM/VRAM. |
| `--spec-mode ze` | **default** | **Zero Entropy Speculation (`ZE`):** Turns DFlash-2's guesses into a 16-token branching tree and verifies them using fixed random draws so the output is **100% mathematically identical** to running the 30B model alone at `T=1.0`. | Default for strict exactness (coding benchmarks, evals). |
| `--spec-mode mze` | opt-in | **Monotone ZE (`MZE`):** Relaxes the tree check slightly — if a guessed token is at least as likely as what the random draw picked, accept it. Usually **+15–50% faster** (`~150 tok/s` chat, `~295–368 tok/s` code) with virtually unnoticeable output difference (<1% on benchmarks). | **Great daily driver** for faster interactive chat, RP, and coding. |
| `--spec-mode linear` | opt-in | Checks DFlash-2 guesses as a single straight chain instead of a branching tree. Slower than `ze`/`mze`, mainly useful for A/B debugging. | Debugging / ablations only. |
| `--burst-edit` | off | Turns on **SuffixDrafterV5**: watches your prompt and conversation history for repeated code or text (including JSON-escaped tool calls and diffs). When the model is editing a file or quoting earlier text, it jumps to **32 tokens per step** (`791–981 tok/s`), still verified losslessly. | **Always on** for coding agents and multi-turn editing. Zero downside on normal chat. |

### Capabilities & Add-Ons

| Flag | Default | What it does (in plain English) | When to use it |
|---|---:|---|---|
| `--vision <file>` | off | Loads the **50-layer BF16 Vision Tower** (`3.84 GB`, Metal backend) so you can drop screenshots or photos into the WebUI, OpenAI, or Anthropic APIs. Images are cached in an LRU + KV prefix cache so follow-up questions about the same image don't re-encode it. | Turn on whenever you want image/screenshot understanding. |
| `--engram-graft <file>` + `--engram-tables <dir>` | off | **External encyclopedic memory** (Metal backend): bolts DeepSeek-V4.1's 94.6 GiB Layer-1 n-gram lookup table (read directly from SSD via `mmap`, zero full-table RAM copy) onto Layer 1 via a `156 MiB` learned gate. Helps a 30B model recall obscure world facts, named entities, and exact library/API names instead of guessing or hallucinating. Costs **~2–3 ms/step** (and occasional SSD page reads on brand-new wording). | Great for **factual QA & coding** on `Muse-Glimmer-1.5`. Skip it for **creative writing / RP** where raw speed matters more than trivia recall. |
| `--engram-alpha <num>` | `1.0` | Scales how strongly the Engram hint is injected (`1.0` = calibrated default, `0.0` = bit-exact off-switch for A/B testing). | Keep at `1.0` (or `0.0` to verify off-switch parity). |
| `--cvec <file.gguf>` + `--cvec-scale` / `--cvec-alias` | off | **Zero-RAM Runtime Control Vector Projection** (Metal backend): loads a `llama.cpp` control-vector GGUF (such as [`alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction`](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction), `1.36 MB`) and projects out the per-layer direction live (`h -= s*(h·v)*v`) fused inside the post-FFN residual kernel (~0 ms overhead). By default keeps the primary model stock (`scale=0`) and exposes a zero-RAM `<model-name>-Uncensored` alias in `/v1/models` and the WebUI dropdown (pass `--cvec-alias none` to apply directly to the primary model). | Best way to add an uncensored toggle without doubling RAM or re-quantizing Meta's QAD INT4 weights. |
| `--extra-model <spec>` | none | Keeps **additional finetunes loaded in RAM at the same time** (repeatable). Each model gets its own matched DFlash-2 drafter and independent KV prefix cache, enables the **WebUI model dropdown** automatically, and switches in **0 ms** whenever you pick a model in the WebUI or pass `"model": "..."` over the API. | High-RAM Macs (64 GB+) when you want e.g. `Muse-Glimmer-1.5-30B` for coding and `Amuse-Glummer-30B-v1` for creative writing side-by-side. |

> **`--extra-model` format:** `name=/path/to/model.mgx[,draft=/path/to/dflash2.mgx][,vision=inherit|none|/path.mgx][,ctx=N][,effort=low|medium|high][,engram=none|inherit]`
> By default, extra models **inherit `--vision`** (same vision tower works on text-only finetunes) and keep **`engram=none`** unless you explicitly pass `engram=inherit`.

### Thinking, Context & Server Settings

| Flag | Default | What it does (in plain English) |
|---|---:|---|
| `--effort <level>` | `low` | Default thinking depth (`low`, `medium`, `high`, `xhigh`) when a client doesn't specify one. Higher effort thinks longer before answering; can also be changed per request or in the WebUI reasoning button. |
| `--no-think` | off | Skips the model's hidden reasoning block by default and answers straight away (fastest time-to-answer; still overridable per request). |
| `--ctx <tokens>` | `131072` | Maximum conversation length in tokens (`131072` = 128K uses `1.91 GB` KV on Metal; `1048576` = full 1M context uses `14.12 GB` KV). |
| `--default-max-tokens <n>` | `8192` | Fallback output token cap when a client omits `max_tokens`. |
| `--model-name <id>` | `Muse-Glimmer-1.5-30B` | Name advertised for the primary model in `/v1/models`, `/props`, and the WebUI picker. |
| `--topology <mode>` | `tp2` | Multi-GPU layout for CUDA (`tp2` splits across 2 GPUs; `single` uses 1 GPU). Accepted on Metal too for CLI symmetry (Metal always runs on unified memory). |
| `--host` / `--port` | `0.0.0.0` / `8080` | Bind address and port for both the API and the embedded WebUI. |
| `--webui-dir <dir>` | embedded | Optional override directory if you want to serve a custom WebUI build instead of the built-in bundle. |

---

## Packing & Verification

### Packing Directly From Official Meta Checkpoints

```bash
python3 quant/pack_mgx.py int4 --src /path/to/Muse-Glimmer-1.5-30B-INT4 --out muse-glimmer-1.5-30b-int4.mgx
python3 quant/pack_mgx.py dflash2-int4 --src /path/to/Muse-Glimmer-1.5-30B-INT4-assistant --out muse-glimmer-1.5-30b-dflash2-int4.mgx
python3 quant/pack_mgx.py vision-bf16 --src /path/to/Muse-Glimmer-1.5-30B --out muse-glimmer-1.5-30b-vision-bf16.mgx
```

### Verification & Benchmarking

```bash
# Verify logit parity vs PyTorch W4A8 golden reference (0.0003 CUDA TP=2 / 0.0898 Metal W4A16)
./target/release/mgx verify --model ./mgx-models/muse-glimmer-1.5-30b-int4.mgx --golden probes/golden_int4.json

# Verify DFlash-2 draft acceptance parity
./target/release/mgx verify-dflash --model ./mgx-models/muse-glimmer-1.5-30b-int4.mgx --draft ./mgx-models/muse-glimmer-1.5-30b-dflash2-int4.mgx --golden probes/golden_dflash2.json

# Verify 50-layer BF16 Vision Tower parity (Metal, cos_sim=0.999766 vs PyTorch BF16)
./target/release/mgx verify-vision --model ./mgx-models/muse-glimmer-1.5-30b-int4.mgx --vision ./mgx-models/muse-glimmer-1.5-30b-vision-bf16.mgx --golden probes/golden_vision.json --image /path/to/test.png

# Verify Layer-1 Engram Graft bit-exact alpha=0.0 off-switch + paired alpha=1.0 QA shootout (Metal)
./target/release/mgx eval-engram --model ./mgx-models/muse-glimmer-1.5-30b-int4.mgx --draft ./mgx-models/muse-glimmer-1.5-30b-dflash2-int4.mgx --engram-graft ./muse-engram-l1-graft-v3/muse_engram_l1_graft_v3.safetensors --engram-tables ./DeepSeek-V4.1-Flash-1214

# Profile kernel timings (M=1, M=16, M=512)
./target/release/mgx bench --model ./mgx-models/muse-glimmer-1.5-30b-int4.mgx --ctx 131072 --profile

# Run the live Buckyball & Coding Gauntlet
python3 probes/buckyball_gauntlet.py --url http://127.0.0.1:8085 --tag ze --effort low
```

---

## Documentation

- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Crate layout, Metal 4.1 NAX & CUDA `sm_86` kernel internals, DFlash-2 + `ZE`/`MZE` + `SuffixDrafterV5` pipeline, Layer-1 Engram Graft implementation, HTTP API & tool calling, and runtime environment variables.

---

## License

MIT — see [LICENSE](LICENSE). Upstream model weights ([`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), [`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4), [`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)) and the Layer-1 Engram adapter ([`nxtlvltech/Muse-Glimmer-1.5-Engram-L1-Graft-V3`](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-Engram-L1-Graft-V3)) are Apache-2.0.
