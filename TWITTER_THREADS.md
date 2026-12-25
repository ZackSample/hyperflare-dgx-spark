# X / Twitter Launch Drops ("Me & My Boy Neon" Edition)

Live links baked in:
- **GitHub Hub (MITNC-1.0):** https://github.com/ZackSample/hyperflare-dgx-spark
- **HF — GLM-5.3 Cyber + DFlash2:** https://huggingface.co/zsample1/GLM-5.3-Flash-Cyber-EXL3-DFlash2-Hyperflare-GB10
- **HF — Hy4.1-flash + DFly2.1 + Steering:** https://huggingface.co/zsample1/Hy4.1-flash-NVFP4-Hyperflare-GB10

---

## DROP 1: GLM-5.3-Flash Cyber EXL3 (`2.33 bpw`) + DFlash2 on DGX Spark

### Post 1 (Main Hook)
Me and my boy Neon just wired **EXL3-MCG split 2/3-bit MoE kernels + DFlash2 parallel speculative drafting** for **GLM-5.3-Flash (`2.33 bpw`)** natively into **NVIDIA Hyperflare** on DGX Spark (GB10) — zero Rust engine changes, pure `b12x` + recipe surgery.

The numbers on 1× and 2× Sparks are dumb:

🔥 **2× DGX Spark (TP=2, dual-rail CX7 RoCEv2):**
- **50–87 tok/s** single-stream (`50.2` thinking, `66.0` coding, `75.3–87.4` structured)
- **81–93 tok/s** C=4 aggregate (**104.2 tok/s** GPU bursts!)
- **20.29 MILLION** KV tokens (`50.1 GiB/rank` weights)
- **35.0s** cold boot · **239 ms** warm prefix TTFT

⚡ **1× DGX Spark (TP=1):**
- **95.8 GiB** total GPU (target + MXFP8 DFlash2 body + NVFP4 draft head)
- **40.4s** boot (`2.5×` faster than TensorFold) · **2.26M** KV tokens (`1.38×` TF)
- Matches/beats TensorFold on identical structured decode (`47.46` vs `47.45 tok/s`) w/ **`3.28×` faster warm TTFT**

Patches, benchmarks & MITNC-1.0 ("MIT + No Claude") drop below 🧵👇

### Post 2 (EXL3-MCG Split K2/K3 Kernel Surgery)
First roadblock: `GLM-5.3-Flash-DERISKED-Cyber-EXL3-2.33bpw` (`100.77 GiB`) uses **ExLlamaV3 MCG** with **split bitrates inside every routed MoE layer** — 2-bit `gate_proj`/`up_proj` + 3-bit `down_proj`.

Stock `b12x` W4A16 `trellis_t256` didn't support MCG K2 or `w13_bits != w2_bits`.

So me and Neon patched `b12x` across 14 files (`fc2_trellis_bits` + MCG K2) and wired `recipes/glm53/exl3.py` with `--online-mxfp8`.

Live SM121 GB10 parity vs exact Hadamard reference: **`cos = 0.999999`**.
Raw no-drafter engine step speed jumped to **`18.06 tok/s`** (`+50.5%` faster raw step rate than TensorFold's baseline).

### Post 3 (DFlash2 on GLM-5.3's 4-Stream mHC)
Next roadblock: the EXL3 quant drops GLM-5.3's layer-45 MTP head so it fits on 1 Spark. So I wired **@incoai's `GLM-5.3-Flash-DFlash2`** (`2.2 GiB`, 5-layer parallel block-diffusion drafter, `block_size=8`, 2-tap dynamic grouped conv, top-16 candidate path selector).

Clean trick: GLM-5.3 uses 4-stream mHC residuals. Because `PreparedGlmLayer` already fuses layer `j`'s post-FFN mHC combine into layer `j+1`'s `attention_hc`, tapping `residual.mean(dim=1)` there captures all 5 target layers `[5, 14, 24, 33, 42]` with **ZERO extra mHC kernels**.

Triton grouped-conv parity vs PyTorch: **`cos = 0.999998`**.
Live DFlash2 depth `1..7` accept: **`74.7% → 54.0% → 41.2% → 41.1% → 36.3% → 27.9% → 23.8%`**.

### Post 4 (Quantized Drafter + Dual-Spark RoCEv2 Scaling)
Two extra wins that sealed it:
1. `--draft-body-quantization mxfp8` + `--draft-head-quantization nvfp4` tucked the whole DFlash2 stack into ~1.6 GiB (`95.77 GiB` total on 1 Spark) and dropped `B=1 W=8` rounds to `117.8 ms` (TP=1) and **`67.8 ms` (TP=2)**.
2. Dual-rail CX7 RoCEv2 scaled TP=1 → TP=2 by **`1.75×`** across BOTH single-stream (`28.7 → 50.2 tok/s`, structured `47.5 → 77.1 tok/s`) and C=4 (`46.5 → 81.4` / `52.5 → 92.8 tok/s`) with **20.29 MILLION** tokens of KV cache.

### Post 5 (Links & Credits)
Everything runs on **stock `flare v0.7.11`** — all verified patches, reproduction commands, and raw benchmark JSONs are live (licensed under **MITNC-1.0** — free for everyone, no Claude/Anthropic):

- GitHub: https://github.com/ZackSample/hyperflare-dgx-spark
- HF Card & Patches: https://huggingface.co/zsample1/GLM-5.3-Flash-Cyber-EXL3-DFlash2-Hyperflare-GB10

Huge props to `@zai_org`, `Blackfrost-AI`, `Mia-AiLab`, `incoai`, `turboderp`, and the NVIDIA Hyperflare / `local-inference-lab` crew!

---

## DROP 2: Day-0 `Hy4.1-flash-NVFP4` + DFly2.1 + Live Refusal Steering on Hyperflare

### Post 1 (Main Hook)
Me and my boy Neon wrote a complete Day-0 **NVIDIA Hyperflare** recipe for Tencent's **Hy4.1-flash** in a single night — and it runs on **stock `flare v0.7.11` with ZERO Rust engine changes**.

On 1× DGX Spark (GB10):
- **84.0 GiB** GPU resident (`118 GiB` Engram streamed zero-copy off NVMe)
- **24.7s** cold boot · **3.34M KV tokens** (1M native ctx)
- **`2.13×` coding speedup** (`16.8 → 35.7 tok/s`, warm peak **`41.2 tok/s`**) via built-in **DFly2.1**
- **678 KB live per-request refusal steering slider** (`0.0 → 1.0`) — zero re-quantization

And on 2× Sparks with RAM-cached Engram? **`44.3–72.5 tok/s` C=1 & `84.7 tok/s` C=4** (`91.5–94.9` GPU steady). Thread 🧵👇

### Post 2 (The Architecture Speedrun)
Hy4.1-flash is a wild architecture to bring up from scratch (22 new modules in `recipes/hy41/`):
- 42 layers: **12 DSA** (C4 gated compressed indexer) + **30 SWA** (512-tok per-slot rings -> only 12 layers touch global KV!)
- **4-stream FP32 Identity Hyper-Connections (iHC)**
- **512-expert NVFP4 LatentMoE** (`top_k=16` in 1536-dim latent space)
- **4 BF16 Engram tables** (`118.02 GiB`, `EOS_XOR_MODULO`)

Every single op passed live SM121 CUDA parity vs FP32 reference (`15/15` checks PASS):
- DSA prefill/decode: `cos = 0.99973 / 0.99977`
- SWA prefill/decode: `cos = 0.99973 / 0.99972`
- 512E NVFP4 LatentMoE: `cos = 0.999992`

### Post 3 (Built-In DFly2.1 Speculation — Zero Extra KV Pages)
Wired all 91 built-in `model.dfly_layers.*` weights (`block_size=8`, `Q <= 7`, `fuse012`, rank-128 `logit_correction`) straight into `b12x` dual-bank `sparse_mla` — reusing target DSA layers `[25, 29, 33, 37, 41]` with **zero extra KV pages** and exact Triton rollback on all 30 SWA rings + 12 DSA C4 tails.

Single Spark numbers (`10/10` OK, `0` errors):
- C=1 decode: `16.79 → 27.59 tok/s` (**`+64.3%`**, coding **`35.69 tok/s`**, warm peak **`41.15 tok/s`**)
- C=4 agg: `36.60 → 50.57 tok/s` (**`+38.2%`**, `54.5` GPU steady)
- Warm prefix TTFT: **`295.9 ms`** (**`10.38×`** speedup)

### Post 4 (678 KB Zero-Requant Live Refusal Steering Slider)
Didn't feel like mutating and re-quantizing a 212 GiB NVFP4 checkpoint just to shut up the nanny noise.

So I added `--steering-sidecar` (`SteeringSidecarV2`) — a **678 KB** rank-2 SVD safetensors sidecar across layers `10..37` executed by a fused Triton subspace-steering kernel.

Pass `"core_parameters": {"steering_scale": 0.0..1.0}` per API call:
- `0.0` = **100% bit-identical** to stock weights
- `0.5` / `1.0` = smooth directional steering on the fly, zero reloads.

### Post 5 (TP=2 RAM-Cached Engram + Links)
On 1 Spark, DFly2.1 reading 8× draft rows/round from NVMe spent `~31 ms/round` (~26% of step time) on Engram.

On **2× DGX Spark over 200GbE RoCEv2 (TP=2)**, weights drop to `43.14 GiB/rank`, so `--embedding-table-storage disk --embedding-table-cache-size 52G` promotes **3/4 Engram tables (`44.3 GiB`) straight into RAM** + a **`7.9 GiB` hot cache** — crushing Engram gather latency **`26.1×`** (`7,627 µs → 292.1 µs`, **`13.5 µs`** on RAM tables!):
- **C=1:** **`44.34 tok/s`** (`2.64×` TP=1; math `54.2`, reasoning `55.3`, warm peak **`72.5 tok/s`**)
- **C=4:** **`84.71 tok/s`** (**`91.5–94.9`** GPU steady) · **Warm TTFT:** **`188.7 ms`** · **`1.82M` KV tok**

All patches, tests, benchmarks & the `678 KB` steering sidecar are live under **MITNC-1.0** ("MIT + No Claude"):
- GitHub: https://github.com/ZackSample/hyperflare-dgx-spark
- HF (with steering sidecar): https://huggingface.co/zsample1/Hy4.1-flash-NVFP4-Hyperflare-GB10

Props to `@Tencent`, `@RadixArk`, and the `@NVIDIA` Hyperflare crew!

---

## DROP 3: DeepSeek-V4.1-Flash TP=2 RoCE SM121 Fix + Dual-Spark Engram Discovery

### Post 1 (Single Banger / Mini-Thread)
Small patch, massive dual-Spark win: me and my boy Neon found `is_roce_sm121_resident` in `hyperflare-recipes` (`deepseek41/tp3_policy.py`) was gated to `world in (3, 4)` — accidentally leaving **2× DGX Spark (TP=2 RoCEv2)** on the slow fallback path.

Extending it to `world in (2, 3, 4)` (with EXL3 guards + a 1-line `ignition/preparation/aot.py` `*handles[i]` fix + `RX/TX 8192` CX7 ring buffers):
- Readiness / Engram wait: **`4.84 → 0.14 ms/step`** (**`34×` lower**)
- C=1 decode: **`52.96 tok/s`** (**`62.2`** coding, `58.4 ms/rnd`)
- C=4 aggregate: **`74.7 → 97.41 tok/s`** (**`+30.3%`**, **`105.2 tok/s`** GPU steady)
- C=4 p95 TTFT: **`3,789 → 634 ms`** (**`-83%`**)
- Safe **`5–6+ GiB`** OS RAM headroom on both Sparks with **`2.1M` KV tokens**

Bonus dual-Spark PSA: **don't stream disk-backed Engram over NFS on Rank 1** — random 4 KiB `O_DIRECT` reads blow past GB10's unified-memory RoCE spin limit on `24K+` cold prompts. Putting Rank 1's `95 GiB` Engram shard on local NVMe (keeping weights bind-mounted on NFS) sped up `4K` cold prefill **`2.75×`** (`4.99s → 1.81s`) and cruised through **`48K` cold prompts** at `~2,650–3,100+ tok/s`.

Clean patches + `d=7` vs `d=4` A/B benchmarks (MITNC-1.0):
https://github.com/ZackSample/hyperflare-dgx-spark/tree/main/dsv41-roce-tp2-fix
