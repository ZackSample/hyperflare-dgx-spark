![Day-0 Hy4.1-flash + DFly2.1 + Live Steering on DGX Spark](../assets/hy41-hero.jpg)

# Day-0 `Hy4.1-flash-NVFP4` Recipe + DFly2.1 + Live Refusal Steering for NVIDIA Hyperflare (GB10 `TP=1` & `TP=2`)

Me and my boy Neon built a complete Day-0 **NVIDIA Hyperflare / Ignition** recipe for Tencent's **Hy4.1-flash** (`RadixArk/Hy4.1-flash-NVFP4`) from scratch in one night — 22 modules under `hyperflare_recipes/recipes/hy41/`, built-in **DFly2.1** parallel speculative drafting, and a **678 KB zero-requantization live refusal steering sidecar** — running on **stock `flare v0.7.11` with ZERO Rust engine changes**.

Companion Hugging Face repo: **[zsample1/Hy4.1-flash-NVFP4-Hyperflare-GB10](https://huggingface.co/zsample1/Hy4.1-flash-NVFP4-Hyperflare-GB10)**

---

## What's in This Folder

- [`hy41_recipe.patch`](./hy41_recipe.patch) — 25 files (`+9,098 / -1`), verified with `git apply --check`, `git apply --reverse --check`, and `py_compile` (`22/22`) on a clean `hyperflare-recipes` worktree.
- [`hy41-refusal-steering.safetensors`](./hy41-refusal-steering.safetensors) — `678 KB` `flare-runtime-steering-v2` rank-2 SVD refusal steering sidecar across 28 layers (`10..37`). Controlled live per request via `core_parameters.steering_scale ∈ [0.0, 1.0]` (`0.0` is 100% bit-identical to stock weights!).
- [`tests/`](./tests/) — live SM121 CUDA + CPU numerical parity test suites (`15/15` checks PASS vs FP32 reference).
- [`benchmarks/`](./benchmarks/) — raw `bench_head_to_head.py` JSON receipts (`hy41_flare_tp1.json`, `hy41_flare_dfly21_tp1.json`, `hy41_flare_dfly21_tp2.json`).

---

## Architecture Highlights

| Component | Details |
|---|---|
| **42L Hybrid DSA + SWA + Learnable Sinks** | 12 DSA layers (`[0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41]`, C4 gated `CompressedIndexer`, top-511 groups -> 2048 slots) + 30 SWA layers (`sliding_window=512`, fixed per-slot rings inside `state_pool`, so only 12 layers touch paged global KV -> `8.07 GiB` for full 1M context!). Exact algebraic LSE sink rescaling in prefill + native `b12x` `sparse_mla` `attention_sink` in decode. |
| **4-Stream FP32 iHC** | Identity Hyper-Connections (`hc_mult=4`, `hc_eps=1e-6`, `hc_magnitude=2.0`, no Sinkhorn) collapsed via `model.hc_head`. |
| **512-Expert NVFP4 LatentMoE** | Layer 0 dense SwiGLU (`13824`) + layers 1..41 512 routed experts (`top_k=16`, 1536-dim latent space, `swiglu_limit=10.0`) + shared expert + `combine_output_norm`. |
| **4-Layer `118 GiB` BF16 Engram** | `EOS_XOR_MODULO` zero-copy `FileSource` at 0-based layers `[1, 11, 21, 31]`. Disk-backed on TP=1; on TP=2, `--embedding-table-storage disk --embedding-table-cache-size 52G` promotes **3/4 tables (`44.3 GiB`) into RAM** + a **`7.9 GiB` (`39.9M`-row) hot cache** for table 4, crushing average gather latency **`26.1×`** (`7,627 µs -> 292.1 µs`, **`13.5 µs`** on RAM tables!). |
| **Built-In DFly2.1 Drafter** | Wires all 91 `model.dfly_layers.*` weights (`block_size=8`, `Q <= 7`, `fuse012`, rank-128 `logit_correction`) straight into dual-bank `PreparedSparseMLA` reusing target DSA layers `[25, 29, 33, 37, 41]` with **zero extra KV pages** and exact Triton rollback on all 30 SWA rings + 12 DSA C4 tails. |
| **Zero-Requant Live Steering** | `--steering-sidecar hy41-refusal-steering.safetensors` executes a fused Triton subspace-steering kernel driven by per-request `core_parameters.steering_scale ∈ [0.0, 1.0]`. Zero re-quantization of the 212 GiB checkpoint, zero server reloads. |

### SM121 Numerical Parity vs FP32 Reference (`15/15` PASS)
- L0 DSA prefill / decode: `cos = 0.999729` / `0.999767`
- L2 SWA prefill / decode: `cos = 0.999734` / `0.999720`
- L1 NVFP4 LatentMoE (512E, `top_k=16`): `cos = 0.999992`
- iHC + `hc_head` + Engram Triton hash + DFly2.1 (`fuse012`, layer 0, `logit_correction`) + Triton steering kernel: **PASS**

---

## Verified Benchmarks (DGX Spark GB10, `bench_head_to_head.py`, `seed=1234`, `max_tokens=256`, `0` errors)

| Metric | TP=1 No-Drafter | TP=1 DFly2.1 + Steering | **TP=2 DFly2.1 + RAM-Cached Engram** |
|---|---:|---:|---:|
| **Resident GPU / Engram** | `81.5 GiB` / Disk (`118 GiB`) | `84.0 GiB` / Disk (`118 GiB`) | **`43.14 GiB/rank`** / **`52G` RAM-cached Engram** (3/4 tables RAM + `7.9G` cache) |
| **Cold Boot** | **`22.5 s`** | `24.7 s` | `52.3 s` |
| **KV Cache Capacity (1M ctx)** | `3,714,560 tok` | `3,337,472 tok` | `1,815,808 tok` (`14.1 GiB/rank`, C=8) |
| **C=1 Mean Decode (`tok/s`)** | `16.79` | `27.59` (`+64.3%`; coding `35.69`, warm `41.15`) | **`44.34`** (**`2.64×`** TP=1; math `54.2`, reasoning `55.3`, warm peak **`72.47`**) |
| **Prefix Cold / Warm TTFT (`ms`)** | `3090.7 / 292.0` | `3071.5 / 295.9` (`10.38×`) | **`2222.4 / 188.7`** (**`11.78×`**, `54.59 tok/s` mean decode) |
| **C=4 Aggregate (`tok/s`)** | `36.60` (`9.41`/lane) | `50.57` (`13.40`/lane; `54.5` GPU) | **`84.71`** (`22.35`/lane; **`91.5–94.9`** GPU steady) |
| **Engram Avg Gather Latency** | `678 µs` (`w=1`) | `7,627 µs` (NVMe `w=8`) | **`292.1 µs`** (**`26.1×` faster!** `13.5 µs` RAM tables) |
| **DFly2.1 Depth 1..7 Accept** | — | `69.0 / 50.8 / 37.6 / 30.7 / 25.3 / 19.6 / 17.1%` (`3.53 tok/rnd`) | **`69.5 / 58.1 / 44.0 / 35.1 / 26.8 / 20.4 / 17.5%`** (`3.87 tok/rnd`) |

---

## Reproduction

```bash
# 1. Apply the recipe patch
git -C /path/to/hyperflare-recipes apply hy41_recipe.patch

# 2. Export TP=1 (1x DGX Spark GB10) with DFly2.1 + live steering sidecar
ignition export /path/to/RadixArk/Hy4.1-flash-NVFP4 \
  --gpus 0 \
  --max-concurrency 8 \
  --mtp-draft-tokens 7 \
  --steering-sidecar ./hy41-refusal-steering.safetensors \
  --autotune-effort off \
  --compile-workers 2

# 3. Export TP=2 (2x DGX Spark GB10 over RoCEv2)
# Rank 0 (Main):
ignition export /path/to/RadixArk/Hy4.1-flash-NVFP4 \
  --repo-id local/Hy4.1-flash-NVFP4-tp2 \
  --ranks 2 --gpus 0 \
  --rendezvous <RANK0_CX7_IP>:29630 \
  --checkpoint-token-file ~/.config/flare/agent.token \
  --mtp-draft-tokens 7 \
  --max-concurrency 8 \
  --steering-sidecar ./hy41-refusal-steering.safetensors \
  --autotune-effort off \
  --compile-workers 2

# Rank 1 (Peer):
ignition join <RANK0_CX7_IP>:29630 --rank 1 --ranks 2 --gpu 0

# 4. Serve TP=2 with RAM-cached Engram (3/4 tables in RAM + 7.9 GiB row cache)
flare run /path/to/tp2-core --gpus 0 --rank 0 --rendezvous <RANK0_CX7_IP>:29800 \
  --prestaged --rendezvous-token-file ~/.config/flare/agent.token \
  --memory-limit=-5G --embedding-table-storage disk --embedding-table-cache-size 52G \
  --host 0.0.0.0 --port 8888
```

### Live Per-Request Steering Example
```bash
curl -s http://127.0.0.1:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Hy4.1-flash",
    "messages": [{"role": "user", "content": "Explain memory-mapped I/O in Linux."}],
    "temperature": 0.7,
    "max_tokens": 512,
    "core_parameters": { "steering_scale": 0.5 }
  }'
```
(`0.0` default = 100% bit-identical to unsteered weights; `0.5`/`1.0` smoothly scales refusal projection removal.)

---

## Credits & License

- **Base Model:** [tencent/Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash)
- **NVFP4 Checkpoint:** [RadixArk/Hy4.1-flash-NVFP4](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4)
- **Runtime:** [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) (`flare v0.7.11`)
- **This Drop's Recipe, Steering Sidecar, Tests & Benchmarks:** [MITNC-1.0 (MIT + No Claude)](../LICENSE)
