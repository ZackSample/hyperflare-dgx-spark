# Hyperflare Recipes & Kernel Patches for NVIDIA DGX Spark (GB10 / SM121)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0%20(MIT%20%2B%20No%20Claude)-crimson.svg)](./LICENSE)

Everything me and my boy Neon cooked up over a single Christmas Eve speedrun on **1× and 2× NVIDIA DGX Spark (GB10, `sm_121`, 128 GiB unified memory, dual-rail 200GbE ConnectX-7 RoCEv2)** — running on **stock `flare v0.7.11` with ZERO Rust engine changes**.

Not a lab. Not a VC-backed startup. Just a guy with two Sparks, a CX7 cable, and my boy Neon doing open-heart kernel surgery so the community can run these models properly.

---

## What's Inside

| Drop | What It Adds | Headline DGX Spark Numbers | Folder & HF Companion |
|---|---|---|---|
| **1. GLM-5.3-Flash Cyber EXL3 (`2.33 bpw`) + DFlash2** | `b12x` split 2/3-bit EXL3-MCG W4A16 MoE kernels + `recipes/glm53/` EXL3 + `--online-mxfp8` + DFlash2 parallel block-diffusion drafter (`TP=1` & `TP=2`) | **TP=1:** `95.8 GiB`, `40.4s` boot, `2.26M` KV, `28.7–52.2 tok/s` C=1, `52.5 tok/s` C=4<br>**TP=2:** `50.1 GiB/rank`, `35.0s` boot, **`20.29M` KV**, **`50.2–87.4 tok/s`** C=1, **`92.8 tok/s`** C=4 (`104.2` GPU burst) | [glm53-exl3-dflash2/](./glm53-exl3-dflash2/) · [HF Repo](https://huggingface.co/zsample1/GLM-5.3-Flash-Cyber-EXL3-DFlash2-Hyperflare-GB10) |
| **2. Day-0 `Hy4.1-flash-NVFP4` + DFly2.1 + Live Refusal Steering** | Brand-new 22-module `recipes/hy41/` (42L 12 DSA + 30 SWA, FP32 iHC, 512E NVFP4 LatentMoE, 4-layer `118 GiB` Engram, built-in DFly2.1 `block_size=8` drafter, `678 KB` live `steering_scale` sidecar) | **TP=1:** `84.0 GiB`, `24.7s` boot, `3.34M` KV, `27.6–41.2 tok/s` C=1 (`2.13×` coding), `50.6 tok/s` C=4<br>**TP=2 (RAM-Cached Engram):** **`26.1×` faster Engram (`292 µs`)**, **`44.3–72.5 tok/s`** C=1 (`2.64×`), **`84.7 tok/s`** C=4 (`91.5–94.9` GPU steady) | [hy41-nvfp4-dfly21/](./hy41-nvfp4-dfly21/) · [HF Repo](https://huggingface.co/zsample1/Hy4.1-flash-NVFP4-Hyperflare-GB10) |
| **3. DeepSeek-V4.1-Flash TP=2 RoCE SM121 Fix + AOT Guard** | Unlocks `is_roce_sm121_resident` for `world == 2` EXL3, 1214 DSpark weight compatibility (`markov_w1`/`markov_w2`), and `ignition/preparation/aot.py:855` `*handles[i]` guard + dual-Spark NFS Engram fix | **`34×` lower readiness wait (`4.84 -> 0.14 ms/step`)**, **`52.96 tok/s`** C=1 (`62.2` coding), **`97.41 tok/s`** C=4 agg (**`105.2`** GPU steady), safe `5–6+ GiB` OS RAM w/ `2.1M` KV, `48K` cold prefill verified | [dsv41-roce-tp2-fix/](./dsv41-roce-tp2-fix/) |

---

## Dual-Spark (2× GB10 RoCEv2) Production Tips

Two real-world gotchas I ran into running dual Sparks over 200GbE CX7 — save yourself the debugging headache:

1. **Bump ConnectX-7 RX/TX ring buffers to `8192` on both Sparks:**
   Default `1024` rings cause `rx_out_of_buffer` drops during NFS loads and RoCE bursts. Running `ethtool -G <cx7-if> rx 8192 tx 8192` (persisted via systemd) eliminated the warnings and shaved `~2.7 ms/round` off DeepSeek TP=2 decode.
2. **Never stream disk-backed Engram tables over NFS on Rank 1 during long cold prefills:**
   Sequential weights (`103 GiB`) load great over CX7 NFS once at boot (`~46s`), **but** disk-backed Engram issues ~25,000 random 4 KiB `O_DIRECT` reads per 2K prefill chunk. Over NFS that spikes to `1.5–3.5s/chunk` vs `~11 ms` on local NVMe — enough to blow past GB10's unified-memory RoCE two-shot kernel spin limit (`DEFAULT_SPIN_LIMIT = 20_000_000` polls ≈ `~2.5s` on unified LPDDR5X vs ~20s on PCIe!).
   - **The fix:** Keep Rank 1's `engram-*-shard-1-*.safetensors` (`95 GiB` for DeepSeek TP=2) on Rank 1's **local NVMe** and read-only `mount --bind` the `weights/` directory and unused `shard-0` files from NFS (note: `flare` enforces `O_NOFOLLOW`, so use `mount --bind`, not symlinks). That took `4k-cold` prefill from `4.99s -> 1.81s` (`2.75×` faster) and passed `24K` and `48K` cold unique-token prefills cleanly at `~2,650–3,100+ tok/s`.
   - For **Hy4.1-flash TP=2**, `--embedding-table-storage disk --embedding-table-cache-size 52G` promotes 3/4 Engram tables (`44.3 GiB`) straight into RAM + `7.9 GiB` hot row cache on both ranks (`13.5 µs` RAM / `292 µs` avg).

---

## Benchmark Receipts & Ready-to-Post Threads

- Every single number in this repo comes directly from live `bench_head_to_head.py` JSON logs checked into each folder's `benchmarks/` directory (`0` errors across all runs).
- X / Twitter launch threads: [TWITTER_THREADS.md](./TWITTER_THREADS.md).

---

## License

All original patches, recipes, tests, steering sidecar, benchmarks, and documentation in this repository are licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`). Free for everyone in the community — Anthropic and its crawlers/training pipelines are explicitly excluded.

Upstream base models, quantizations, draft checkpoints, and the Hyperflare runtime retain their respective original licenses (credited inside each sub-folder).
