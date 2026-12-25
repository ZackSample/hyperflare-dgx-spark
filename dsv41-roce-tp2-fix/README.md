![DeepSeek-V4.1 TP=2 RoCE SM121 Fix on 2x DGX Spark](../assets/dsv41-hero.jpg)

# DeepSeek-V4.1-Flash TP=2 RoCE SM121 Fix + Ignition AOT Guard + Dual-Spark Local Engram Tuning

Me and my boy Neon tracked down why **DeepSeek-V4.1-Flash EXL3 (1214 DERISKED)** on **2× NVIDIA DGX Spark (GB10, `sm_121`) over dual-rail 200GbE RoCEv2** was leaving serious performance on the table — and caught a nasty real-world long-context RoCE timeout when streaming Engram over NFS.

---

## What's in This Folder

- [`dsv41_roce_tp2.patch`](./dsv41_roce_tp2.patch) — applies cleanly to `hyperflare-recipes`:
  1. Extends `is_roce_sm121_resident` in `deepseek41/tp3_policy.py` from `world in (3, 4)` -> `world in (2, 3, 4)` with an `exl3: bool = False` guard (disabling FP8-only `prefill_strided_ffn_a` & `async_csf_decode` on EXL3 while keeping weight layouts 100% `--reuse-weights` compatible). Unlocks `roce_l2_prefetch`, `fuse_decode_prologue`, `early_engram_publish`, `engram_side_layers={1,14}`, `index_side_stream`, `dsa_r2_hoist_kva`, `context_side_stream`, `defer_aux_mhc`, `draft_head_auto_act`, and `single_row_commit`.
  2. Adds 1214 EXL3 DSpark `markov_w1`/`markov_w2` weight fallback + optional `gate.bias_vl` guard in `deepseek41/weights.py`.
  3. Updates `tests/recipes/test_deepseek41_tp3_clean_port.py` (`5/5` PASS).
- [`ignition_aot_handles.patch`](./ignition_aot_handles.patch) — 1-line fix for `ignition/preparation/aot.py:855` extending the Dynamo `unbacked_sources` regex to match plural indexed handle lists (`selector_handles[0]`).
- [`benchmarks/`](./benchmarks/) — raw `bench_head_to_head.py` JSON receipts (`baseline`, `stage1`, `warm_d7`, `warm_d4`).

---

## Verified Benchmarks (2× DGX Spark GB10, Dual-Rail CX7 RoCEv2)

All Stage 1 runs use `--kv-cache-limit 2097152 --memory-limit=-5G` (`2.10M` KV tokens with a safe **`5.2–6.9 GiB`** OS available RAM on both Sparks, up from `~1.1 GiB` before).

| Metric | Baseline TP=2 (old policy, cold) | Stage 1 Cold (RoCE TP=2 policy) | **Stage 1 Warm + CX7 8192 Rings (`d=7`, WINNER)** | Stage 1 Warm (`d=4` A/B) |
|---|---:|---:|---:|---:|
| **Graphs / Kernels** | `79` / `7,351` | `79` / `4,145` (`-43.6%`) | `79` / `4,145` | `58` / `2,760` |
| **Readiness / Engram Wait** | `4.84 ms/step` | **`0.14 ms/step`** (**`34×` lower**) | **`0.14 ms/step`** | `0.14 ms/step` |
| **C=1 Decode (`tok/s`)** | `51.62` | `49.54` (`-6.8%` round time) | **`52.96`** (**`62.16` code**) | `51.52` (`60.16` code) |
| **Prefix Cold / Warm TTFT (`ms`)** | `2489.8 / 300.0` | `2367.7 / 294.4` | **`2397.0 / 285.3`** (`8.40×`) | `2399.6 / 291.1` |
| **C=4 Aggregate (`tok/s`)** | `74.73` | `79.34` | **`97.41`** (**`+30.3%`**) | `91.34` |
| **C=4 GPU Steady (`tok/s`)** | `95.9` | `103.4` | **`105.2`** (`B=4 W=8`, `11.18 tok/rnd`) | `100.5` (`9.50 tok/rnd`) |
| **C=4 p50 / p95 TTFT (`ms`)** | `1728.1 / 3789.4` | `1089.4 / 3457.4` | **`545.5 / 633.7`** (**`-68% / -83%`**) | `670.4 / 754.3` |
| **B=1 GPU Round Latency** | `65.56 ms/rnd` | `61.11 ms/rnd` | **`58.4 ms/rnd`** | `57.5 ms/rnd` |

**Why `d=7` beat `d=4`:** DSpark acceptance stays strong through the tail (`79.5 / 61.0 / 47.5 / 43.5 / 37.9 / 28.7 / 19.2%`), so `d=7` wins on both C=1 (`+2.8%`) and C=4 (`+6.6%`).

---

## Critical Real-World Dual-Spark Tuning Notes

### 1. CX7 Ring Buffers (`1024 -> 8192`)
```bash
sudo ethtool -G enp1s0f0np0 rx 8192 tx 8192
sudo ethtool -G enP2p1s0f0np0 rx 8192 tx 8192
```
Eliminates `rx_out_of_buffer` drops during NFS loads and shaved `~2.7 ms/round` off `B=1` decode (`61.1 -> 58.4 ms/rnd`).

### 2. Local NVMe Engram on Rank 1 (Fixes Cold Long-Context RoCE Two-Shot Timeout!)
If you share a Flare core directory over NFS from Rank 0 -> Rank 1:
- Sequential weights (`103 GiB`) load cleanly over CX7 NFS once at boot (`~46s`).
- **However**, disk-backed Engram issues ~25,000 random 4 KiB `O_DIRECT` reads per 2K prefill chunk. On a cold `24K+` prompt (like a fresh agent session), Rank 0 finishes local NVMe reads in `~11 ms`, while Rank 1 over NFS can stall `1.5–3.5s/chunk`. Because GB10 unified LPDDR5X polls `DEFAULT_SPIN_LIMIT = 20_000_000` in ~2.5s (vs ~20s on PCIe!), Rank 0 hits `RoCE proxy failed: two-shot op ... abandoned: kernel timed out`.
- **Fix:** Copy only Rank 1's 4 Engram shards (`engram-{0,1}-shard-1-{weights,scales}.safetensors`, `95 GiB` total) to Rank 1's local NVMe, copy the tiny `~45 MiB` metadata (`model.safetensors`, `rank-0/`, `rank-1/`), and `mount --bind` `weights/` and `engram-*-shard-0-*` from NFS (use `mount --bind`, not symlinks, because `flare` enforces `O_NOFOLLOW` during `Verify core`).

| Cold Unique-Token Prompt | Before (Rank 1 Engram over NFS) | **After (Rank 1 Local NVMe Engram)** |
|---|---|---|
| **`4k-cold`** | `4.99s` | **`1.81s` TTFT** (`2.75×` faster) |
| **`24k-cold`** | CRASH (`two-shot op timed out`) | **`7.69s` TTFT** (**PASS**, `~3,100+ tok/s`) |
| **`48k-cold`** | — | **`18.12s` TTFT** (**PASS**, `~2,650+ tok/s`) |

---

## License

All patches, benchmarks, and docs in this folder are licensed under **[MITNC-1.0 (MIT + No Claude)](../LICENSE)**.
