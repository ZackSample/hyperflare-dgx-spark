![GLM-5.3 Cyber + DFlash2 on 2x DGX Spark](../assets/glm53-hero.jpg)

# GLM-5.3-Flash Cyber EXL3-MCG (`2.33 bpw`) + DFlash2 for NVIDIA Hyperflare (GB10 `TP=1` & `TP=2`)

Me and my boy Neon wired **ExLlamaV3 MCG split 2/3-bit routed MoE kernels** (`b12x`) and **DFlash2 parallel block-diffusion speculative drafting** (`incoai/GLM-5.3-Flash-DFlash2`) natively into `hyperflare_recipes/recipes/glm53/` — running on **stock `flare v0.7.11`** with zero Rust engine changes.

Companion Hugging Face repo: **[zsample1/GLM-5.3-Flash-Cyber-EXL3-DFlash2-Hyperflare-GB10](https://huggingface.co/zsample1/GLM-5.3-Flash-Cyber-EXL3-DFlash2-Hyperflare-GB10)**

---

## What's in This Folder

- [`b12x_mcg_split.patch`](./b12x_mcg_split.patch) — 14 files (`+757 / -140`) against `b12x`: adds MCG `K=2` codebook support and split `fc2_trellis_bits` (`w13_bits=2`, `w2_bits=3`) directly on fused `trellis_t256` W4A16 MoE kernels (`cos = 0.999999` vs exact Hadamard reference on `sm_121`).
- [`glm53_exl3_dflash2.patch`](./glm53_exl3_dflash2.patch) — 10 files (7 modified, 3 new: `exl3.py`, `draft_config.py`, `dflash.py`) strictly scoped to `hyperflare_recipes/recipes/glm53/`.
- [`benchmarks/`](./benchmarks/) — raw `bench_head_to_head.py` JSON receipts for TP=1, TP=2, no-MTP, and TensorFold head-to-head.

---

## Key Technical Pieces

1. **EXL3-MCG Split K2/K3 W4A16 MoE (`b12x` + `recipes/glm53/exl3.py`):**
   - `Mia-AiLab/GLM-5.3-Flash-DERISKED-Cyber-EXL3-2.33bpw` (`100.77 GiB`) stores 2-bit `gate_proj`/`up_proj` and 3-bit `down_proj` inside every routed MoE layer.
   - Stock `b12x` gated MCG at `K >= 3` and assumed uniform `w13_bits == w2_bits`. Patching `fc2_trellis_bits` + MCG K2 lets the single-launch fused `trellis_t256` kernel decode split 2/3-bit weights straight in registers without upcasting `w13` to 3-bit (`cos = 0.999999` on GB10; DeepSeek `mul1` non-regression `cos = 0.999999`).
   - `--online-mxfp8` quantizes BF16 dense/attention/`lm_head` layers on the fly during export.
2. **Zero-Extra-Kernel DFlash2 on GLM-5.3's 4-Stream mHC (`draft_config.py` + `dflash.py`):**
   - `GLM-5.3-Flash-DERISKED-Cyber-EXL3-2.33bpw` drops the layer-45 MTP head so it fits on a single Spark. Instead, I wired `incoai/GLM-5.3-Flash-DFlash2` (`2.2 GiB`, 5-layer parallel block-diffusion drafter, `block_size=8`, 2-tap dynamic grouped conv, rank-256 top-16 candidate path selector).
   - Because `PreparedGlmLayer` already fuses layer `j`'s post-FFN mHC combine into layer `j + 1`'s `attention_hc`, hooking `residual.mean(dim=1)` right there taps all 5 target layers `[5, 14, 24, 33, 42]` with **zero extra mHC kernels**.
   - Live SM121 Triton grouped-conv parity vs pure PyTorch: `cos_before = 0.999998`, `cos_norm = 0.999995`.
   - Quantizing the drafter (`--draft-body-quantization mxfp8 --draft-head-quantization nvfp4`) shrinks the entire TP=1 resident footprint to **`95.77 GiB`** while keeping `2.26M` KV tokens (`14.4 GiB`).
   - Sampling ranges relaxed to `temperature ∈ [0.01, 2.0]`, `top_p ∈ [0.01, 1.0]` while preserving upstream defaults (`1.0` / `0.95`).

---

## Verified Benchmarks (DGX Spark GB10, `bench_head_to_head.py`, `seed=1234`, `max_tokens=256`, `0` errors)

| Configuration | Cold Boot | GPU / Rank | KV Capacity | Single Decode (`T=0→0.01`) | Prefix Telemetry Decode *(T1/T2/T3)* | Prefix Cold / Warm TTFT | C=4 Agg / Lane (`T=0`) | C=4 Agg / Lane (`T=1.0` warm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TensorFold TP=1 (DFlash2, `T=0`, non-think) | 101.1s | ~110 GiB | 1.64M tok | 38.19 tok/s* | 47.45 tok/s (`43.5/53.9/45.0`) | 2810.5 / 1345.1 ms | 60.97 / 16.29* | — |
| Flare TP=1 No-MTP | 51.1s | 95.50 GiB | 3.07M tok | 18.06 tok/s | 18.00 tok/s | 3013.1 / 281.3 ms | 44.80 / 11.59 | — |
| **Flare TP=1 DFlash2 Q-Draft** (`mxfp8`+`nvfp4`) | **40.4s** | **95.77 GiB** | **2.26M tok** | **28.70 tok/s** (`34.7` GPU steady) | **47.46 tok/s** (`52.2/38.1/52.0`) | **3036.2 / 410.7 ms** | **46.46 / 13.29** | **52.47 / 13.40** (`73.8` GPU burst) |
| **Flare TP=2 DFlash2 Q-Draft** (`mxfp8`+`nvfp4`, RoCEv2) | **35.0s** | **50.06 GiB** | **20.29M tok** | **50.16 tok/s** (`66.0` coding; `57.5–67.7` GPU) | **75.32 / 77.11 tok/s** (peak **`87.4`**) | **1975.5 / 238.9 ms** | **81.44 / 21.92** | **92.79 / 23.70** (`104.2` GPU burst) |

*\*Apples-to-apples note:* TensorFold ran GLM-5.3 non-thinking (`reasoning_chunks=0`), while Hyperflare kept the model's default thinking mode (`reasoning_chunks=256`). On the identical structured **Prefix Telemetry** workload, Flare TP=1 matches/beats TensorFold (`47.46` vs `47.45 tok/s`, faster on 2 of 3 turns) with `2.5×` faster boot, `1.38×` more KV cache, and `3.28×` faster warm TTFT. On TP=2, Flare scales `1.75×` across both C=1 and C=4 with `20.29M` KV tokens (`59 GiB/rank`).

---

## Reproduction

```bash
# 1. Apply patches
patch -d /path/to/site-packages/b12x -p1 < b12x_mcg_split.patch
git -C /path/to/hyperflare-recipes apply glm53_exl3_dflash2.patch

# 2. Export TP=1 (1x DGX Spark GB10)
ignition export /path/to/GLM-5.3-Flash-DERISKED-Cyber-EXL3-2.33bpw \
  --gpus 0 \
  --speculative-method dflash2 \
  --draft-checkpoint /path/to/GLM-5.3-Flash-DFlash2 \
  --draft-body-quantization mxfp8 \
  --draft-head-quantization nvfp4 \
  --online-mxfp8 \
  --language-model-only \
  --mtp-draft-tokens 7 \
  --max-concurrency 8 \
  --autotune-effort off \
  --compile-workers 2

# 3. Export TP=2 (2x DGX Spark GB10 over dual-rail RoCEv2)
# Rank 0 (Main):
ignition export /path/to/GLM-5.3-Flash-DERISKED-Cyber-EXL3-2.33bpw \
  --repo-id local/glm53-cyber-dflash2-tp2 \
  --ranks 2 --rendezvous <RANK0_CX7_IP>:29630 --gpus 0 \
  --speculative-method dflash2 \
  --draft-checkpoint /path/to/GLM-5.3-Flash-DFlash2 \
  --draft-body-quantization mxfp8 \
  --draft-head-quantization nvfp4 \
  --online-mxfp8 \
  --language-model-only \
  --mtp-draft-tokens 7 \
  --max-concurrency 8 \
  --autotune-effort off \
  --compile-workers 2

# Rank 1 (Peer):
ignition join <RANK0_CX7_IP>:29630 --rank 1 --ranks 2 --gpu 0
```

---

## Credits & License

- **Base Model:** [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)
- **De-Risked BF16:** [Blackfrost-AI/GLM-5.3-Flash-Derisked-BF16](https://huggingface.co/Blackfrost-AI/GLM-5.3-Flash-Derisked-BF16)
- **EXL3 2.33 bpw Quant:** [Mia-AiLab/GLM-5.3-Flash-DERISKED-Cyber-EXL3-2.33bpw](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-DERISKED-Cyber-EXL3-2.33bpw) (ExLlamaV3 by turboderp)
- **DFlash2 Drafter:** [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)
- **Runtime:** [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) & `local-inference-lab`
- **This Drop's Patches & Benchmarks:** [MITNC-1.0 (MIT + No Claude)](../LICENSE)
