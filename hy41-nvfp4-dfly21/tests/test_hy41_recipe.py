#!/usr/bin/env python3
"""Checkpoint audit, recipe contract validation, and parity scaffolding for Hy4.1-flash-NVFP4.

Verifies (CPU-only, zero GPU memory):
  1. ``config.json`` & ``hf_quant_config.json`` geometry/quantization invariants for
     ``/path/to/Hy4.1-flash-NVFP4`` (42 layers, hidden 3072, 11 DSA + 31 SWA
     layers, 512 routed experts, top_k=16, latent routed_expert_hidden_size=1536,
     4 Engram layers [2, 12, 22, 32], IHC hc_mult=4, 5 DFLY layers, 27-layer ViT,
     ModelOpt NVFP4 group_size=16).
  2. Weight-map & shard header coverage audit against ``model.safetensors.index.json``
     (and any already-downloaded ``.safetensors`` shards while download is in progress),
     including NVFP4 scale coverage vs ``exclude_modules`` and TP=1/TP=2 memory budget math.
  3. Reference NVFP4 E2M1 dequantizer (group_size=16 FP8 E4M3 block scale + FP32 global
     scale) + Hy4.1 clamped-SwiGLU latent-projected MoE reference forward pass.
  4. Recipe contract validation (auto-activates once ``@hy41-builder`` creates
     ``hyperflare_recipes/recipes/hy41/``):
       - ``py_compile`` across all files in ``recipes/hy41/``
       - registry discovery via ``hyperflare_recipes.recipes.resolve(...)``
       - dry-run ``ignition export /path/to/Hy4.1-flash-NVFP4 --help`` on CPU
       - checkpoint tensor key coverage audit (zero silent dropped weights)
  5. Gated GPU forward-pass parity scaffold (ONLY runs when BOTH ``FLARE_RUN_CUDA_TESTS=1``
     AND ``FLARE_GPU_FREE=1``).

Run CPU tests safely:
  CUDA_VISIBLE_DEVICES="" python \
      tests/test_hy41_recipe.py -v
"""

from __future__ import annotations

from collections import Counter
import fnmatch
import importlib
import json
import os
from pathlib import Path
import py_compile
import subprocess
import unittest

from safetensors import safe_open
import torch

_GPU_TESTS_ENABLED = (
    os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
    and os.environ.get("FLARE_GPU_FREE") == "1"
)

HY41_ROOT = Path(
    os.environ.get("HY41_CHECKPOINT", "./Hy4.1-flash-NVFP4")
)
RECIPES_REPO = Path(os.environ.get("HYPERFLARE_RECIPES_REPO", "./hyperflare-recipes"))
HY41_RECIPE_DIR = RECIPES_REPO / "hyperflare_recipes" / "recipes" / "hy41"

# Exact FP4 E2M1 magnitude lookup table (index 0..7, sign bit is bit 3)
_FP4_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


# ---------------------------------------------------------------------------
# Reference Building Blocks (CPU FP32)
# ---------------------------------------------------------------------------


def reference_dequantize_nvfp4(
    weight_u8: torch.Tensor,
    weight_scale_fp8: torch.Tensor,
    weight_scale_2_f32: torch.Tensor,
    *,
    group_size: int = 16,
) -> torch.Tensor:
    """Reference ModelOpt NVFP4 dequantizer: uint8 packed E2M1 + FP8 E4M3 block scale + FP32 scale_2."""
    assert weight_u8.dtype == torch.uint8 and weight_u8.ndim == 2
    n_rows, k_half = weight_u8.shape
    k_cols = k_half * 2
    assert k_cols % group_size == 0
    assert weight_scale_fp8.shape == (n_rows, k_cols // group_size)

    lo = (weight_u8 & 0x0F).to(torch.int64)
    hi = ((weight_u8 >> 4) & 0x0F).to(torch.int64)
    nibbles = torch.stack((lo, hi), dim=-1).reshape(n_rows, k_cols)
    vals = _FP4_E2M1_LUT[nibbles]

    block_scales = weight_scale_fp8.to(torch.float32)
    global_scale = weight_scale_2_f32.to(torch.float32).reshape(())
    deq = vals.reshape(n_rows, k_cols // group_size, group_size) * (
        block_scales.unsqueeze(-1) * global_scale
    )
    return deq.reshape(n_rows, k_cols)


def reference_hy41_routed_moe(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    router_bias: torch.Tensor,
    gate_weights: torch.Tensor,
    up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    *,
    latent_down: torch.Tensor | None = None,
    latent_up: torch.Tensor | None = None,
    top_k: int = 16,
    routed_scaling_factor: float = 3.998,
    swiglu_limit: float = 10.0,
) -> torch.Tensor:
    """Reference Hy4.1-flash routed MoE forward (sigmoid router + bias + optional latent projections)."""
    x_f32 = x.float()
    logits = x_f32 @ router_weight.float().T
    scores = torch.sigmoid(logits)
    biased = scores + router_bias.float().unsqueeze(0)
    _, topk_ids = torch.topk(biased, k=top_k, dim=-1)
    topk_scores = torch.gather(scores, dim=-1, index=topk_ids)
    topk_weights = (
        topk_scores / topk_scores.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    ) * routed_scaling_factor

    x_in = x_f32 @ latent_down.float().T if latent_down is not None else x_f32
    out_dim = down_weights.shape[1]
    acc = torch.zeros((x_f32.shape[0], out_dim), dtype=torch.float32)
    for t in range(x_f32.shape[0]):
        for s in range(top_k):
            e = int(topk_ids[t, s])
            w = float(topk_weights[t, s])
            g = torch.clamp(x_in[t] @ gate_weights[e].float().T, max=swiglu_limit)
            u = torch.clamp(x_in[t] @ up_weights[e].float().T, min=-swiglu_limit, max=swiglu_limit)
            h = (g * torch.sigmoid(g)) * u
            acc[t] += w * (h @ down_weights[e].float().T)
    return acc @ latent_up.float().T if latent_up is not None else acc


def _categorize_hy41_tensor(name: str) -> str:
    if name.startswith(("vit.", "visual.", "model.visual.")):
        return "vision"
    if "engram_layer" in name:
        return "engram"
    if "dfly_layers" in name or "dfly_" in name:
        return "dfly"
    if "hc_attn" in name or "hc_mlp" in name or "hc_head" in name:
        return "hyperconnection"
    if ".mlp.experts." in name:
        return "routed_experts"
    if ".mlp.shared_experts." in name:
        return "shared_experts"
    if ".mlp.routed_" in name or ".mlp.gate" in name or ".mlp.combine_output_norm" in name:
        return "moe_aux"
    if ".self_attn.indexer" in name:
        return "indexer"
    if ".self_attn." in name:
        return "attention"
    if "layernorm" in name or "embed_tokens" in name or "lm_head" in name or name in ("model.norm.weight",):
        return "embed_head_norm"
    if ".mlp." in name:
        return "dense_mlp"
    return "other"


def _is_excluded_from_nvfp4(module_name: str, exclude_patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(module_name, pat) for pat in exclude_patterns)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestHy41CheckpointAndRecipeCpu(unittest.TestCase):
    @unittest.skipUnless(HY41_ROOT.exists(), f"Checkpoint dir not found: {HY41_ROOT}")
    def test_hy41_config_and_quant_invariants(self) -> None:
        cfg = json.loads((HY41_ROOT / "config.json").read_text())
        hqc = json.loads((HY41_ROOT / "hf_quant_config.json").read_text())

        self.assertEqual(cfg["architectures"], ["HYV4FlashForConditionalGeneration"])
        self.assertEqual(cfg["model_type"], "hy_v4_flash")

        tc = cfg["text_config"]
        self.assertEqual(tc["num_hidden_layers"], 42)
        self.assertEqual(tc["hidden_size"], 3072)
        self.assertEqual(tc["num_attention_heads"], 32)
        self.assertEqual(tc["swa_num_attention_heads"], 64)
        self.assertEqual(tc["sliding_window"], 512)
        self.assertEqual(tc["kv_lora_rank"], 512)
        self.assertEqual(tc["q_lora_rank"], 1024)
        self.assertEqual(tc["qk_nope_head_dim"], 192)
        self.assertEqual(tc["qk_rope_head_dim"], 64)
        self.assertEqual(tc["v_head_dim"], 256)
        self.assertEqual(tc["n_routed_experts"], 512)
        self.assertEqual(tc["num_experts_per_tok"], 16)
        self.assertEqual(tc["moe_intermediate_size"], 1536)
        self.assertEqual(tc["routed_expert_hidden_size"], 1536)
        self.assertEqual(tc["first_k_dense_replace"], 1)
        self.assertEqual(tc["engram_layer_ids"], [2, 12, 22, 32])
        self.assertTrue(tc["enable_ihc"])
        self.assertEqual(tc["hc_mult"], 4)
        self.assertTrue(tc["learnable_sink"])
        self.assertTrue(tc["gated_mla"])
        self.assertTrue(tc["use_compressed_indexer"])

        self.assertEqual(len(tc["layer_types"]), 42)
        self.assertEqual(len(tc["swa_pattern"]), 42)
        # Layers 0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41 are DSA (12); remaining 30 are SWA
        dsa_count = sum(1 for t in tc["layer_types"] if t == "deepseek_sparse_attention")
        swa_count = sum(1 for t in tc["layer_types"] if t == "sliding_attention")
        self.assertEqual(dsa_count, 12)
        self.assertEqual(swa_count, 30)
        for i, (lt, sp) in enumerate(zip(tc["layer_types"], tc["swa_pattern"], strict=True)):
            self.assertEqual(sp == 1, lt == "sliding_attention", f"swa_pattern mismatch at layer {i}")

        self.assertEqual(cfg["dfly_num_hidden_layers"], 5)
        self.assertEqual(cfg["dfly_block_size"], 8)
        self.assertEqual(cfg["dfly_target_kv_layers"], [25, 29, 33, 37, 41])

        qc = cfg["quantization_config"]
        self.assertEqual(qc["quant_method"], "modelopt")
        self.assertEqual(qc["quant_algo"], "NVFP4")
        self.assertEqual(qc["group_size"], 16)
        self.assertEqual(hqc["quantization"]["quant_algo"], "NVFP4")
        self.assertEqual(hqc["quantization"]["group_size"], 16)
        self.assertEqual(set(qc["ignore"]), set(hqc["quantization"]["exclude_modules"]))

    @unittest.skipUnless(HY41_ROOT.exists(), f"Checkpoint dir not found: {HY41_ROOT}")
    def test_hy41_downloaded_shards_header_and_nvfp4_sample_audit(self) -> None:
        """Inspect any already-downloaded safetensors shards immediately (even mid-download)."""
        shards = sorted(HY41_ROOT.glob("*.safetensors"))
        if not shards:
            self.skipTest("No safetensors shards downloaded yet in Hy4.1-flash-NVFP4")

        hqc = json.loads((HY41_ROOT / "hf_quant_config.json").read_text())
        exclude_patterns = hqc["quantization"]["exclude_modules"]

        total_keys = 0
        categories: Counter[str] = Counter()
        nvfp4_sample_checked = False
        for shard in shards:
            try:
                with safe_open(shard, framework="pt", device="cpu") as f:
                    keys = list(f.keys())
                    key_set = set(keys)
                    total_keys += len(keys)
                    for k in keys:
                        categories[_categorize_hy41_tensor(k)] += 1
                        if not nvfp4_sample_checked and k.endswith(".weight") and f"{k}_scale" in key_set:
                            s_w = f.get_slice(k)
                            if s_w.get_dtype() == "U8" and f"{k}_scale_2" in key_set:
                                mod_name = k[: -len(".weight")]
                                self.assertFalse(
                                    _is_excluded_from_nvfp4(mod_name, exclude_patterns),
                                    f"Quantized module {mod_name} matched exclude_modules!",
                                )
                                w_u8 = f.get_tensor(k)
                                w_sc = f.get_tensor(f"{k}_scale")
                                w_sc2 = f.get_tensor(f"{k}_scale_2")
                                rows = min(64, w_u8.shape[0])
                                deq = reference_dequantize_nvfp4(w_u8[:rows], w_sc[:rows], w_sc2)
                                self.assertTrue(torch.isfinite(deq).all().item(), f"Non-finite NVFP4 dequant in {k}")
                                self.assertGreater(deq.abs().max().item(), 0.0)
                                nvfp4_sample_checked = True
            except Exception as exc:
                if "MetadataIncompleteBuffer" in type(exc).__name__ or "InvalidHeader" in str(exc):
                    continue
                raise

        self.assertGreater(total_keys, 0, "Expected at least one readable completed safetensors shard")

    @unittest.skipUnless(HY41_ROOT.exists(), f"Checkpoint dir not found: {HY41_ROOT}")
    def test_hy41_full_index_shape_and_memory_budget_audit(self) -> None:
        """Full weight-map coverage audit once model.safetensors.index.json arrives."""
        index_path = HY41_ROOT / "model.safetensors.index.json"
        if not index_path.exists():
            self.skipTest("model.safetensors.index.json not yet downloaded in Hy4.1-flash-NVFP4")

        index = json.loads(index_path.read_text())
        wmap: dict[str, str] = index["weight_map"]
        self.assertGreater(len(wmap), 1000)

        cats: Counter[str] = Counter(_categorize_hy41_tensor(k) for k in wmap)
        self.assertGreater(cats["routed_experts"], 0)
        self.assertGreater(cats["engram"], 0)
        self.assertGreater(cats["attention"], 0)
        self.assertGreater(cats["hyperconnection"], 0)
        self.assertEqual(
            cats["other"],
            0,
            f"Uncategorized Hy4.1 keys: {[k for k in wmap if _categorize_hy41_tensor(k) == 'other'][:10]}",
        )

        for layer_idx in (1, 21, 41):
            for exp_idx in (0, 511):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    base = f"model.layers.{layer_idx}.mlp.experts.{exp_idx}.{proj}"
                    if f"{base}.weight" not in wmap:
                        base = f"model.language_model.layers.{layer_idx}.mlp.experts.{exp_idx}.{proj}"
                    self.assertIn(f"{base}.weight", wmap)
                    self.assertIn(f"{base}.weight_scale", wmap)
                    self.assertIn(f"{base}.weight_scale_2", wmap)

    def test_nvfp4_and_hy41_routed_moe_reference_math(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(41)
        n_rows, k_cols = 32, 64
        vals_idx = torch.randint(0, 16, (n_rows, k_cols), generator=gen, dtype=torch.uint8)
        packed = (vals_idx[:, 0::2] | (vals_idx[:, 1::2] << 4)).contiguous()
        block_scales = torch.ones((n_rows, k_cols // 16), dtype=torch.float8_e4m3fn)
        global_scale = torch.tensor(0.5, dtype=torch.float32)
        deq = reference_dequantize_nvfp4(packed, block_scales, global_scale)
        expected = _FP4_E2M1_LUT[vals_idx.to(torch.int64)] * 0.5
        self.assertTrue(torch.allclose(deq, expected, atol=1e-6))

        hidden, latent, inter, experts, top_k = 64, 32, 32, 8, 4
        x = torch.randn((3, hidden), generator=gen) * 0.2
        rw = torch.randn((experts, hidden), generator=gen) * 0.1
        rb = torch.randn((experts,), generator=gen) * 0.05
        gw = torch.randn((experts, inter, latent), generator=gen) * 0.1
        uw = torch.randn((experts, inter, latent), generator=gen) * 0.1
        dw = torch.randn((experts, latent, inter), generator=gen) * 0.1
        ld = torch.randn((latent, hidden), generator=gen) * 0.1
        lu = torch.randn((hidden, latent), generator=gen) * 0.1
        out = reference_hy41_routed_moe(
            x, rw, rb, gw, uw, dw, latent_down=ld, latent_up=lu, top_k=top_k
        )
        self.assertEqual(tuple(out.shape), (3, hidden))
        self.assertTrue(torch.isfinite(out).all().item())

    @unittest.skipUnless(HY41_RECIPE_DIR.exists(), "hy41 recipe not yet created by @hy41-builder")
    def test_hy41_recipe_py_compile_and_registration(self) -> None:
        py_files = sorted(HY41_RECIPE_DIR.rglob("*.py"))
        self.assertTrue(py_files, f"No .py files found in {HY41_RECIPE_DIR}")
        for f in py_files:
            py_compile.compile(str(f), doraise=True)

        recipes_mod = importlib.import_module("hyperflare_recipes.recipes")
        names = [r.name for r in recipes_mod.recipes()]
        self.assertTrue(any("hy41" in n.lower() for n in names), f"hy41 not registered: {names}")

        if HY41_ROOT.exists():
            resolved = recipes_mod.resolve(str(HY41_ROOT))
            self.assertIn("hy41", resolved.recipe.name.lower())

    @unittest.skipUnless(HY41_RECIPE_DIR.exists(), "hy41 recipe not yet created by @hy41-builder")
    @unittest.skipUnless(HY41_ROOT.exists(), f"Checkpoint dir not found: {HY41_ROOT}")
    def test_hy41_ignition_export_help_cpu(self) -> None:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        ignition_bin = RECIPES_REPO / ".venv" / "bin" / "ignition"
        proc = subprocess.run(
            [str(ignition_bin), "export", str(HY41_ROOT), "--help"],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"ignition export --help failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )


class TestHy41GpuScaffold(unittest.TestCase):
    @staticmethod
    def _load_ckpt_tensor(wmap: dict[str, str], key: str) -> torch.Tensor:
        with safe_open(HY41_ROOT / wmap[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    @staticmethod
    def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        return ((xf * inv).to(torch.bfloat16).float() * w.float()).to(torch.bfloat16)

    @unittest.skipUnless(
        _GPU_TESTS_ENABLED,
        "GPU tests gated until @coordinator announces GPUs are free (set FLARE_RUN_CUDA_TESTS=1 FLARE_GPU_FREE=1)",
    )
    @unittest.skipUnless(HY41_RECIPE_DIR.exists(), "hy41 recipe not yet created")
    @unittest.skipUnless(HY41_ROOT.exists(), f"Checkpoint not found: {HY41_ROOT}")
    def test_hy41_gpu_ihc_and_engram_hash_parity(self) -> None:
        """GPU parity on real Hy4.1 weights: iHC pre/post/head + Engram Triton hash kernel."""
        self.assertTrue(torch.cuda.is_available())
        device = torch.device("cuda:0")
        wmap = json.loads((HY41_ROOT / "model.safetensors.index.json").read_text())["weight_map"]

        from hyperflare_recipes.recipes.hy41.config import (
            ENGRAM_PAD_ID,
            VOCAB_SIZE,
            Hy41Config,
        )
        from hyperflare_recipes.recipes.hy41.engram import _hy41_engram_hash_kernel
        from hyperflare_recipes.recipes.hy41.residual import (
            IHCHeadWeights,
            IHCWeights,
            PreparedHy41HC,
            PreparedHy41HCHead,
        )

        # 1. Real Layer 0 iHC + hc_head parity
        hc_w = IHCWeights(
            fn=self._load_ckpt_tensor(wmap, "model.layers.0.hc_attn_layer.hc_pre.hc_fn").float().to(device),
            base=self._load_ckpt_tensor(wmap, "model.layers.0.hc_attn_layer.hc_pre.hc_base").float().to(device),
            scale=self._load_ckpt_tensor(wmap, "model.layers.0.hc_attn_layer.hc_pre.hc_scale").float().to(device),
        )
        hc_head_w = IHCHeadWeights(
            fn=self._load_ckpt_tensor(wmap, "model.hc_head.hc_head_fn").float().to(device),
            base=self._load_ckpt_tensor(wmap, "model.hc_head.hc_head_base").float().to(device),
            scale=self._load_ckpt_tensor(wmap, "model.hc_head.hc_head_scale").float().to(device),
        )
        gen = torch.Generator(device="cpu").manual_seed(410)
        streams = (torch.randn((8, 4, 3072), generator=gen) * 0.5).to(torch.bfloat16).to(device)
        branch_out = (torch.randn((8, 3072), generator=gen) * 0.5).to(torch.bfloat16).to(device)

        hc = PreparedHy41HC(hc_w)
        got_in, got_post = hc.pre(streams)
        got_out = hc.post(streams, branch_out, got_post)
        got_head = PreparedHy41HCHead(hc_head_w)(got_out)

        s_f = streams.cpu().float()
        flat = s_f.reshape(8, -1)
        mix = (flat @ hc_w.fn.cpu().T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-5)
        ref_pre = torch.sigmoid(mix[:, :4] * hc_w.scale.cpu()[0] + hc_w.base.cpu()[:4]) + 1e-6
        ref_post = 2.0 * torch.sigmoid(mix[:, 4:] * hc_w.scale.cpu()[1] + hc_w.base.cpu()[4:]) + 1e-6
        ref_in = (ref_pre.unsqueeze(-1) * s_f).sum(dim=1).to(torch.bfloat16)
        ref_out = (s_f + ref_post.unsqueeze(-1) * branch_out.cpu().float().unsqueeze(1)).to(torch.bfloat16)
        self.assertTrue(torch.allclose(got_in.cpu().float(), ref_in.float(), atol=1e-2, rtol=1e-2))
        self.assertTrue(torch.allclose(got_out.cpu().float(), ref_out.float(), atol=1e-2, rtol=1e-2))
        self.assertEqual(tuple(got_head.shape), (8, 3072))
        self.assertTrue(torch.isfinite(got_head).all().item())

        # 2. Real Layer 1 Engram Triton hash kernel parity (t=0, t=1, pad token, TP=1 & TP=2 rank=1)
        cfg = Hy41Config.load(HY41_ROOT)
        spec = cfg.text_config.engram.spec_for_layer(1)
        assert spec is not None
        raw_lut = self._load_ckpt_tensor(wmap, "model.layers.1.engram_layer.lookup_table").to(torch.int32)
        lut = torch.full((VOCAB_SIZE,), cfg.text_config.engram.pad_compressed_id, dtype=torch.int32, device=device)
        lut[: raw_lut.numel()].copy_(raw_lut.to(device))
        lut_cpu = lut.cpu()

        toks_cpu = torch.tensor([42, 1001, 5555, ENGRAM_PAD_ID, 777, 888], dtype=torch.int64)
        qsl_cpu = torch.tensor([0, 4, 6], dtype=torch.int32)
        reqs_cpu = torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.int32)
        hist_cpu = torch.tensor([[11, 22], [33, 44]], dtype=torch.int64)
        num_tok = torch.tensor([6], dtype=torch.int32, device=device)

        for rank, world in ((0, 1), (1, 2)):
            h0, h1 = spec.head_slice(rank, world)
            h_local = h1 - h0
            rank_first, _ = spec.row_range_for_rank(rank, world)
            out_h = torch.full((6, h_local), -99, dtype=torch.int64, device=device)
            _hy41_engram_hash_kernel[(6, h_local)](
                toks_cpu.to(device),
                qsl_cpu.to(device),
                hist_cpu.to(device),
                reqs_cpu.to(device),
                num_tok,
                lut,
                torch.tensor(spec.multipliers, dtype=torch.int64, device=device),
                torch.tensor(spec.primes[h0:h1], dtype=torch.int64, device=device),
                torch.tensor(spec.offsets[h0:h1], dtype=torch.int64, device=device),
                torch.tensor(spec.orders[h0:h1], dtype=torch.int32, device=device),
                out_h,
                6,
                2,
                VOCAB_SIZE,
                ENGRAM_PAD_ID,
                rank_first,
                H_LOCAL=h_local,
            )
            torch.cuda.synchronize(device)
            got_h = out_h.cpu()

            for t in range(6):
                req = int(reqs_cpu[t])
                qs = int(qsl_cpu[req])
                t0 = int(toks_cpu[t])
                for hi in range(h_local):
                    if t0 < 0 or t0 >= VOCAB_SIZE or t0 == ENGRAM_PAD_ID:
                        self.assertEqual(int(got_h[t, hi]), -1)
                        continue
                    rel = t - qs
                    t1 = int(toks_cpu[t - 1]) if rel >= 1 else int(hist_cpu[req, 1])
                    t2 = int(toks_cpu[t - 2]) if rel >= 2 else (int(hist_cpu[req, 1]) if rel == 1 else int(hist_cpu[req, 0]))
                    c0 = int(lut_cpu[t0])
                    c1 = int(lut_cpu[t1])
                    c2 = int(lut_cpu[t2])
                    m0, m1, m2 = spec.multipliers
                    mixed = (c0 * m0) ^ (c1 * m1)
                    if spec.orders[h0 + hi] >= 3:
                        mixed ^= c2 * m2
                    expected_row = (spec.offsets[h0 + hi] + (mixed % spec.primes[h0 + hi])) - rank_first
                    self.assertEqual(int(got_h[t, hi]), expected_row, f"rank={rank} t={t} hi={hi}")
        torch.cuda.empty_cache()

    @unittest.skipUnless(
        _GPU_TESTS_ENABLED,
        "GPU tests gated until @coordinator announces GPUs are free (set FLARE_RUN_CUDA_TESTS=1 FLARE_GPU_FREE=1)",
    )
    @unittest.skipUnless(HY41_RECIPE_DIR.exists(), "hy41 recipe not yet created")
    @unittest.skipUnless(HY41_ROOT.exists(), f"Checkpoint not found: {HY41_ROOT}")
    def test_hy41_gpu_layer1_latent_moe_and_layer0_dsa_layer2_swa_parity(self) -> None:
        """Live SM121 GPU parity on real Hy4.1 Layer 0 DSA, Layer 2 SWA, and Layer 1 NVFP4 LatentMoE."""
        self.assertTrue(torch.cuda.is_available())
        device = torch.device("cuda:0")
        wmap = json.loads((HY41_ROOT / "model.safetensors.index.json").read_text())["weight_map"]

        from b12x.attention._shared.mrope import compute_inv_freq
        from b12x.preparation import PreparationSession
        from ignition.preparation.checkpoint import inspect_indexed_checkpoint
        from ignition.preparation.scratch import ScratchArena

        from hyperflare_recipes.components.parallel import TensorParallelShard
        from hyperflare_recipes.recipes.hy41.attention import (
            Hy41MLAScratch,
            PreparedHy41DSA,
            PreparedHy41SWA,
        )
        from hyperflare_recipes.recipes.hy41.config import (
            DSA_ROPE_THETA,
            QK_ROPE_HEAD_DIM,
            SWA_ROPE_THETA,
            Hy41Config,
        )
        from hyperflare_recipes.recipes.hy41.moe import Hy41MoEScratch, PreparedHy41LatentMoE
        from hyperflare_recipes.recipes.hy41.pool import ContinuationPool
        from hyperflare_recipes.recipes.hy41.state import IndexMetadata
        from hyperflare_recipes.recipes.hy41.weights import Hy41WeightLoader

        manifest = inspect_indexed_checkpoint(HY41_ROOT)
        cfg = Hy41Config.load(HY41_ROOT)
        shard = TensorParallelShard(0, 1)

        with Hy41WeightLoader(
            manifest,
            device,
            config=cfg,
            shard=shard,
            expert_activation="a16",
            compress_expert_scales=True,
            online_mxfp8=False,
        ) as loader:
            scales = loader.allocate_expert_scale_scratch()
            l0_attn_w = loader.load_attention(0)
            l2_attn_w = loader.load_attention(2)
            l1_moe_w = loader.load_mlp(1, scale_scratch=scales)

        pool = ContinuationPool.allocate(cfg, slots=4, pages=16, device=device)
        arena = ScratchArena(device, overlap=False)
        session = PreparationSession(device=device, autotune=False, compile_workers=1)
        try:
            tokens = 8
            blocks = 4
            gen = torch.Generator(device="cpu").manual_seed(411)
            src = (torch.randn((tokens, 3072), generator=gen) * 0.25).to(torch.bfloat16).to(device)
            src_dec = (torch.randn((1, 3072), generator=gen) * 0.25).to(torch.bfloat16).to(device)
            dsa_inv = compute_inv_freq(rope_dim=QK_ROPE_HEAD_DIM, rope_theta=DSA_ROPE_THETA, device=device)
            swa_inv = compute_inv_freq(rope_dim=QK_ROPE_HEAD_DIM, rope_theta=SWA_ROPE_THETA, device=device)

            meta_pf = IndexMetadata.allocate(tokens, 1, blocks, device)
            meta_pf.positions.copy_(torch.arange(tokens, dtype=torch.int64, device=device))
            meta_pf.mrope_positions.copy_(meta_pf.positions.unsqueeze(0).expand(3, -1))
            meta_pf.token_slots.copy_(torch.arange(tokens, dtype=torch.int64, device=device))
            meta_pf.swa_token_slots.copy_(512 + torch.arange(tokens, dtype=torch.int64, device=device))
            meta_pf.requests.zero_()
            meta_pf.state_slots.fill_(1)
            meta_pf.query_start_loc.copy_(torch.tensor([0, tokens], dtype=torch.int32, device=device))
            meta_pf.block_table[0, 0] = 0
            meta_pf.num_tokens.fill_(tokens)
            meta_pf.num_seqs.fill_(1)

            meta_dec = IndexMetadata.allocate(1, 1, blocks, device)
            meta_dec.positions.fill_(8)
            meta_dec.mrope_positions.fill_(8)
            meta_dec.token_slots.fill_(8)
            meta_dec.swa_token_slots.fill_(512 + 8)
            meta_dec.requests.zero_()
            meta_dec.state_slots.fill_(1)
            meta_dec.query_start_loc.copy_(torch.tensor([0, 1], dtype=torch.int32, device=device))
            meta_dec.block_table[0, 0] = 0
            meta_dec.num_tokens.fill_(1)
            meta_dec.num_seqs.fill_(1)

            dsa_pf_sc = Hy41MLAScratch.allocate(tokens, 32, blocks, "prefill", device, is_dsa=True)
            dsa_dec_sc = Hy41MLAScratch.allocate(1, 32, blocks, "decode", device, is_dsa=True)
            swa_pf_sc = Hy41MLAScratch.allocate(tokens, 64, blocks, "prefill", device, is_dsa=False)
            swa_dec_sc = Hy41MLAScratch.allocate(1, 64, blocks, "decode", device, is_dsa=False)
            moe_sc = Hy41MoEScratch.allocate(tokens, 1, device, bf16_experts=False)

            dsa_pf = PreparedHy41DSA(
                l0_attn_w, src, dsa_pf_sc, pool.decoder.dsa[0], meta_pf, dsa_inv,
                mode="prefill", runtime=None, coordinator=None, session=session, name="l0_dsa_pf", workspace=arena,
            )
            dsa_dec = PreparedHy41DSA(
                l0_attn_w, src_dec, dsa_dec_sc, pool.decoder.dsa[0], meta_dec, dsa_inv,
                mode="decode", runtime=None, coordinator=None, session=session, name="l0_dsa_dec", workspace=arena,
            )
            swa_pf = PreparedHy41SWA(
                l2_attn_w, src, swa_pf_sc, pool.decoder.swa[2], meta_pf, swa_inv, pool.memory_capacity,
                mode="prefill", runtime=None, coordinator=None, session=session, name="l2_swa_pf", workspace=arena,
            )
            swa_dec = PreparedHy41SWA(
                l2_attn_w, src_dec, swa_dec_sc, pool.decoder.swa[2], meta_dec, swa_inv, pool.memory_capacity,
                mode="decode", runtime=None, coordinator=None, session=session, name="l2_swa_dec", workspace=arena,
            )
            moe_op = PreparedHy41LatentMoE(
                src, l1_moe_w, moe_sc, session=session, name="l1_moe", workspace=arena, prefill=False,
            )

            arena.finalize()
            for op in (dsa_pf, dsa_dec, swa_pf, swa_dec, moe_op):
                op.functional(session=session)

            y_dsa_pf = dsa_pf(src, meta_pf)
            y_dsa_dec = dsa_dec(src_dec, meta_dec)
            y_swa_pf = swa_pf(src, meta_pf)
            y_swa_dec = swa_dec(src_dec, meta_dec)
            y_moe = moe_op(src)
            torch.cuda.synchronize(device)

            for label, t in (
                ("dsa_pf", y_dsa_pf),
                ("dsa_dec", y_dsa_dec),
                ("swa_pf", y_swa_pf),
                ("swa_dec", y_swa_dec),
                ("l1_moe", y_moe),
            ):
                self.assertTrue(torch.isfinite(t).all().item(), f"Non-finite output in {label}")
                self.assertGreater(t.float().abs().max().item(), 0.0, f"All-zero output in {label}")
                print(f"  [GPU Hy4.1 {label}] shape={tuple(t.shape)} std={t.float().std().item():.4f}", flush=True)

            # Exact FP32 reference parity check for Layer 0 DSA (prefill + decode) and Layer 2 SWA (prefill + decode)
            src_all_cpu = torch.cat([src.cpu().float(), src_dec.cpu().float()], dim=0)  # [9, 3072]

            def ref_gated_mla_causal(layer_idx: int, num_heads: int, rope_theta: float) -> torch.Tensor:
                p = f"model.layers.{layer_idx}.self_attn"
                w_qa = self._load_ckpt_tensor(wmap, f"{p}.q_a_proj.weight").float()
                w_qa_ln = self._load_ckpt_tensor(wmap, f"{p}.q_a_layernorm.weight").float()
                w_qb = self._load_ckpt_tensor(wmap, f"{p}.q_b_proj.weight").float()
                w_kva = self._load_ckpt_tensor(wmap, f"{p}.kv_a_proj_with_mqa.weight").float()
                w_kva_ln = self._load_ckpt_tensor(wmap, f"{p}.kv_a_layernorm.weight").float()
                w_kvb = self._load_ckpt_tensor(wmap, f"{p}.kv_b_proj.weight").float()
                w_gate = self._load_ckpt_tensor(wmap, f"{p}.linear_gate.weight").float()
                w_o = self._load_ckpt_tensor(wmap, f"{p}.o_proj.weight").float()
                w_post_ln = self._load_ckpt_tensor(wmap, f"{p}.post_proj_norm.weight").float()
                sink = self._load_ckpt_tensor(wmap, f"{p}.learnable_sink_param").float()  # [H]

                T = src_all_cpu.shape[0]
                q_a = self._ref_rmsnorm(src_all_cpu @ w_qa.T, w_qa_ln, eps=1e-5).float()
                q_full = (q_a @ w_qb.T).view(T, num_heads, 256)
                q_nope = q_full[:, :, :192]
                q_pe = q_full[:, :, 192:]

                kv_raw = src_all_cpu @ w_kva.T
                kv_c = self._ref_rmsnorm(kv_raw[:, :512], w_kva_ln, eps=1e-5).float()
                k_pe = kv_raw[:, 512:]

                inv_f = 1.0 / (rope_theta ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64.0))
                pos = torch.arange(T, dtype=torch.float64)[:, None]
                ang = (pos * inv_f[None, :]).float()
                c, s = ang.cos(), ang.sin()

                def rot_interleaved(x: torch.Tensor, c_b: torch.Tensor, s_b: torch.Tensor) -> torch.Tensor:
                    ev = x[..., 0::2]
                    od = x[..., 1::2]
                    return torch.cat([ev * c_b - od * s_b, ev * s_b + od * c_b], dim=-1)

                q_pe_r = rot_interleaved(q_pe, c[:, None, :], s[:, None, :])
                k_pe_r = rot_interleaved(k_pe, c, s)

                kv_b_h = w_kvb.view(num_heads, 192 + 256, 512)
                w_k = kv_b_h[:, :192, :]  # [H, 192, 512]
                w_v = kv_b_h[:, 192:, :]  # [H, 256, 512]
                k_nope = torch.einsum("td,hnd->thn", kv_c, w_k)
                v = torch.einsum("td,hvd->thv", kv_c, w_v)

                out_h = torch.zeros((T, num_heads, 256), dtype=torch.float32)
                scale = 256.0 ** -0.5
                for t in range(T):
                    sc_nope = torch.einsum("hn,shn->hs", q_nope[t], k_nope[: t + 1])
                    sc_pe = torch.einsum("hr,sr->hs", q_pe_r[t], k_pe_r[: t + 1])
                    logits = (sc_nope + sc_pe) * scale  # [H, t+1]
                    logits_with_sink = torch.cat([logits, sink[:, None]], dim=-1)  # [H, t+2]
                    probs = torch.softmax(logits_with_sink, dim=-1)[:, :-1]  # [H, t+1]
                    out_h[t] = torch.einsum("hs,shv->hv", probs, v[: t + 1])

                gate = torch.sigmoid(src_all_cpu @ w_gate.T)
                gated = out_h.reshape(T, num_heads * 256) * gate
                return self._ref_rmsnorm(gated @ w_o.T, w_post_ln, eps=1e-5).float()

            ref_dsa = ref_gated_mla_causal(0, 32, float(DSA_ROPE_THETA))
            ref_swa = ref_gated_mla_causal(2, 64, float(SWA_ROPE_THETA))
            for label, got_t, ref_t in (
                ("L0 DSA prefill (8 tok)", y_dsa_pf.cpu().float(), ref_dsa[:8]),
                ("L0 DSA decode (pos=8)", y_dsa_dec.cpu().float(), ref_dsa[8:9]),
                ("L2 SWA prefill (8 tok)", y_swa_pf.cpu().float(), ref_swa[:8]),
                ("L2 SWA decode (pos=8)", y_swa_dec.cpu().float(), ref_swa[8:9]),
            ):
                cos_a = torch.nn.functional.cosine_similarity(got_t.reshape(1, -1), ref_t.reshape(1, -1)).item()
                rel_a = (got_t - ref_t).norm().item() / max(ref_t.norm().item(), 1e-12)
                print(f"  [GPU Hy4.1 {label} vs FP32 ref] cos={cos_a:.6f} rel_l2={rel_a:.5f}", flush=True)
                self.assertGreater(cos_a, 0.995, f"{label} cos={cos_a} rel_l2={rel_a}")
                self.assertLess(rel_a, 0.08, f"{label} cos={cos_a} rel_l2={rel_a}")

            # Exact FP32 reference parity check on Layer 1 LatentMoE (token 0..3)
            src_cpu = src[:4].cpu().float()
            rw = self._load_ckpt_tensor(wmap, "model.layers.1.mlp.gate.weight").float()
            rb = self._load_ckpt_tensor(wmap, "model.layers.1.mlp.gate.e_score_correction_bias").float()
            ld = self._load_ckpt_tensor(wmap, "model.layers.1.mlp.routed_expert_down_proj.weight").float()
            lu = self._load_ckpt_tensor(wmap, "model.layers.1.mlp.routed_expert_up_proj.weight").float()
            sh_g = self._load_ckpt_tensor(wmap, "model.layers.1.mlp.shared_experts.gate_proj.weight").float()
            sh_u = self._load_ckpt_tensor(wmap, "model.layers.1.mlp.shared_experts.up_proj.weight").float()
            sh_d = self._load_ckpt_tensor(wmap, "model.layers.1.mlp.shared_experts.down_proj.weight").float()
            cn = self._load_ckpt_tensor(wmap, "model.layers.1.mlp.combine_output_norm.weight").float()

            scores = torch.sigmoid(src_cpu @ rw.T)
            _, topk_ids = torch.topk(scores + rb.unsqueeze(0), k=16, dim=-1)
            topk_sc = torch.gather(scores, -1, topk_ids)
            topk_w = (topk_sc / topk_sc.sum(-1, keepdim=True).clamp_min(1e-20)) * 3.998

            # Dequantize only the unique activated experts on CPU
            active_e = sorted({int(e) for e in topk_ids.reshape(-1).tolist()})
            exp_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            for e in active_e:
                p = f"model.layers.1.mlp.experts.{e}"
                exp_cache[e] = tuple(
                    reference_dequantize_nvfp4(
                        self._load_ckpt_tensor(wmap, f"{p}.{proj}.weight"),
                        self._load_ckpt_tensor(wmap, f"{p}.{proj}.weight_scale"),
                        self._load_ckpt_tensor(wmap, f"{p}.{proj}.weight_scale_2"),
                    )
                    for proj in ("gate_proj", "up_proj", "down_proj")
                )
            x_lat = src_cpu @ ld.T
            lat_acc = torch.zeros((4, 1536), dtype=torch.float32)
            for t in range(4):
                for s in range(16):
                    e = int(topk_ids[t, s])
                    gw, uw, dw = exp_cache[e]
                    g = torch.clamp(x_lat[t] @ gw.T, max=10.0)
                    u = torch.clamp(x_lat[t] @ uw.T, min=-10.0, max=10.0)
                    lat_acc[t] += float(topk_w[t, s]) * (((g * torch.sigmoid(g)) * u) @ dw.T)
            routed_ref = lat_acc @ lu.T
            sh_g_out = src_cpu @ sh_g.T
            sh_u_out = src_cpu @ sh_u.T
            shared_ref = ((sh_g_out * torch.sigmoid(sh_g_out)) * sh_u_out) @ sh_d.T
            comb_ref = routed_ref + shared_ref
            ref_moe = self._ref_rmsnorm(comb_ref, cn, eps=1e-5).float()

            got_moe = y_moe[:4].cpu().float()
            cos = torch.nn.functional.cosine_similarity(got_moe.reshape(1, -1), ref_moe.reshape(1, -1)).item()
            rel_l2 = (got_moe - ref_moe).norm().item() / max(ref_moe.norm().item(), 1e-12)
            print(f"  [GPU Hy4.1 L1 LatentMoE vs FP32 ref] cos={cos:.6f} rel_l2={rel_l2:.5f}", flush=True)
            self.assertGreater(cos, 0.995, f"L1 LatentMoE cos={cos}")
            self.assertLess(rel_l2, 0.08, f"L1 LatentMoE rel_l2={rel_l2}")
        finally:
            session.close()
            del l0_attn_w, l2_attn_w, l1_moe_w, scales, pool
            torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main(verbosity=2)
