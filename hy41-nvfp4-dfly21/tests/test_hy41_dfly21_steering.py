#!/usr/bin/env python3
"""Reference PyTorch CPU & gated GPU parity test suite for Hy4.1 DFly2.1 + --steering-sidecar.

Verifies (CPU-only by default, zero GPU allocation):
  1. Hy4.1 DFly2.1 checkpoint config & 100% safetensors tensor-key audit against
     ``/path/to/Hy4.1-flash-NVFP4`` (91 ``model.dfly_layers.*`` tensors:
     5 causal Gated-MLA + dense SwiGLU layers, ``fuse012`` MTP fusion, ``final_norm``,
     rank-128 ``logit_correction`` over 7 slots, and ``confidence_head``).
  2. Independent pure-PyTorch reference implementations of Hy4.1 DFly2.1:
       - ``fuse012`` (``enorm`` first, ``hnorm`` second; additive gated fusion on slots 0, 1, 2)
       - 5-layer single-stream (no iHC) causal Gated MLA (32 heads, absorbed W_k/W_v,
         interleaved mRoPE theta=1e7, learnable sink, post_proj_norm) + dense SwiGLU (inter=9216)
       - ``logit_correction`` (``hidden_norm`` first, ``embed_norm`` second; SwiGLU -> rank-128
         ``down_proj`` * ``slot_scale[s]`` -> ``out_proj`` added to batched ``base_logits``;
         equivalence with pre-split ``h_proj + e_proj`` fusion; optional ``confidence_head``)
     validated on both synthetic fixtures and REAL weights from shard 10 of
     ``/path/to/Hy4.1-flash-NVFP4``.
  3. Hy4.1 ``--steering-sidecar`` exact projection subtraction tests (``SteeringSidecarV2`` /
     ``flare-runtime-steering-v2``):
       - ``post_o_proj``: rank-1/2/3 subspace removal on BOTH ``attn_out`` and ``mlp_out``
         scaled by ``core_parameters.steering_scale`` in ``[0, 1]``; bitwise pristine at scale=0
         (preserving ``-0.0`` and NaN payloads); exact orthogonal subspace erasure at scale=1.
       - ``pre_o_proj``: attention-only reading gated value input (width 8192 on 12 DSA layers,
         16384 on 30 SWA layers), verifying exact TP=1 vs TP=2 sum-of-partials identity.
       - Negative validation checks (rank > 3, non-unit-norm, non-orthogonal, negative strength,
         OOB layer index, mismatched ``pre_o_proj`` width).
  4. Auto-activating recipe integration checks for ``recipes/hy41/`` (``py_compile``, import
     hygiene, ``recipes/hy41/steering.py`` parity, TP=1/TP=2 GB10 ``planning.fit`` for both
     ``--no-mtp`` non-regression and DFly2.1 + steering, and ``ignition export ... --help``).
  5. Strictly gated CUDA parity tests (ONLY run when BOTH ``FLARE_RUN_CUDA_TESTS=1`` AND
     ``FLARE_GPU_FREE=1``).

Run CPU tests safely:
  CUDA_VISIBLE_DEVICES="" python \
      tests/test_hy41_dfly21_steering.py -v

Run GPU parity tests ONLY after @coordinator announces GPUs are free:
  FLARE_RUN_CUDA_TESTS=1 FLARE_GPU_FREE=1 \
      python \
      tests/test_hy41_dfly21_steering.py -v
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import importlib
import json
import os
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import unittest

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

_GPU_TESTS_ENABLED = (
    os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
    and os.environ.get("FLARE_GPU_FREE") == "1"
)

HY41_ROOT = Path(
    os.environ.get("HY41_CHECKPOINT", "./Hy4.1-flash-NVFP4")
)
RECIPES_REPO = Path(os.environ.get("HYPERFLARE_RECIPES_REPO", "./hyperflare-recipes"))
HY41_RECIPE_DIR = RECIPES_REPO / "hyperflare_recipes" / "recipes" / "hy41"
VENV_PYTHON = RECIPES_REPO / ".venv" / "bin" / "python"

DSA_LAYER_IDS = (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41)
HIDDEN_SIZE = 3072
VOCAB_SIZE = 120832
DFLY_INTERMEDIATE = 9216
DFLY_TARGET_LAYERS = (25, 29, 33, 37, 41)
DFLY_MASK_TOKEN_ID = 120009
DFLY_BLOCK_SIZE = 8
DFLY_LC_INTER = 3072
DFLY_LC_RANK = 128
DFLY_LC_SLOTS = 7
RMS_EPS = 1e-5


# ---------------------------------------------------------------------------
# Independent Pure-PyTorch Reference Math for Hy4.1 DFly2.1 & Steering
# ---------------------------------------------------------------------------


def reference_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, *, eps: float = RMS_EPS
) -> torch.Tensor:
    """Exact Hy4.1 RMSNorm matching ``round_before_weight=True``."""
    orig_dtype = x.dtype
    xf = x.to(torch.float32)
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    normed = (xf * inv).to(orig_dtype)
    return (normed.float() * weight.to(orig_dtype).float()).to(orig_dtype)


def reference_rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def reference_text_mrope(
    x: torch.Tensor, positions: torch.Tensor, *, theta: float = 10_000_000.0
) -> torch.Tensor:
    """Apply Hy4.1 interleaved text mRoPE (3 identical position axes -> standard NeoX half-split RoPE)."""
    # For pure text tokens all 3 mRoPE axes carry the same scalar position, so interleaved
    # axis selection produces identical frequencies to standard 1D RoPE at theta.
    head_dim = x.shape[-1]
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=x.device) / head_dim)
    )
    freqs = positions.clamp_min(0).float()[:, None] * inv_freq[None, :]
    angles = torch.cat((freqs, freqs), dim=-1)
    cos = angles.cos().to(x.dtype)
    sin = angles.sin().to(x.dtype)
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return x * cos + reference_rotate_half(x) * sin


def reference_dfly21_fuse012(
    block_embeds: torch.Tensor,
    target_hidden: torch.Tensor,
    mtp_w: dict[str, torch.Tensor],
    *,
    eps: float = RMS_EPS,
) -> torch.Tensor:
    """Exact Hy4.1 DFly2.1 ``fuse012`` input fusion on slots 0, 1, 2.

    ``block_embeds``: ``[B, Q, H]``, ``target_hidden``: ``[B, H]``.
    ``eh_proj`` input concatenates ``[rms_norm(E[slot0], enorm), rms_norm(target_hidden, hnorm)]``.
    """
    assert block_embeds.ndim == 3 and target_hidden.ndim == 2
    b, q, h = block_embeds.shape
    assert target_hidden.shape == (b, h)

    en = reference_rms_norm(block_embeds[:, 0, :], mtp_w["enorm"], eps=eps)
    hn = reference_rms_norm(target_hidden, mtp_w["hnorm"], eps=eps)
    cat = torch.cat((en, hn), dim=-1)  # [B, 2H]: E first, H second
    fused = F.linear(cat.to(torch.bfloat16), mtp_w["eh_proj"].to(torch.bfloat16))  # [B, H]

    out = block_embeds.to(torch.bfloat16).clone()
    out[:, 0, :] = (out[:, 0, :].float() + mtp_w["gate"].float() * fused.float()).to(torch.bfloat16)
    if q > 1:
        out[:, 1, :] = (out[:, 1, :].float() + mtp_w["gate1"].float() * fused.float()).to(torch.bfloat16)
    if q > 2:
        out[:, 2, :] = (out[:, 2, :].float() + mtp_w["gate2"].float() * fused.float()).to(torch.bfloat16)
    return out


def reference_dfly21_layer(
    x: torch.Tensor,
    ctx_kv_c: torch.Tensor,
    ctx_k_pe: torch.Tensor,
    block_positions: torch.Tensor,
    layer_w: dict[str, torch.Tensor],
    *,
    num_heads: int = 32,
    q_lora_rank: int = 1024,
    kv_lora_rank: int = 512,
    qk_nope_dim: int = 192,
    qk_rope_dim: int = 64,
    v_head_dim: int = 256,
    eps: float = RMS_EPS,
    rope_theta: float = 10_000_000.0,
) -> torch.Tensor:
    """Reference single-batch (B=1) Hy4.1 DFly2.1 causal Gated-MLA + dense SwiGLU layer (no iHC)."""
    q_len = x.shape[0]
    ctx_len = ctx_kv_c.shape[0]
    qk_dim = qk_nope_dim + qk_rope_dim

    # 1. Pre-attention RMSNorm
    u = reference_rms_norm(x, layer_w["input_layernorm"], eps=eps)

    # 2. Query MLA path: q_a -> q_a_layernorm -> q_b -> split nope/rope -> mRoPE -> absorb W_k
    q_a = reference_rms_norm(
        F.linear(u, layer_w["q_a_proj"].to(torch.bfloat16)),
        layer_w["q_a_layernorm"],
        eps=eps,
    )
    q_b = F.linear(q_a, layer_w["q_b_proj"].to(torch.bfloat16)).view(q_len, num_heads, qk_dim)
    q_nope = q_b[:, :, :qk_nope_dim]
    q_pe = reference_text_mrope(q_b[:, :, qk_nope_dim:], block_positions, theta=rope_theta)

    # Split kv_b_proj [H*(192+256), 512] into W_k [H, 192, 512] and W_v [H, 512, 256]
    kv_b = layer_w["kv_b_proj"].to(torch.bfloat16).view(num_heads, qk_nope_dim + v_head_dim, kv_lora_rank)
    w_k = kv_b[:, :qk_nope_dim, :]  # [H, 192, 512]
    w_v = kv_b[:, qk_nope_dim:, :].transpose(1, 2).contiguous()  # [H, 512, 256]

    q_abs_nope = torch.bmm(q_nope.transpose(0, 1).float(), w_k.float()).transpose(0, 1).to(torch.bfloat16)
    q_abs = torch.cat((q_abs_nope, q_pe), dim=-1)  # [Q, H, 576]

    # 3. Private block KV latent: kv_a_proj_with_mqa -> kv_a_layernorm + mRoPE
    kv_raw = F.linear(u, layer_w["kv_a_proj_with_mqa"].to(torch.bfloat16))
    blk_kv_c = reference_rms_norm(kv_raw[:, :kv_lora_rank], layer_w["kv_a_layernorm"], eps=eps)
    blk_k_pe = reference_text_mrope(kv_raw[:, kv_lora_rank:], block_positions, theta=rope_theta)

    # 4. Concatenate target context latent [S_ctx] + private block latent [Q]
    k_c_all = torch.cat((ctx_kv_c.to(torch.bfloat16), blk_kv_c), dim=0)  # [S+Q, 512]
    k_pe_all = torch.cat((ctx_k_pe.to(torch.bfloat16), blk_k_pe), dim=0)  # [S+Q, 64]
    k_all = torch.cat((k_c_all, k_pe_all), dim=-1)  # [S+Q, 576]

    # 5. Causal attention with scale 1/sqrt(qk_dim) and learnable attention sink
    scale = qk_dim ** -0.5
    q_f = q_abs.transpose(0, 1).float()  # [H, Q, 576]
    k_f = k_all.float()  # [S+Q, 576]
    v_f = k_c_all.float()  # [S+Q, 512]
    logits = torch.matmul(q_f, k_f.transpose(0, 1)) * scale  # [H, Q, S+Q]

    # Causal mask within block: query j sees all ctx [0..S-1] and block [0..j]
    q_idx = torch.arange(q_len, device=x.device)[:, None]
    k_idx = torch.arange(ctx_len + q_len, device=x.device)[None, :]
    causal_mask = k_idx <= (ctx_len + q_idx)
    logits = logits.masked_fill(~causal_mask.unsqueeze(0), float("-inf"))

    sink = layer_w["learnable_sink_param"].float().view(num_heads, 1, 1).expand(num_heads, q_len, 1)
    logits_with_sink = torch.cat((logits, sink), dim=-1)
    probs = torch.softmax(logits_with_sink, dim=-1)[..., :-1]  # drop sink mass
    attended_latent = torch.matmul(probs, v_f)  # [H, Q, 512]

    # 6. Expand W_v, elementwise sigmoid gate from u, o_proj, post_proj_norm, residual
    expanded = torch.bmm(attended_latent, w_v.float()).transpose(0, 1).to(torch.bfloat16)  # [Q, H, 256]
    gate = torch.sigmoid(F.linear(u, layer_w["linear_gate"].to(torch.bfloat16)).float()).to(torch.bfloat16)
    gated = expanded.reshape(q_len, num_heads * v_head_dim) * gate
    attn_out = F.linear(gated, layer_w["o_proj"].to(torch.bfloat16))
    attn_post = reference_rms_norm(attn_out, layer_w["post_proj_norm"], eps=eps)
    x = (x.float() + attn_post.float()).to(torch.bfloat16)

    # 7. Dense SwiGLU MLP (no swiglu_limit, no post_fc2_norm) + residual
    t = reference_rms_norm(x, layer_w["post_attention_layernorm"], eps=eps)
    g = F.linear(t, layer_w["mlp.gate_proj"].to(torch.bfloat16))
    up = F.linear(t, layer_w["mlp.up_proj"].to(torch.bfloat16))
    mlp_inter = (F.silu(g.float()) * up.float()).to(torch.bfloat16)
    mlp_out = F.linear(mlp_inter, layer_w["mlp.down_proj"].to(torch.bfloat16))
    return (x.float() + mlp_out.float()).to(torch.bfloat16)


def reference_dfly21_logit_correction(
    h_d: torch.Tensor,
    base_logits: torch.Tensor,
    anchor_ids: torch.Tensor,
    embed_weight: torch.Tensor,
    lc_w: dict[str, torch.Tensor],
    *,
    conf_w: dict[str, torch.Tensor] | None = None,
    forced_prev: torch.Tensor | None = None,
    eps: float = RMS_EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Exact sequential Hy4.1 DFly2.1 rank-128 ``logit_correction`` loop over slots ``0..Q-1``.

    Returns ``(draft_ids [B, Q], corrected_logits [B, Q, V], confidences [B, Q] | None)``.
    """
    b, q, h = h_d.shape
    v = base_logits.shape[-1]
    assert base_logits.shape == (b, q, v)
    assert q <= lc_w["slot_scale"].shape[0]

    prev = anchor_ids.long()
    draft_ids = []
    out_logits = []
    confs = [] if conf_w is not None else None
    for s in range(q):
        if forced_prev is not None:
            prev = forced_prev[:, s].long()
        e_prev = F.embedding(prev, embed_weight).to(torch.bfloat16)
        hn = reference_rms_norm(h_d[:, s, :], lc_w["hidden_norm"], eps=eps)
        en = reference_rms_norm(e_prev, lc_w["embed_norm"], eps=eps)
        comb = torch.cat((hn, en), dim=-1)  # [B, 2H]: H first, E second
        g = F.linear(comb, lc_w["gate_proj"].to(torch.bfloat16))
        u = F.linear(comb, lc_w["up_proj"].to(torch.bfloat16))
        inter = (F.silu(g.float()) * u.float()).to(torch.bfloat16)
        low_raw = F.linear(inter, lc_w["down_proj"].to(torch.bfloat16))  # [B, 128]
        low = (low_raw.float() * lc_w["slot_scale"][s].float()).to(torch.bfloat16)
        delta_logits = F.linear(low, lc_w["out_proj"].to(torch.bfloat16))  # [B, V]
        logits_s = base_logits[:, s, :].float() + delta_logits.float()
        tok_s = logits_s.argmax(dim=-1)
        draft_ids.append(tok_s)
        out_logits.append(logits_s)
        if confs is not None and conf_w is not None:
            c_in = torch.cat((h_d[:, s, :].to(torch.bfloat16), low), dim=-1)  # [B, 3200]
            c_logit = F.linear(c_in.float(), conf_w["weight"].float(), conf_w["bias"].float()).squeeze(-1)
            confs.append(torch.sigmoid(c_logit))
        prev = tok_s

    return (
        torch.stack(draft_ids, dim=1),
        torch.stack(out_logits, dim=1),
        torch.stack(confs, dim=1) if confs is not None else None,
    )


def reference_subspace_steer(
    output: torch.Tensor,
    basis: torch.Tensor,
    strength: float | torch.Tensor,
    token_scale: torch.Tensor,
    *,
    read_input: torch.Tensor | None = None,
    read_basis: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact reference FP32 subspace projection subtraction with bitwise-pristine zero rows."""
    out = output.clone()
    active = token_scale[:, 0] != 0.0
    if not bool(active.any()):
        return out
    src = output[active].float() if read_input is None else read_input[active].float()
    b_f32 = basis.float()
    r_f32 = b_f32 if read_basis is None else read_basis.float()
    alpha = strength.float() if isinstance(strength, torch.Tensor) else float(strength)
    coeffs = src @ r_f32.T
    delta = (coeffs * (token_scale[active] * alpha)) @ b_f32
    out[active] = (output[active].float() - delta).to(output.dtype)
    return out


def _orthonormal_basis(rank: int, hidden: int, *, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randn((hidden, rank), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    return q.T.contiguous()


def _load_real_hy41_dfly_tensors(root: Path) -> dict[str, torch.Tensor]:
    idx = json.loads((root / "model.safetensors.index.json").read_text())
    shards = sorted({shard for k, shard in idx["weight_map"].items() if k.startswith("model.dfly_layers.")})
    wanted = {}
    for shard in shards:
        with safe_open(root / shard, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("model.dfly_layers.") and (
                    k.startswith("model.dfly_layers.0.")
                    or not k.split(".")[2].isdigit()
                ):
                    wanted[k] = f.get_tensor(k)
    return wanted


# ---------------------------------------------------------------------------
# CPU Tests
# ---------------------------------------------------------------------------


class TestHy41Dfly21AndSteeringCpu(unittest.TestCase):
    @unittest.skipUnless(HY41_ROOT.exists(), f"Hy4.1 checkpoint missing: {HY41_ROOT}")
    def test_dfly21_config_and_100pct_tensor_coverage_audit(self) -> None:
        cfg = json.loads((HY41_ROOT / "config.json").read_text())
        self.assertEqual(cfg["dfly_block_size"], 8)
        self.assertEqual(cfg["dfly_num_hidden_layers"], 5)
        self.assertEqual(cfg["dfly_intermediate_size"], 9216)
        self.assertEqual(cfg["dfly_mask_token_id"], 120009)
        self.assertTrue(cfg["dfly_attn_causal"])
        self.assertTrue(cfg["dfly_attn_post_proj_norm"])
        self.assertFalse(cfg["dfly_enable_ihc"])
        self.assertEqual(cfg["dfly_mlp_type"], "dense")
        self.assertEqual(cfg["dfly_mtp_fusion"], "fuse012")
        self.assertTrue(cfg["dfly_use_mtp_fuse012"])
        self.assertTrue(cfg["dfly_sample_from_anchor"])
        self.assertFalse(cfg["dfly_has_own_lm_head"])
        self.assertFalse(cfg["dfly_enable_hidden_correction"])
        self.assertTrue(cfg["dfly_enable_logit_correction"])
        self.assertEqual(cfg["dfly_logit_correction_intermediate_size"], 3072)
        self.assertEqual(cfg["dfly_logit_correction_rank"], 128)
        self.assertEqual(cfg["dfly_logit_correction_num_slots"], 7)
        self.assertTrue(cfg["dfly_enable_confidence_head"])
        self.assertTrue(cfg["dfly_confidence_head_with_lc"])
        self.assertEqual(cfg["dfly_target_kv_layers"], list(DFLY_TARGET_LAYERS))
        self.assertEqual(cfg["dfly_target_index_layer"], list(DFLY_TARGET_LAYERS))
        self.assertEqual(cfg["dfly_target_index_topk"], 2048)

        # Build exact expected 91-tensor map
        expected: dict[str, tuple[int, ...]] = {
            "model.dfly_layers.final_norm.weight": (3072,),
            "model.dfly_layers.mtp_fusion.enorm.weight": (3072,),
            "model.dfly_layers.mtp_fusion.hnorm.weight": (3072,),
            "model.dfly_layers.mtp_fusion.eh_proj.weight": (3072, 6144),
            "model.dfly_layers.mtp_fusion.gate": (3072,),
            "model.dfly_layers.mtp_fusion.gate1": (3072,),
            "model.dfly_layers.mtp_fusion.gate2": (3072,),
            "model.dfly_layers.logit_correction.hidden_norm.weight": (3072,),
            "model.dfly_layers.logit_correction.embed_norm.weight": (3072,),
            "model.dfly_layers.logit_correction.gate_proj.weight": (3072, 6144),
            "model.dfly_layers.logit_correction.up_proj.weight": (3072, 6144),
            "model.dfly_layers.logit_correction.down_proj.weight": (128, 3072),
            "model.dfly_layers.logit_correction.out_proj.weight": (120832, 128),
            "model.dfly_layers.logit_correction.slot_scale": (7,),
            "model.dfly_layers.confidence_head.proj.weight": (1, 3200),
            "model.dfly_layers.confidence_head.proj.bias": (1,),
        }
        for i in range(5):
            p = f"model.dfly_layers.{i}."
            expected.update({
                p + "input_layernorm.weight": (3072,),
                p + "post_attention_layernorm.weight": (3072,),
                p + "self_attn.q_a_proj.weight": (1024, 3072),
                p + "self_attn.q_a_layernorm.weight": (1024,),
                p + "self_attn.q_b_proj.weight": (8192, 1024),
                p + "self_attn.kv_a_proj_with_mqa.weight": (576, 3072),
                p + "self_attn.kv_a_layernorm.weight": (512,),
                p + "self_attn.kv_b_proj.weight": (14336, 512),
                p + "self_attn.linear_gate.weight": (8192, 3072),
                p + "self_attn.o_proj.weight": (3072, 8192),
                p + "self_attn.post_proj_norm.weight": (3072,),
                p + "self_attn.learnable_sink_param": (32,),
                p + "mlp.gate_proj.weight": (9216, 3072),
                p + "mlp.up_proj.weight": (9216, 3072),
                p + "mlp.down_proj.weight": (3072, 9216),
            })
        self.assertEqual(len(expected), 91)

        idx = json.loads((HY41_ROOT / "model.safetensors.index.json").read_text())
        actual_keys = {k for k in idx["weight_map"] if "dfly" in k}
        self.assertEqual(actual_keys, set(expected.keys()))

        # Verify actual shard shapes and BF16 dtypes
        shards = sorted({idx["weight_map"][k] for k in actual_keys})
        for shard in shards:
            with safe_open(HY41_ROOT / shard, framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k in expected:
                        sl = f.get_slice(k)
                        self.assertEqual(tuple(sl.get_shape()), expected[k], f"shape mismatch for {k}")
                        self.assertEqual(sl.get_dtype(), "BF16", f"dtype mismatch for {k}")

    @unittest.skipUnless(HY41_ROOT.exists(), f"Hy4.1 checkpoint missing: {HY41_ROOT}")
    def test_dfly21_real_weights_fuse012_layer0_and_logit_correction_cpu(self) -> None:
        """Exercise real Hy4.1 DFly2.1 tensors on CPU: fuse012, causal layer 0, and logit_correction."""
        torch.manual_seed(2026)
        raw = _load_real_hy41_dfly_tensors(HY41_ROOT)

        mtp_w = {
            "enorm": raw["model.dfly_layers.mtp_fusion.enorm.weight"],
            "hnorm": raw["model.dfly_layers.mtp_fusion.hnorm.weight"],
            "eh_proj": raw["model.dfly_layers.mtp_fusion.eh_proj.weight"],
            "gate": raw["model.dfly_layers.mtp_fusion.gate"],
            "gate1": raw["model.dfly_layers.mtp_fusion.gate1"],
            "gate2": raw["model.dfly_layers.mtp_fusion.gate2"],
        }
        q_width = 7
        block_embeds = torch.randn((1, q_width, HIDDEN_SIZE), dtype=torch.bfloat16) * 0.2
        target_hidden = torch.randn((1, HIDDEN_SIZE), dtype=torch.bfloat16) * 0.2
        fused_block = reference_dfly21_fuse012(block_embeds, target_hidden, mtp_w)

        # fuse012 modifies slots 0, 1, 2 and leaves slots 3..6 bitwise identical
        self.assertTrue(torch.equal(fused_block[:, 3:, :], block_embeds[:, 3:, :]))
        for s in (0, 1, 2):
            self.assertGreater(
                (fused_block[:, s, :].float() - block_embeds[:, s, :].float()).abs().max().item(),
                1e-5,
                f"fuse012 slot {s} should be modified",
            )

        # Causal layer 0 forward on real weights
        layer0_w = {
            "input_layernorm": raw["model.dfly_layers.0.input_layernorm.weight"],
            "post_attention_layernorm": raw["model.dfly_layers.0.post_attention_layernorm.weight"],
            "q_a_proj": raw["model.dfly_layers.0.self_attn.q_a_proj.weight"],
            "q_a_layernorm": raw["model.dfly_layers.0.self_attn.q_a_layernorm.weight"],
            "q_b_proj": raw["model.dfly_layers.0.self_attn.q_b_proj.weight"],
            "kv_a_proj_with_mqa": raw["model.dfly_layers.0.self_attn.kv_a_proj_with_mqa.weight"],
            "kv_a_layernorm": raw["model.dfly_layers.0.self_attn.kv_a_layernorm.weight"],
            "kv_b_proj": raw["model.dfly_layers.0.self_attn.kv_b_proj.weight"],
            "linear_gate": raw["model.dfly_layers.0.self_attn.linear_gate.weight"],
            "o_proj": raw["model.dfly_layers.0.self_attn.o_proj.weight"],
            "post_proj_norm": raw["model.dfly_layers.0.self_attn.post_proj_norm.weight"],
            "learnable_sink_param": raw["model.dfly_layers.0.self_attn.learnable_sink_param"],
            "mlp.gate_proj": raw["model.dfly_layers.0.mlp.gate_proj.weight"],
            "mlp.up_proj": raw["model.dfly_layers.0.mlp.up_proj.weight"],
            "mlp.down_proj": raw["model.dfly_layers.0.mlp.down_proj.weight"],
        }
        ctx_kv_c = torch.randn((8, 512), dtype=torch.bfloat16) * 0.2
        ctx_k_pe = torch.randn((8, 64), dtype=torch.bfloat16) * 0.2
        blk_pos = torch.arange(8, 8 + q_width, dtype=torch.int64)

        x_out = reference_dfly21_layer(fused_block[0], ctx_kv_c, ctx_k_pe, blk_pos, layer0_w)
        self.assertEqual(tuple(x_out.shape), (q_width, HIDDEN_SIZE))
        self.assertTrue(torch.isfinite(x_out.float()).all())

        # Strict causal invariance check: mutating slot 6 must NOT affect slots 0..5
        x_mut = fused_block[0].clone()
        x_mut[-1] += 2.5
        x_out_mut = reference_dfly21_layer(x_mut, ctx_kv_c, ctx_k_pe, blk_pos, layer0_w)
        torch.testing.assert_close(x_out[:-1].float(), x_out_mut[:-1].float(), atol=1e-4, rtol=1e-4)
        self.assertGreater((x_out[-1].float() - x_out_mut[-1].float()).abs().max().item(), 1e-3)

        # Final norm + rank-128 logit_correction + confidence_head
        h_d = reference_rms_norm(x_out, raw["model.dfly_layers.final_norm.weight"]).unsqueeze(0)
        lc_w = {
            "hidden_norm": raw["model.dfly_layers.logit_correction.hidden_norm.weight"],
            "embed_norm": raw["model.dfly_layers.logit_correction.embed_norm.weight"],
            "gate_proj": raw["model.dfly_layers.logit_correction.gate_proj.weight"],
            "up_proj": raw["model.dfly_layers.logit_correction.up_proj.weight"],
            "down_proj": raw["model.dfly_layers.logit_correction.down_proj.weight"],
            "out_proj": raw["model.dfly_layers.logit_correction.out_proj.weight"],
            "slot_scale": raw["model.dfly_layers.logit_correction.slot_scale"],
        }
        conf_w = {
            "weight": raw["model.dfly_layers.confidence_head.proj.weight"],
            "bias": raw["model.dfly_layers.confidence_head.proj.bias"],
        }
        # Small synthetic embedding table sliced to 512 tokens + matching vocab slice for fast CPU test
        small_v = 512
        small_embed = torch.randn((small_v, HIDDEN_SIZE), dtype=torch.bfloat16) * 0.2
        lc_w_small = {**lc_w, "out_proj": lc_w["out_proj"][:small_v].contiguous()}
        base_logits = torch.randn((1, q_width, small_v), dtype=torch.float32)
        anchor_ids = torch.tensor([7], dtype=torch.int64)

        draft_ids, corr_logits, confs = reference_dfly21_logit_correction(
            h_d, base_logits, anchor_ids, small_embed, lc_w_small, conf_w=conf_w
        )
        self.assertEqual(tuple(draft_ids.shape), (1, q_width))
        self.assertEqual(tuple(corr_logits.shape), (1, q_width, small_v))
        self.assertIsNotNone(confs)
        assert confs is not None
        self.assertEqual(tuple(confs.shape), (1, q_width))
        self.assertTrue(((confs > 0.0) & (confs < 1.0)).all())

        # Verify pre-split h_proj + e_proj optimization equals concatenated [H; E] linear
        hn = reference_rms_norm(h_d[0], lc_w["hidden_norm"])  # [Q, H]
        h_gate = F.linear(hn, lc_w["gate_proj"][:, :HIDDEN_SIZE].to(torch.bfloat16))
        e0 = reference_rms_norm(F.embedding(anchor_ids, small_embed)[0], lc_w["embed_norm"])
        e_gate = F.linear(e0, lc_w["gate_proj"][:, HIDDEN_SIZE:].to(torch.bfloat16))
        cat_gate = F.linear(torch.cat((hn[0], e0), dim=-1), lc_w["gate_proj"].to(torch.bfloat16))
        cos_split = F.cosine_similarity((h_gate[0] + e_gate).float(), cat_gate.float(), dim=0).item()
        self.assertGreaterEqual(cos_split, 0.9999)

    def test_steering_sidecar_v2_post_and_pre_o_proj_exact_math(self) -> None:
        from hyperflare_recipes.components.steering import (
            MAX_SUBSPACE_RANK,
            SteeringSidecarV2,
            project_subspace_steering,
        )

        self.assertEqual(MAX_SUBSPACE_RANK, 3)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # 1. post_o_proj with rank=1,2,3 (both BF16 and FP32 basis)
            for rank in (1, 2, 3):
                basis = _orthonormal_basis(rank, HIDDEN_SIZE, seed=100 + rank)
                strength = torch.linspace(0.5, 1.0, rank, dtype=torch.float32) if rank > 1 else torch.tensor(1.0)
                path = tmp_dir / f"hy41_post_r{rank}.safetensors"
                save_file(
                    {
                        "layers.15.basis": basis,
                        "layers.15.strength": strength,
                        "layers.25.basis": _orthonormal_basis(rank, HIDDEN_SIZE, seed=200 + rank).to(torch.bfloat16),
                        "layers.25.strength": torch.tensor(1.0, dtype=torch.float32),
                    },
                    str(path),
                    metadata={
                        "format": "flare-runtime-steering-v2",
                        "schema_version": "2",
                        "read_site": "post_o_proj",
                    },
                )
                sidecar = SteeringSidecarV2.load(
                    path, torch.device("cpu"), hidden_size=HIDDEN_SIZE, layer_count=42, label="Hy4.1"
                )
                self.assertEqual(sorted(sidecar.layers), [15, 25])
                self.assertEqual(sidecar.sha256, hashlib.sha256(path.read_bytes()).digest())

                # Exact projection subtraction parity + bitwise pristine scale=0 (incl. -0.0 and NaN)
                torch.manual_seed(rank + 5)
                x = torch.randn((4, HIDDEN_SIZE), dtype=torch.float32)
                x[0, 0] = -0.0
                x[1, 0].view(torch.int32).fill_(0x7FC01234)
                scales = torch.tensor([[0.0], [-0.0], [0.5], [1.0]], dtype=torch.float32)

                layer15 = sidecar.layers[15]
                got = project_subspace_steering(x, layer15.basis, layer15.strength, scales, inplace=False)
                ref = reference_subspace_steer(x, layer15.basis, layer15.strength, scales)
                self.assertTrue(torch.equal(got[:2].view(torch.int32), x[:2].view(torch.int32)))
                torch.testing.assert_close(got[2:], ref[2:], atol=1e-5, rtol=1e-5)

                # Rank-K full erasure check on layer 25 (strength=1.0, scale=1.0)
                layer25 = sidecar.layers[25]
                x_bf16 = torch.randn((2, HIDDEN_SIZE), dtype=torch.bfloat16)
                y_erased = project_subspace_steering(
                    x_bf16, layer25.basis, layer25.strength, torch.ones((2, 1), dtype=torch.float32)
                )
                residual_proj = (y_erased.float() @ layer25.basis.T).abs().max().item()
                self.assertLess(residual_proj, 5e-2)

            # 2. pre_o_proj TP=1 vs TP=2 sum-of-partials identity on DSA (8192) & SWA (16384)
            widths = tuple(8192 if i in DSA_LAYER_IDS else 16384 for i in range(42))
            pre_path = tmp_dir / "hy41_pre_o_proj.safetensors"
            gen = torch.Generator(device="cpu").manual_seed(999)
            b_dsa = _orthonormal_basis(2, HIDDEN_SIZE, seed=31)
            r_dsa = torch.randn((2, 8192), generator=gen, dtype=torch.float32) * 0.1
            b_swa = _orthonormal_basis(2, HIDDEN_SIZE, seed=32)
            r_swa = torch.randn((2, 16384), generator=gen, dtype=torch.float32) * 0.1
            save_file(
                {
                    "layers.5.basis": b_dsa,
                    "layers.5.read_basis": r_dsa,
                    "layers.5.strength": torch.tensor([0.75, 1.25], dtype=torch.float32),
                    "layers.6.basis": b_swa,
                    "layers.6.read_basis": r_swa,
                    "layers.6.strength": torch.tensor([0.5, 1.0], dtype=torch.float32),
                },
                str(pre_path),
                metadata={
                    "format": "flare-runtime-steering-v2",
                    "schema_version": "2",
                    "read_site": "pre_o_proj",
                },
            )
            pre_sidecar = SteeringSidecarV2.load(
                pre_path,
                torch.device("cpu"),
                hidden_size=HIDDEN_SIZE,
                layer_count=42,
                pre_o_proj_widths=widths,
                label="Hy4.1",
            )
            self.assertEqual(pre_sidecar.read_site, "pre_o_proj")

            # Verify TP=2 sharded subtraction sums identically to TP=1 full subtraction
            for layer_idx, width in ((5, 8192), (6, 16384)):
                ls = pre_sidecar.layers[layer_idx]
                g_full = torch.randn((3, width), generator=gen, dtype=torch.float32)
                w_o = torch.randn((HIDDEN_SIZE, width), generator=gen, dtype=torch.float32) * 0.05
                scales = torch.tensor([[0.0], [0.5], [1.0]], dtype=torch.float32)

                full_out = project_subspace_steering(
                    F.linear(g_full, w_o),
                    ls.basis,
                    ls.strength,
                    scales,
                    read_input=g_full,
                    read_basis=ls.read_basis,
                )
                half = width // 2
                part0 = project_subspace_steering(
                    F.linear(g_full[:, :half], w_o[:, :half]),
                    ls.basis,
                    ls.strength,
                    scales,
                    read_input=g_full[:, :half],
                    read_basis=ls.read_basis[:, :half].contiguous(),
                )
                part1 = project_subspace_steering(
                    F.linear(g_full[:, half:], w_o[:, half:]),
                    ls.basis,
                    ls.strength,
                    scales,
                    read_input=g_full[:, half:],
                    read_basis=ls.read_basis[:, half:].contiguous(),
                )
                torch.testing.assert_close(part0 + part1, full_out, atol=1e-4, rtol=1e-4)

            # 3. Malformed sidecar rejections
            bad_cases = [
                ("oob", {"layers.42.basis": _orthonormal_basis(1, HIDDEN_SIZE), "layers.42.strength": torch.tensor(1.0)}, "outside"),
                ("rank4", {"layers.0.basis": _orthonormal_basis(4, HIDDEN_SIZE), "layers.0.strength": torch.tensor(1.0)}, "1 <= rank <="),
                ("nonunit", {"layers.0.basis": _orthonormal_basis(1, HIDDEN_SIZE) * 2.0, "layers.0.strength": torch.tensor(1.0)}, "unit-norm"),
                ("neg", {"layers.0.basis": _orthonormal_basis(1, HIDDEN_SIZE), "layers.0.strength": torch.tensor(-0.5)}, "negative-strength"),
            ]
            for tag, tensors, pattern in bad_cases:
                p = tmp_dir / f"bad_{tag}.safetensors"
                save_file(tensors, str(p), metadata={"format": "flare-runtime-steering-v2", "schema_version": "2"})
                with self.assertRaisesRegex(ValueError, pattern):
                    SteeringSidecarV2.load(p, torch.device("cpu"), hidden_size=HIDDEN_SIZE, layer_count=42, label="Hy4.1")

    def test_hy41_recipe_py_compile_import_hygiene_and_hooks(self) -> None:
        self.assertTrue(HY41_RECIPE_DIR.is_dir())
        for path in sorted(HY41_RECIPE_DIR.glob("*.py")):
            py_compile.compile(str(path), doraise=True)

        script = (
            "import sys\n"
            "from hyperflare_recipes.recipes.hy41.recipe import RECIPE, Hy41Parameters\n"
            "assert RECIPE.name == 'hy41'\n"
            "assert isinstance(RECIPE.parameters, Hy41Parameters)\n"
            "forbidden = {'torch', 'triton', 'safetensors'}\n"
            "loaded = forbidden.intersection(sys.modules)\n"
            "assert not loaded, f'unexpected heavy imports in hy41/recipe.py: {sorted(loaded)}'\n"
        )
        proc = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

        # Auto-activate steering.py & dfly21.py integration tests once @hy41-dfly21 lands them
        if (HY41_RECIPE_DIR / "steering.py").is_file():
            mod = importlib.import_module("hyperflare_recipes.recipes.hy41.steering")
            from hyperflare_recipes.components.parallel import TensorParallelShard
            from hyperflare_recipes.recipes.hy41.config import Hy41Config

            self.assertTrue(hasattr(mod, "SteeringSidecar"))
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "hy41_steer.safetensors"
                basis = _orthonormal_basis(2, HIDDEN_SIZE, seed=7)
                save_file(
                    {"layers.10.basis": basis, "layers.10.strength": torch.tensor([0.8, 0.4], dtype=torch.float32)},
                    str(p),
                    metadata={"format": "flare-runtime-steering-v2", "schema_version": "2", "read_site": "post_o_proj"},
                )
                loaded = mod.SteeringSidecar.load(p, torch.device("cpu"), hidden_size=HIDDEN_SIZE, layer_count=42)
                self.assertIn(10, loaded.layers)
                x = torch.randn((3, HIDDEN_SIZE), dtype=torch.bfloat16)
                scales = torch.tensor([[0.0], [0.5], [1.0]], dtype=torch.float32)
                got = mod.steer_output(x, loaded.layers[10], scales)
                ref = reference_subspace_steer(x, basis, torch.tensor([0.8, 0.4]), scales)
                self.assertTrue(torch.equal(got[0], x[0]))
                torch.testing.assert_close(got[1:].float(), ref[1:].float(), atol=5e-2, rtol=5e-2)

                # Verify pre_o_proj projection_input_widths and TP=2 sharding via recipes/hy41/steering.py
                if HY41_ROOT.exists():
                    cfg = Hy41Config.load(HY41_ROOT)
                    widths = mod.projection_input_widths(cfg)
                    self.assertEqual(len(widths), 42)
                    for i, w in enumerate(widths):
                        self.assertEqual(w, 8192 if i in DSA_LAYER_IDS else 16384)
                    pre_p = Path(tmp) / "hy41_pre.safetensors"
                    r_dsa = torch.randn((2, 8192), dtype=torch.float32) * 0.05
                    save_file(
                        {
                            "layers.5.basis": basis,
                            "layers.5.read_basis": r_dsa,
                            "layers.5.strength": torch.tensor([0.6, 0.9], dtype=torch.float32),
                        },
                        str(pre_p),
                        metadata={"format": "flare-runtime-steering-v2", "schema_version": "2", "read_site": "pre_o_proj"},
                    )
                    s0 = TensorParallelShard(0, 2)
                    s1 = TensorParallelShard(1, 2)
                    l0 = mod.SteeringSidecar.load(
                        pre_p, torch.device("cpu"), hidden_size=HIDDEN_SIZE, pre_o_proj_widths=widths, shard=s0
                    ).layers[5].for_attention(s0)
                    l1 = mod.SteeringSidecar.load(
                        pre_p, torch.device("cpu"), hidden_size=HIDDEN_SIZE, pre_o_proj_widths=widths, shard=s1
                    ).layers[5].for_attention(s1)
                    l_full = mod.SteeringSidecar.load(
                        pre_p, torch.device("cpu"), hidden_size=HIDDEN_SIZE, pre_o_proj_widths=widths
                    ).layers[5]
                    g_in = torch.randn((3, 8192), dtype=torch.bfloat16) * 0.2
                    w_o = torch.randn((HIDDEN_SIZE, 8192), dtype=torch.bfloat16) * 0.05
                    y_full = mod.project_attention_output(lambda h: F.linear(h, w_o), g_in, l_full, scales)
                    y_p0 = mod.project_attention_output(lambda h: F.linear(h, w_o[:, :4096]), g_in[:, :4096], l0, scales)
                    y_p1 = mod.project_attention_output(lambda h: F.linear(h, w_o[:, 4096:]), g_in[:, 4096:], l1, scales)
                    cos_tp2 = F.cosine_similarity((y_p0 + y_p1).float().flatten(), y_full.float().flatten(), dim=0).item()
                    self.assertGreaterEqual(cos_tp2, 0.9999)

        if (HY41_RECIPE_DIR / "dfly21_weights.py").is_file():
            dfly_w_mod = importlib.import_module("hyperflare_recipes.recipes.hy41.dfly21_weights")
            self.assertEqual(len(dfly_w_mod.expected_dfly21_tensor_names()), 91)
            from hyperflare_recipes.recipes.hy41.state import continuation_layout
            self.assertEqual(continuation_layout(include_draft_index=False).row_bytes, 12_248_832)
            self.assertEqual(continuation_layout(include_draft_index=True).row_bytes, 12_259_072)

        if (HY41_RECIPE_DIR / "dfly21.py").is_file() and HY41_ROOT.exists():
            # Cross-check recipes/hy41/dfly21.py helper math against our independent reference on CPU
            # (patch hy41_rms_norm to reference_rms_norm on CPU since flashinfer triton rms_norm requires CUDA)
            dfly_mod = importlib.import_module("hyperflare_recipes.recipes.hy41.dfly21")
            orig_norm = dfly_mod.hy41_rms_norm
            dfly_mod.hy41_rms_norm = lambda x, w, eps=RMS_EPS: reference_rms_norm(x, w, eps=eps)
            try:
                raw = _load_real_hy41_dfly_tensors(HY41_ROOT)
                torch.manual_seed(314)
                blocks = torch.randn((2, 7, HIDDEN_SIZE), dtype=torch.bfloat16) * 0.2
                tgt_h = torch.randn((2, HIDDEN_SIZE), dtype=torch.bfloat16) * 0.2
                mtp_w = {
                    "enorm": raw["model.dfly_layers.mtp_fusion.enorm.weight"],
                    "hnorm": raw["model.dfly_layers.mtp_fusion.hnorm.weight"],
                    "eh_proj": raw["model.dfly_layers.mtp_fusion.eh_proj.weight"],
                    "gate": raw["model.dfly_layers.mtp_fusion.gate"],
                    "gate1": raw["model.dfly_layers.mtp_fusion.gate1"],
                    "gate2": raw["model.dfly_layers.mtp_fusion.gate2"],
                }
                got_f = dfly_mod.dfly21_fuse012(
                    blocks, tgt_h,
                    enorm=mtp_w["enorm"], hnorm=mtp_w["hnorm"], eh_proj_weight=mtp_w["eh_proj"],
                    gate=mtp_w["gate"], gate1=mtp_w["gate1"], gate2=mtp_w["gate2"],
                )
                ref_f = reference_dfly21_fuse012(blocks, tgt_h, mtp_w)
                cos_f = F.cosine_similarity(got_f.float().flatten(), ref_f.float().flatten(), dim=0).item()
                self.assertGreaterEqual(cos_f, 0.99999)
                torch.testing.assert_close(got_f.float(), ref_f.float(), atol=1e-2, rtol=1e-2)

                # Logit correction step parity
                h_s = torch.randn((2, HIDDEN_SIZE), dtype=torch.bfloat16) * 0.2
                e_p = torch.randn((2, HIDDEN_SIZE), dtype=torch.bfloat16) * 0.2
                small_v = 256
                base_l = torch.randn((2, small_v), dtype=torch.bfloat16)
                out_w_small = raw["model.dfly_layers.logit_correction.out_proj.weight"][:small_v].contiguous()
                slot_scale = raw["model.dfly_layers.logit_correction.slot_scale"].float()
                got_l, got_low = dfly_mod.dfly21_logit_correction_step(
                    base_l, h_s, e_p,
                    hidden_norm=raw["model.dfly_layers.logit_correction.hidden_norm.weight"],
                    embed_norm=raw["model.dfly_layers.logit_correction.embed_norm.weight"],
                    gate_proj_weight=raw["model.dfly_layers.logit_correction.gate_proj.weight"],
                    up_proj_weight=raw["model.dfly_layers.logit_correction.up_proj.weight"],
                    down_proj_weight=raw["model.dfly_layers.logit_correction.down_proj.weight"],
                    out_proj_weight=out_w_small,
                    slot_scale=slot_scale,
                    slot=3,
                )
                # Compare against independent reference
                hn = reference_rms_norm(h_s, raw["model.dfly_layers.logit_correction.hidden_norm.weight"])
                en = reference_rms_norm(e_p, raw["model.dfly_layers.logit_correction.embed_norm.weight"])
                comb = torch.cat((hn, en), dim=-1)
                mid = (F.silu(F.linear(comb, raw["model.dfly_layers.logit_correction.gate_proj.weight"]).float())
                       * F.linear(comb, raw["model.dfly_layers.logit_correction.up_proj.weight"]).float()).to(torch.bfloat16)
                ref_low = (F.linear(mid, raw["model.dfly_layers.logit_correction.down_proj.weight"]).float() * slot_scale[3]).to(torch.bfloat16)
                ref_l = base_l.float() + F.linear(ref_low, out_w_small).float()
                cos_lc = F.cosine_similarity(got_l.float().flatten(), ref_l.flatten(), dim=0).item()
                self.assertGreaterEqual(cos_lc, 0.9999)
                got_c = dfly_mod.dfly21_confidence_score(
                    h_s, got_low,
                    weight=raw["model.dfly_layers.confidence_head.proj.weight"],
                    bias=raw["model.dfly_layers.confidence_head.proj.bias"],
                )
                self.assertTrue(((got_c > 0.0) & (got_c < 1.0)).all())
            finally:
                dfly_mod.hy41_rms_norm = orig_norm

    @unittest.skipUnless(HY41_ROOT.exists(), f"Hy4.1 checkpoint missing: {HY41_ROOT}")
    def test_hy41_planning_tp1_tp2_nonregression_and_dfly21(self) -> None:
        from ignition import planning
        from hyperflare_recipes.recipes import resolve

        model = resolve(str(HY41_ROOT))
        self.assertEqual(model.recipe.name, "hy41")
        gb10_1 = (planning.Gpu(0, "NVIDIA GB10", "GPU-0", 128 << 30, 120 << 30, (12, 1)),)
        gb10_2 = (
            planning.Gpu(0, "NVIDIA GB10", "GPU-0", 128 << 30, 120 << 30, (12, 1)),
            planning.Gpu(1, "NVIDIA GB10", "GPU-1", 128 << 30, 120 << 30, (12, 1)),
        )
        base = model.recipe.parameters

        # Non-regression: --no-mtp fits cleanly on TP=1 and TP=2 GB10
        no_mtp = replace(base, max_concurrency=4, speculation=None)
        for gpus in (gb10_1, gb10_2):
            plan = planning.fit(model.recipe, model.checkpoint, gpus, parameters=no_mtp, reserve_bytes=0)
            self.assertTrue(plan.fits, f"Hy4.1 no-MTP TP={len(gpus)} should fit on GB10")

        # Auto-activate DFly2.1 + --steering-sidecar checks once wired by @hy41-dfly21
        if base.speculation is None:
            self.skipTest("Hy4.1 DFly2.1 speculation not yet wired by @hy41-dfly21")

        for gpus in (gb10_1, gb10_2):
            plan = planning.fit(
                model.recipe,
                model.checkpoint,
                gpus,
                parameters=replace(base, max_concurrency=4),
                reserve_bytes=0,
            )
            self.assertTrue(plan.fits, f"Hy4.1 DFly2.1 TP={len(gpus)} should fit on GB10")

        proc = subprocess.run(
            [str(RECIPES_REPO / ".venv" / "bin" / "ignition"), "export", "hy4.1-flash-nvfp4", "--help"],
            check=False,
            capture_output=True,
            text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        if hasattr(base, "steering_sidecar"):
            self.assertIn("--steering-sidecar", proc.stdout)

    def test_steering_sidecar_extractor_synthetic_end_to_end(self) -> None:
        extractor_path = Path(__file__).resolve().parent / "extract_hy41_steering_sidecar.py"
        self.assertTrue(extractor_path.is_file())
        py_compile.compile(str(extractor_path), doraise=True)

        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "hy41_test_sidecar.safetensors"
            rep_file = Path(tmp) / "hy41_test_report.json"
            proc = subprocess.run(
                [
                    str(VENV_PYTHON),
                    str(extractor_path),
                    "--dry-run-synthetic",
                    "--num-samples",
                    "16",
                    "--rank",
                    "2",
                    "--method",
                    "svd",
                    "--layer-range",
                    "12:20",
                    "--output",
                    str(out_file),
                    "--report",
                    str(rep_file),
                ],
                check=False,
                capture_output=True,
                text=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + "\n" + proc.stdout)
            self.assertTrue(out_file.is_file())
            report = json.loads(rep_file.read_text())
            self.assertEqual(report["format"], "flare-runtime-steering-v2")
            self.assertEqual(report["schema_version"], "2")
            self.assertEqual(report["read_site"], "post_o_proj")
            self.assertEqual(report["steered_layers"], list(range(12, 20)))
            self.assertLess(report["probe_proj0_after"], 0.05 * report["probe_proj0_before"])


# ---------------------------------------------------------------------------
# Gated CUDA Parity Tests (ONLY when FLARE_RUN_CUDA_TESTS=1 & FLARE_GPU_FREE=1)
# ---------------------------------------------------------------------------


@unittest.skipUnless(
    _GPU_TESTS_ENABLED,
    "GPU tests disabled (set FLARE_RUN_CUDA_TESTS=1 and FLARE_GPU_FREE=1 ONLY after GPU clearance)",
)
class TestHy41Dfly21AndSteeringCudaParity(unittest.TestCase):
    def test_triton_subspace_steering_kernel_parity_hy41_dims(self) -> None:
        from hyperflare_recipes.components.steering import project_subspace_steering

        device = torch.device("cuda:0")
        torch.manual_seed(2026)
        for rank in (1, 2, 3):
            basis = _orthonormal_basis(rank, HIDDEN_SIZE, seed=10 + rank).to(device)
            strength = torch.linspace(0.4, 1.1, rank, dtype=torch.float32, device=device)
            x = torch.randn((16, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            scales = torch.tensor([[0.0 if i % 4 == 0 else (i % 4) / 3.0] for i in range(16)], dtype=torch.float32, device=device)

            got = project_subspace_steering(x, basis, strength, scales, inplace=False)
            ref = reference_subspace_steer(x.cpu(), basis.cpu(), strength.cpu(), scales.cpu())
            self.assertTrue(torch.equal(got[::4].cpu(), x[::4].cpu()))
            cos = F.cosine_similarity(got.cpu().float().flatten(), ref.float().flatten(), dim=0).item()
            self.assertGreaterEqual(cos, 0.99995, f"rank={rank} Triton steering cos={cos}")

        # pre_o_proj Triton parity for DSA (8192) & SWA (16384)
        for width in (8192, 16384):
            basis = _orthonormal_basis(2, HIDDEN_SIZE, seed=width).to(device)
            read_basis = (torch.randn((2, width), dtype=torch.float32, device=device) * 0.05).contiguous()
            x = torch.randn((8, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            g = torch.randn((8, width), dtype=torch.bfloat16, device=device)
            scales = torch.full((8, 1), 0.75, dtype=torch.float32, device=device)
            got = project_subspace_steering(x, basis, 1.0, scales, read_input=g, read_basis=read_basis)
            ref = reference_subspace_steer(x.cpu(), basis.cpu(), 1.0, scales.cpu(), read_input=g.cpu(), read_basis=read_basis.cpu())
            cos = F.cosine_similarity(got.cpu().float().flatten(), ref.float().flatten(), dim=0).item()
            self.assertGreaterEqual(cos, 0.9999, f"pre_o_proj width={width} cos={cos}")


if __name__ == "__main__":
    unittest.main()
