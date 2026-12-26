"""Universal zero-download unit tests for the `horizonkv` package & `hkv` CLI.

Covers:
  1. `HorizonMLACache` (Darwin `F_NOCACHE` NVMe Direct-I/O + B=16 exact Min-Max Box-Bound
     over `[c_KV, k_pe]`): exact fp32 absorbed-MLA parity (`max_err < 2e-2`), planted needles
     + cross-block `[-1..+4]` span retrieval, `host_bytes() < 8 KiB`, `disk_bytes() > 0`,
     deep & shallow `truncate()` rollback, RAM fallback, and `HorizonMLAAttention` wrapping
     both DeepSeek-V2 (`kv_b_proj` including 4-bit `QuantizedLinear`) and DeepSeek-V3
     (`embed_q` / `unembed_out`) layers.
  2. `horizonkv.attach(tiny_gqa_model)` end-to-end chunked prefill + single-token Metal
     FlashDecode + `make_cache()` + `cache_stats()` + `close_cache()` on a tiny synthetic
     MLX GQA model (zero downloads!).
  3. `hkv wrap` environment setup (`PYTHONPATH` + `HKV_BOLT_ON=1`), `hkv tf` command builder,
     `hkv info` CLI smoke test, and `sitecustomize` zero-code bolt-on subprocess verification.
  4. `copy.deepcopy()` of a Qwen4 cache (what `mlx_lm.server` does to continue a stored chat):
     both copies continue independently, on NVMe (APFS clone and plain copy) and in RAM.
"""

from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import horizonkv
from horizonkv import (
    HorizonGQACache,
    HorizonMLACache,
    attach,
    cache_stats,
    close_cache,
    detect_architecture,
    mla_absorbed_attention,
    patch_mla_with_horizonkv,
)
from horizonkv.cli import build_tf_command, build_wrap_env, format_info, main as cli_main
from horizonkv.mla import HorizonMLAAttention


# ---------------------------------------------------------------------------
# Test 1: HorizonMLACache (NVMe Direct-I/O + Box-Bound + Span Retrieval + Truncate)
# ---------------------------------------------------------------------------


def test_horizon_mla_nvme_parity_needles_and_truncate(tmp_path: Path):
    """Exact fp32 absorbed-MLA parity, cross-block [-1..+4] needle span, O(1) host RAM, truncate()."""
    rng = np.random.default_rng(42)
    H = 4
    d_c = 128
    d_pe = 32
    sink = 16
    hot_window = 64
    B = 16
    scale = (d_c + d_pe) ** -0.5

    # Total 240 tokens -> 16 sinks + 160 cold NVMe tokens (10 full B=16 blocks!) + 64 hot tokens
    T_ctx = 240
    c_np = (rng.standard_normal((T_ctx, d_c)) * 0.35).astype(np.float32)
    pe_np = (rng.standard_normal((T_ctx, d_pe)) * 0.35).astype(np.float32)

    # 1a. Pure exact fp32 parity check when all cold tokens fit inside top_tokens (verifies box + int8 + NVMe round-trip!)
    cache_exact = HorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=sink,
        hot_window=hot_window,
        disk_path=tmp_path / "mla_exact",
        box_block_size=B,
        box_top_blocks=32,
        top_tokens=256,
        k_per_query=64,
        refresh_interval=4,
        dtype=mx.bfloat16,
    )
    try:
        # Ingest in chunks to exercise multi-chunk L1_hot -> NVMe L4 spilling
        for s0 in range(0, T_ctx, 48):
            s1 = min(s0 + 48, T_ctx)
            cache_exact.update(mx.array(c_np[s0:s1]), mx.array(pe_np[s0:s1]))

        assert cache_exact.n_tokens() == T_ctx
        assert cache_exact.offset == T_ctx
        assert cache_exact.host_bytes() < 8 * 1024, f"host_bytes too large: {cache_exact.host_bytes()}"
        assert cache_exact.disk_bytes() > 0

        # Single-token query attending over all 240 context + 1 current token
        q_c = mx.array((rng.standard_normal((1, H, 1, d_c)) * 0.5).astype(np.float32))
        q_pe = mx.array((rng.standard_normal((1, H, 1, d_pe)) * 0.5).astype(np.float32))
        c_new = mx.array((rng.standard_normal((1, 1, 1, d_c)) * 0.35).astype(np.float32))
        pe_new = mx.array((rng.standard_normal((1, 1, 1, d_pe)) * 0.35).astype(np.float32))

        out_hkv = cache_exact.update_and_attend(q_c, q_pe, c_new, pe_new, scale=scale)
        mx.eval(out_hkv)

        c_all = mx.concatenate([mx.array(c_np), c_new[0, 0]], axis=0)
        pe_all = mx.concatenate([mx.array(pe_np), pe_new[0, 0]], axis=0)
        out_ref = mla_absorbed_attention(q_c, q_pe, c_all, pe_all, scale=scale, mask=None)
        mx.eval(out_ref)

        max_err = float(mx.max(mx.abs(out_hkv.astype(mx.float32) - out_ref.astype(mx.float32))).item())
        assert max_err < 2e-2, f"MLA NVMe parity max_err={max_err:.5f} >= 2e-2"

        # Verify shallow truncate (inside L1_hot) and deep truncate (rolling back NVMe L4!)
        cache_exact.truncate(220)
        assert cache_exact.n_tokens() == 220
        assert cache_exact.offset == 220

        disk_before_deep = cache_exact.disk_bytes()
        cache_exact.truncate(100)
        assert cache_exact.n_tokens() == 100
        assert cache_exact.offset == 100
        assert cache_exact.disk_bytes() < disk_before_deep
        assert cache_exact.host_bytes() < 8 * 1024

        # Attend after deep rollback and check parity against first 100 tokens!
        out_after_trunc = cache_exact.update_and_attend(q_c, q_pe, c_new, pe_new, scale=scale)
        c_100 = mx.concatenate([mx.array(c_np[:100]), c_new[0, 0]], axis=0)
        pe_100 = mx.concatenate([mx.array(pe_np[:100]), pe_new[0, 0]], axis=0)
        out_ref_100 = mla_absorbed_attention(q_c, q_pe, c_100, pe_100, scale=scale, mask=None)
        mx.eval(out_after_trunc, out_ref_100)
        trunc_err = float(mx.max(mx.abs(out_after_trunc.astype(mx.float32) - out_ref_100.astype(mx.float32))).item())
        assert trunc_err < 2e-2, f"Post-truncate parity err={trunc_err:.5f}"
    finally:
        cache_exact.close()

    # 1b. Large cold haystack (1,024 tokens) with planted needle RIGHT ON a B=16 block boundary
    #     verifying exact box-bound pruning + cross-block [-1..+4] span expansion!
    T_hay = 1024
    c_hay = (rng.standard_normal((T_hay, d_c)) * 0.25).astype(np.float32)
    pe_hay = (rng.standard_normal((T_hay, d_pe)) * 0.25).astype(np.float32)

    # Cold index = global_pos - sink. Put needle key at cold_idx = 16*5 - 1 = 79 (global pos 95: LAST token of block 4!)
    # and distinct high-signal payload values at global pos 96, 97, 98 (block 5 — next NVMe block!).
    needle_pos = sink + 79  # 95 -> last token of cold block 4
    needle_key_c = np.zeros((d_c,), dtype=np.float32)
    needle_key_c[:16] = 2.5
    needle_key_pe = np.zeros((d_pe,), dtype=np.float32)
    needle_key_pe[:8] = 2.5
    c_hay[needle_pos] = needle_key_c
    pe_hay[needle_pos] = needle_key_pe

    # Plant neighbor value signature across the block boundary (global pos 96, 97, 98 = start of block 5!)
    span_sig = np.zeros((d_c,), dtype=np.float32)
    span_sig[32:48] = 3.0
    for off in (1, 2, 3):
        c_hay[needle_pos + off] = 0.2 * needle_key_c + span_sig

    cache_needle = HorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=sink,
        hot_window=hot_window,
        disk_path=tmp_path / "mla_needle",
        box_block_size=B,
        box_top_blocks=4,   # aggressively prune >90% of cold NVMe blocks!
        top_tokens=8,
        k_per_query=4,
        expand_lo=-1,
        expand_hi=4,
        dtype=mx.bfloat16,
    )
    try:
        for s0 in range(0, T_hay, 128):
            cache_needle.update(mx.array(c_hay[s0 : s0 + 128]), mx.array(pe_hay[s0 : s0 + 128]))

        assert cache_needle.host_bytes() < 8 * 1024
        assert cache_needle.disk_bytes() > 0

        # Head 0 queries the needle key; Head 1 queries the cross-block span payload!
        q_c_n = np.zeros((1, H, 1, d_c), dtype=np.float32)
        q_pe_n = np.zeros((1, H, 1, d_pe), dtype=np.float32)
        q_c_n[0, 0, 0] = needle_key_c * 2.0
        q_pe_n[0, 0, 0] = needle_key_pe * 2.0
        # Head 1 weakly aligns with needle key + strongly with span payload (in NEXT block!)
        q_c_n[0, 1, 0] = span_sig * 2.0

        # Query cold store directly to verify cross-block [-1..+4] pulled BOTH needle_pos and needle_pos+1..3!
        paged_c, paged_pe = cache_needle.query_cold(mx.array(q_c_n[0, :1, :, :]), mx.array(q_pe_n[0, :1, :, :]))
        mx.eval(paged_c, paged_pe)
        paged_c_np = np.array(paged_c.astype(mx.float32))
        # Cosine / dot match against both needle_key_c and neighbor span_sig must be high!
        max_needle_sim = float((paged_c_np @ needle_key_c).max())
        max_span_sim = float((paged_c_np @ span_sig).max())
        assert max_needle_sim > 90.0, f"Failed to retrieve planted needle (sim={max_needle_sim:.2f})"
        assert max_span_sim > 120.0, f"Failed cross-block [-1..+4] span expansion (sim={max_span_sim:.2f})"

        # Full update_and_attend parity on the sharp needle head vs exact fp32 over all 1,025 tokens
        c_q = mx.zeros((1, 1, 1, d_c), dtype=mx.float32)
        pe_q = mx.zeros((1, 1, 1, d_pe), dtype=mx.float32)
        out_n = cache_needle.update_and_attend(mx.array(q_c_n), mx.array(q_pe_n), c_q, pe_q, scale=scale)
        out_n_ref = mla_absorbed_attention(
            mx.array(q_c_n),
            mx.array(q_pe_n),
            mx.concatenate([mx.array(c_hay), c_q[0, 0]], axis=0),
            mx.concatenate([mx.array(pe_hay), pe_q[0, 0]], axis=0),
            scale=scale,
        )
        mx.eval(out_n, out_n_ref)
        head0_err = float(mx.max(mx.abs(out_n[0, 0].astype(mx.float32) - out_n_ref[0, 0].astype(mx.float32))).item())
        assert head0_err < 2e-2, f"Needle retrieval head0_err={head0_err:.5f}"
    finally:
        cache_needle.close()


def test_horizon_mla_ram_mode_and_v2_attention_wrapper(tmp_path: Path):
    """Test HorizonMLACache RAM mode + HorizonMLAAttention on synthetic DeepSeek-V2 (incl. 4-bit kv_b_proj)."""
    class TinyDSV2Attention(nn.Module):
        def __init__(self, hidden: int = 64, num_heads: int = 4, d_c: int = 32, d_nope: int = 16, d_pe: int = 16, d_v: int = 16):
            super().__init__()
            self.num_heads = num_heads
            self.q_lora_rank = None
            self.kv_lora_rank = d_c
            self.qk_nope_head_dim = d_nope
            self.qk_rope_head_dim = d_pe
            self.v_head_dim = d_v
            self.q_head_dim = d_nope + d_pe
            self.scale = self.q_head_dim ** -0.5
            self.q_proj = nn.Linear(hidden, num_heads * self.q_head_dim, bias=False)
            self.kv_a_proj_with_mqa = nn.Linear(hidden, d_c + d_pe, bias=False)
            self.kv_a_layernorm = nn.RMSNorm(d_c)
            self.kv_b_proj = nn.Linear(d_c, num_heads * (d_nope + d_v), bias=False)
            self.o_proj = nn.Linear(num_heads * d_v, hidden, bias=False)
            self.rope = nn.RoPE(d_pe, traditional=True)

        def __call__(self, x, mask=None, cache=None):
            B, L, _ = x.shape
            q = self.q_proj(x).reshape(B, L, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
            q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)
            ckv = self.kv_a_proj_with_mqa(x)
            ckv, k_pe = mx.split(ckv, [self.kv_lora_rank], axis=-1)
            k_pe = k_pe.reshape(B, L, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
            kv = self.kv_b_proj(self.kv_a_layernorm(ckv)).reshape(B, L, self.num_heads, -1).transpose(0, 2, 1, 3)
            k_nope, values = mx.split(kv, [self.qk_nope_head_dim], axis=-1)
            q_pe = self.rope(q_pe)
            k_pe = mx.repeat(self.rope(k_pe), self.num_heads, axis=1)
            out = mx.fast.scaled_dot_product_attention(
                mx.concatenate([q_nope, q_pe], axis=-1),
                mx.concatenate([k_nope, k_pe], axis=-1),
                values,
                scale=self.scale,
                mask="causal" if L > 1 else None,
            )
            return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))

    class TinyDSV2Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = TinyDSV2Attention()

        def __call__(self, x, mask=None, cache=None):
            return x + self.self_attn(x, mask=mask, cache=cache)

    class TinyDSV2Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [TinyDSV2Layer(), TinyDSV2Layer()]

        def __call__(self, x, cache=None):
            if cache is None:
                cache = [None] * len(self.layers)
            for layer, c in zip(self.layers, cache):
                x = layer(x, mask=c.make_mask(x.shape[1]) if c is not None else "causal", cache=c)
            return x

    model = TinyDSV2Model()
    # Quantize kv_b_proj to 4-bit to mirror DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx!
    nn.quantize(model, group_size=32, bits=4, class_predicate=lambda p, m: p.endswith("kv_b_proj"))
    mx.eval(model.parameters())

    assert detect_architecture(model) == "mla"
    attach(model, nvme_dir=tmp_path / "mla_v2", hot_window=32, refresh_interval=4)
    assert isinstance(model.layers[0].self_attn, HorizonMLAAttention)

    caches = model.make_cache()
    try:
        x_pre = mx.random.normal((1, 80, 64)).astype(mx.bfloat16)
        y_pre = model(x_pre, cache=caches)
        mx.eval(y_pre, [c.state for c in caches])
        assert y_pre.shape == (1, 80, 64)
        assert caches[0].offset == 80

        # Single-token decode exercising 4-bit W_UK extraction + L4 NVMe box-bound + kv_b_proj SDPA!
        x_dec = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
        y_dec = model(x_dec, cache=caches)
        mx.eval(y_dec)
        assert y_dec.shape == (1, 1, 64)
        assert caches[0].offset == 81

        st = cache_stats(caches)
        assert st["n_horizon_layers"] == 2
        assert st["l4_nvme_bytes"] > 0
        assert st["l4_host_bytes"] < 8 * 1024
    finally:
        close_cache(caches)

    # Also verify RAM mode (disk_path=None)
    ram_cache = HorizonMLACache(kv_lora_rank=32, qk_rope_head_dim=16, sink=4, hot_window=16, disk_path=None)
    ram_cache.update(mx.random.normal((40, 32)), mx.random.normal((40, 16)))
    assert ram_cache.disk_bytes() == 0
    assert ram_cache.host_bytes() > 0
    ram_cache.close()


# ---------------------------------------------------------------------------
# Test 2: horizonkv.attach(tiny_gqa_model) end-to-end + make_cache + stats + close
# ---------------------------------------------------------------------------


def test_horizon_attach_tiny_gqa_end_to_end(tmp_path: Path):
    """End-to-end attach() + prefill + Metal int8 FlashDecode + NVMe L4 + cache_stats + close_cache."""
    class TinyGQAAttention(nn.Module):
        def __init__(self, dim: int = 128, n_heads: int = 4, n_kv_heads: int = 2, head_dim: int = 32):
            super().__init__()
            self.n_heads = n_heads
            self.n_kv_heads = n_kv_heads
            self.head_dim = head_dim
            self.scale = head_dim ** -0.5
            self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
            self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
            self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
            self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)
            self.q_norm = nn.RMSNorm(head_dim)
            self.k_norm = nn.RMSNorm(head_dim)
            self.rope = nn.RoPE(head_dim, traditional=False, base=1000000.0)

        def __call__(self, x, mask=None, cache=None):
            B, L, _ = x.shape
            q = self.q_norm(self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
            k = self.k_norm(self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
            v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            off = cache.offset if cache is not None else 0
            q = self.rope(q, offset=off)
            k = self.rope(k, offset=off)
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
            return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))

    class TinyBlock(nn.Module):
        def __init__(self, dim: int = 128):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(dim)
            self.self_attn = TinyGQAAttention(dim=dim)
            self.post_attention_layernorm = nn.RMSNorm(dim)
            self.mlp = nn.Linear(dim, dim, bias=False)

        def __call__(self, x, mask=None, cache=None):
            h = x + self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
            return h + self.mlp(self.post_attention_layernorm(h))

    class TinyGQAModel(nn.Module):
        def __init__(self, vocab: int = 256, dim: int = 128, n_layers: int = 2):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, dim)
            self.layers = [TinyBlock(dim=dim) for _ in range(n_layers)]
            self.norm = nn.RMSNorm(dim)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def __call__(self, inputs: mx.array, cache=None):
            h = self.embed_tokens(inputs).astype(mx.bfloat16)
            if cache is None:
                cache = [None] * len(self.layers)
            mask = cache[0].make_mask(h.shape[1]) if cache[0] is not None else "causal"
            for layer, c in zip(self.layers, cache):
                h = layer(h, mask=mask, cache=c)
            return self.lm_head(self.norm(h))

    model = TinyGQAModel()
    mx.eval(model.parameters())

    assert detect_architecture(model) == "gqa"
    attached = attach(
        model,
        nvme_dir=tmp_path / "gqa_nvme",
        hot_window=32,
        l2_slots=16,
        l4_frac=1.0,
        refresh_interval=4,
    )
    assert attached is model
    assert model._horizonkv_info["family"] == "gqa"
    assert model._horizonkv_info["patched_layers"] == 2

    caches = model.make_cache()
    assert len(caches) == 2
    assert all(isinstance(c, HorizonGQACache) for c in caches)
    assert caches[0].empty()

    try:
        # Chunked prefill (128 tokens > hot_window=32 + l2_slots=16 -> spills to NVMe L4!)
        toks_pre = mx.array(np.arange(128, dtype=np.int32)[None, :] % 256)
        logits_pre = model(toks_pre, cache=caches)
        mx.eval(logits_pre, [c.state for c in caches])
        assert logits_pre.shape == (1, 128, 256)
        assert caches[0].offset == 128
        assert not caches[0].empty()

        # Autoregressive single-token decode (hits fused Metal flash_decode_int8_metal!)
        for step in range(5):
            next_tok = mx.argmax(logits_pre[:, -1:, :], axis=-1).astype(mx.int32)
            logits_pre = model(next_tok, cache=caches)
            mx.eval(logits_pre)
            assert logits_pre.shape == (1, 1, 256)
            assert caches[0].offset == 129 + step

        st = cache_stats(caches)
        assert st["offset"] == 133
        assert st["n_layers"] == 2
        assert st["n_horizon_layers"] == 2
        assert st["gpu_kv_mib"] > 0.0
        assert st["l4_nvme_bytes"] > 0
        assert st["l4_host_bytes"] < 8 * 1024
    finally:
        close_cache(caches)


# ---------------------------------------------------------------------------
# Test 3: CLI (`hkv wrap`, `hkv tf`, `hkv info`) & sitecustomize hook
# ---------------------------------------------------------------------------


def test_hkv_cli_wrap_tf_info_and_sitehook(tmp_path: Path, capsys):
    """Test `hkv wrap` env setup, `hkv tf` command builder, `hkv info`, and sitecustomize hook."""
    # 3a. `build_wrap_env`
    nvme = tmp_path / "nvme_wrap"
    env = build_wrap_env(
        nvme_dir=nvme,
        l4_frac=0.75,
        hot_window=256,
        l2_slots=128,
        refresh_interval=8,
        base_env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": "/existing/path"},
    )
    assert env["HKV_BOLT_ON"] == "1"
    assert env["HKV_NVME_DIR"] == str(nvme)
    assert env["HKV_L4_FRAC"] == "0.75"
    assert env["HKV_HOT_WINDOW"] == "256"
    assert env["HKV_L2_SLOTS"] == "128"
    assert env["HKV_REFRESH_INTERVAL"] == "8"
    pp_parts = env["PYTHONPATH"].split(os.pathsep)
    assert Path(pp_parts[0]).name == "sitehook"
    assert (Path(pp_parts[0]) / "sitecustomize.py").is_file()
    assert "/existing/path" in pp_parts

    # 3b. `build_tf_command`
    cmd1 = build_tf_command(bin_name="mlx_tf", nvme_dir=tmp_path / "tf_l4", extra_args=["--model", "foo", "--prompt", "hi"])
    assert cmd1[0].endswith("mlx_tf")
    assert "--horizon-kv" in cmd1
    idx = cmd1.index("--horizon-kv")
    assert cmd1[idx + 1] == str(tmp_path / "tf_l4")
    assert cmd1[-4:] == ["--model", "foo", "--prompt", "hi"]

    # Should not double-inject `--horizon-kv` if user passed it explicitly
    cmd2 = build_tf_command(bin_name="qwen4", nvme_dir=tmp_path / "ignored", extra_args=["--horizon-kv", "/custom/dir", "--prompt", "ok"])
    assert cmd2.count("--horizon-kv") == 1
    assert "/custom/dir" in cmd2

    # 3c. `hkv info` CLI smoke test
    rc = cli_main(["info"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert f"HorizonKV v{horizonkv.__version__}" in captured
    assert "MLX Standard GQA" in captured
    assert "MLX Latent MLA" in captured
    assert "TensorFold Zig" in captured

    # 3d. Live subprocess verification that `hkv wrap` activates `sitecustomize` and wraps `mlx_lm.load`
    probe = (
        "import mlx_lm, mlx_lm.utils as u, mlx_lm.models as m; "
        "assert getattr(mlx_lm.load, '_horizonkv_wrapped', False), 'mlx_lm.load not wrapped'; "
        "assert getattr(u.load, '_horizonkv_wrapped', False), 'mlx_lm.utils.load not wrapped'; "
        "assert m.MODEL_REMAPPING.get('qwen4_moe') == 'qwen4_exp'; "
        "print('SITEHOOK_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SITEHOOK_OK" in proc.stdout


def test_persistent_nvme_sessions_mla_and_qwen4(tmp_path: Path):
    """Verify zero-prefill cold NVMe save_session / load_session for both MLA and Qwen4."""
    rng = np.random.default_rng(7)
    # 1. MLA persistent NVMe session roundtrip
    d_c, d_pe = 64, 16
    c_in = mx.array((rng.standard_normal((160, d_c)) * 0.4).astype(np.float32))
    pe_in = mx.array((rng.standard_normal((160, d_pe)) * 0.4).astype(np.float32))
    c0 = HorizonMLACache(
        kv_lora_rank=d_c, qk_rope_head_dim=d_pe, sink=16, hot_window=32,
        disk_path=tmp_path / "mla_nvme" / "L00", box_block_size=16, top_tokens=128,
    )
    c0.update(c_in, pe_in)
    q_c = mx.array((rng.standard_normal((1, 4, 1, d_c)) * 0.4).astype(np.float32))
    q_pe = mx.array((rng.standard_normal((1, 4, 1, d_pe)) * 0.4).astype(np.float32))
    c_step = mx.zeros((1, 1, 1, d_c), dtype=mx.float32)
    pe_step = mx.zeros((1, 1, 1, d_pe), dtype=mx.float32)

    sdir = horizonkv.save_session([c0], tmp_path / "mla_session")
    # Run query on live cache, then close and reload cold session
    out_live = c0.fetch_active_latents(q_c, q_pe, c_step[0, 0], pe_step[0, 0])
    mx.eval(*out_live)
    c0.close()

    reloaded = horizonkv.load_session(sdir)
    try:
        assert len(reloaded) == 1
        r0 = reloaded[0]
        assert r0.offset == 160
        assert r0.disk_bytes() > 0
        assert r0.host_bytes() == 0
        out_cold = r0.fetch_active_latents(q_c, q_pe, c_step[0, 0], pe_step[0, 0])
        mx.eval(*out_cold)
        assert float(mx.max(mx.abs(out_live[0].astype(mx.float32) - out_cold[0].astype(mx.float32))).item()) < 1e-2
    finally:
        close_cache(reloaded)

    # 2. Qwen4 persistent NVMe session roundtrip
    from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache

    qc = HorizonQwen4LayerCache(
        n_kv_heads=2, head_dim=32, idx_dim=16, compress_ratio=4,
        disk_path=tmp_path / "q4_nvme" / "L00", hot_window=16,
    )
    k_b = mx.array((rng.standard_normal((1, 2, 32, 32)) * 0.4).astype(np.float32), dtype=mx.bfloat16)
    v_b = mx.array((rng.standard_normal((1, 2, 32, 32)) * 0.4).astype(np.float32), dtype=mx.bfloat16)
    idx_b = mx.array((rng.standard_normal((1, 8, 16)) * 0.4).astype(np.float32), dtype=mx.bfloat16)
    qc.append_blocks(k_b, v_b, idx_b)
    qc.update_hot(k_b, v_b, 32)
    qc.offset = 32
    qdir = horizonkv.save_session([qc], tmp_path / "q4_session")
    qc.close()

    q_re = horizonkv.load_session(qdir)
    try:
        assert len(q_re) == 1
        qr = q_re[0]
        assert qr.offset == 32
        assert qr.n_blocks == 8
        assert qr.host_bytes() == 0
        assert qr.disk_bytes() > 0
        k_read, _ = qr.read_kv_blocks(np.array([0, 7], dtype=np.int32))
        mx.eval(k_read)
        assert k_read.shape == (1, 2, 8, 32)
    finally:
        close_cache(q_re)


@pytest.mark.parametrize("mode", ["nvme", "nvme_no_clonefile", "ram"])
def test_qwen4_cache_deepcopy_is_independent(tmp_path: Path, monkeypatch, mode: str):
    """`mlx_lm.server` deep-copies a stored cache to continue a chat; both copies must stay intact."""
    from palimpsest.mlx_x0 import qwen4_hkv

    if mode == "nvme_no_clonefile":  # Linux or a non-APFS disk
        monkeypatch.setattr(qwen4_hkv.ctypes, "CDLL", lambda _: object())

    rng = np.random.default_rng(11)

    def add(cache, n_blocks: int) -> None:
        n = 4 * n_blocks
        k, v = (mx.array(rng.standard_normal((1, 2, n, 32)).astype(np.float32), dtype=mx.bfloat16) for _ in range(2))
        cache.append_blocks(k, v, mx.array(rng.standard_normal((1, n_blocks, 16)).astype(np.float32)))
        cache.offset += n
        cache.update_hot(k, v, cache.offset)

    def contents(cache) -> list[np.ndarray]:
        k, v = cache.read_kv_blocks(np.arange(cache.n_blocks))
        arrays = [np.array(x.astype(mx.float32)) for x in (k, v, cache.hot_k, cache.hot_v)]
        return arrays + [cache.read_idx_range(0, cache.n_blocks)["bk"].copy()]

    def same(a: list[np.ndarray], b: list[np.ndarray]) -> bool:
        return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))

    disk_path = None if mode == "ram" else tmp_path / "L00"
    first = qwen4_hkv.HorizonQwen4LayerCache(
        n_kv_heads=2, head_dim=32, idx_dim=16, compress_ratio=4, disk_path=disk_path, hot_window=16,
    )
    add(first, 8)
    stored = contents(first)

    second = copy.deepcopy(first)
    assert (second.offset, second.n_blocks) == (32, 8)
    assert same(contents(second), stored)

    # Continue both with different tokens: neither may overwrite the other's blocks.
    add(second, 3)
    second_contents = contents(second)
    assert same(contents(first), stored)
    add(first, 3)
    assert same(contents(second), second_contents)
    assert not same(contents(first), second_contents)

    # A long chat is a copy of a copy of ...: every turn must still work, and clean up after itself.
    chat = second
    for _ in range(40):
        chat = copy.deepcopy(chat)
    assert same(contents(chat), second_contents)

    chat.close()
    second.close()
    assert contents(first)[0].shape == (1, 2, 44, 32)
    if disk_path is not None:
        assert sorted(p.name for p in tmp_path.iterdir()) == ["L00.idx", "L00.kv"]
    first.close()
    assert list(tmp_path.iterdir()) == []
