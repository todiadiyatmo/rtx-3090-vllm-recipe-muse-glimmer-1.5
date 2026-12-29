"""Attention backends for the sliding-window layers on an RTX 3090 (sm_86)."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from vllm.config.attention import AttentionConfig
from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.selector import AttentionSelectorConfig, get_attn_spec_kind


def attention(sliding: str) -> AttentionConfig:
    return AttentionConfig(
        backend_per_kind={"full_attention": "FLASHINFER", "sliding_window": sliding}
    )


@pytest.mark.parametrize("non_causal", [False, True], ids=["model", "drafter"])
@pytest.mark.parametrize("backend", ["TRITON_ATTN", "FLASH_ATTN", "FLASHINFER"])
def test_backend_accepts_the_sliding_window_layers(backend, non_causal):
    kind = get_attn_spec_kind(use_mla=False, has_sliding_window=True, attn_type="decoder")
    selected = attention(backend).backend_per_kind[kind.value]
    assert selected is AttentionBackendEnum[backend]
    layer = AttentionSelectorConfig(
        head_size=128,
        dtype=torch.bfloat16,
        kv_cache_dtype=None,
        block_size=None,
        has_sliding_window=True,
        use_non_causal=non_causal,
        use_kv_connector=True,
    )
    # Raises ValueError if the backend cannot run the layer on this GPU.
    path = current_platform.get_attn_backend_cls(selected, layer, num_heads=8)
    assert path == selected.get_path()


def test_flashinfer_stores_the_global_layers_in_fp8():
    layer = AttentionSelectorConfig(
        head_size=128, dtype=torch.bfloat16, kv_cache_dtype="fp8", block_size=None, use_kv_connector=True
    )
    flashinfer = AttentionBackendEnum.FLASHINFER
    assert current_platform.get_attn_backend_cls(flashinfer, layer, num_heads=8) == flashinfer.get_path()


@pytest.mark.parametrize("dtype, runs", [("auto", True), ("fp8", False)])
def test_triton_refuses_an_fp8_cache(monkeypatch, dtype, runs):
    """That is why the FP8 profile skips the sliding-window layers."""
    impl = AttentionBackendEnum.TRITON_ATTN.get_class().get_impl_cls()
    monkeypatch.setattr(type(current_platform), "get_device_name", lambda *_: "RTX 3090")
    build = lambda: impl(
        num_heads=8,
        head_size=128,
        scale=1.0,
        num_kv_heads=8,
        alibi_slopes=None,
        sliding_window=2048,
        kv_cache_dtype=dtype,
    )
    if runs:
        build()
        return
    with pytest.raises(ValueError, match="FP8 KV cache is not supported"):
        build()


@pytest.mark.parametrize("sliding", ["TRITON_ATTN", "FLASHINFER"])
def test_drafter_follows_the_sliding_window_option(sliding):
    """All drafter layers are sliding-window layers, so the option moves them too.

    With FLASHINFER the drafter then runs without its CUDA graph.
    """
    import vllm.v1.worker.gpu.spec_decode.dflash.utils as dflash

    class Stop(Exception):
        pass

    seen = {}

    def capture(config):
        seen["attention"] = config.attention_config
        raise Stop

    draft = SimpleNamespace(
        num_hidden_layers=5, is_causal=False, layer_types=["sliding_attention"] * 5, dflash_config={}
    )
    speculative = SimpleNamespace(
        attention_backend=None,
        kv_cache_dtype=None,
        draft_model_config=SimpleNamespace(hf_config=draft, dtype=torch.bfloat16),
        apply_draft_eplb_overrides=capture,
    )
    config = SimpleNamespace(
        attention_config=attention(sliding), speculative_config=speculative, cache_config=None
    )
    replace = dflash.replace

    def replace_any(obj, **changes):
        if isinstance(obj, SimpleNamespace):
            return SimpleNamespace(**{**vars(obj), **changes})
        return replace(obj, **changes)

    with (
        mock.patch.object(dflash, "replace", replace_any),
        mock.patch.object(dflash, "get_draft_load_config", lambda _: None),
        pytest.raises(Stop),
    ):
        dflash.load_dflash_model(None, config)
    assert seen["attention"].use_non_causal
    assert seen["attention"].backend_per_kind["sliding_window"] is AttentionBackendEnum[sliding]
