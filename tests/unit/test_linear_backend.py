"""Which kernel the quantized linear layers get on an RTX 3090 (sm_86)."""

import inspect
from types import SimpleNamespace

import humming.device
import pytest
import torch
from vllm.config.kernel import KernelConfig
from vllm.model_executor.kernels.linear import (
    init_int8_linear_kernel,
    init_mxfp8_linear_kernel,
    init_nvfp4_linear_kernel,
)
from vllm.model_executor.layers.quantization.utils.humming import quant_key_to_input_schema
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kInt8DynamicTokenSym,
    kMxfp8Dynamic,
)

# (output, input) sizes per GPU with tensor parallel size 4.
SHAPES = [(9984, 6656), (6656, 4992), (4992, 6656), (6656, 1024), (1024, 6656), (1280, 6656), (1152, 6656)]
MARLIN = ("MarlinMxfp8LinearKernel", "MarlinNvFp4LinearKernel")
HUMMING = ("HummingMxfp8LinearKernel", "HummingNvFp4LinearKernel")
# Weight-only NVFP4. The argument was renamed between nightlies.
NVFP4_A16 = (
    {"use_a16": True}
    if "use_a16" in inspect.signature(init_nvfp4_linear_kernel).parameters
    else {"activation_quant_key": None}
)


@pytest.fixture(autouse=True)
def humming_sees_an_rtx_3090(monkeypatch):
    monkeypatch.setattr(
        humming.device.current_device,
        "_value",
        SimpleNamespace(sm_version=86, sm_major=8, is_ppu=False, sm_count=82, name="RTX 3090", index=0),
        raising=False,
    )


@pytest.mark.parametrize(
    "options, mxfp8, nvfp4",
    [
        ({}, MARLIN[0], MARLIN[1]),
        ({"linear_backend": "humming"}, HUMMING[0], HUMMING[1]),
        ({"linear_backend_per_quant": {"mxfp8": "humming"}}, HUMMING[0], MARLIN[1]),
        ({"linear_backend_per_quant": {"mxfp8": "marlin"}}, MARLIN[0], MARLIN[1]),
        ({"linear_backend_per_quant": {"nvfp4_w4a16": "humming"}}, MARLIN[0], HUMMING[1]),
    ],
    ids=["default", "humming", "humming-model-only", "marlin-model-only", "humming-nvfp4-drafter-only"],
)
def test_kernel_per_backend_option(monkeypatch, options, mxfp8, nvfp4):
    config = SimpleNamespace(
        kernel_config=KernelConfig(**options),
        quantization_config=None,
        model_config=SimpleNamespace(quantization_config=None),
    )
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: config)
    kernels = {
        type(init_mxfp8_linear_kernel(weight_shape=shape, activation_quant_key=kMxfp8Dynamic)).__name__
        for shape in SHAPES
    }
    assert kernels == {mxfp8}
    assert type(init_nvfp4_linear_kernel(**NVFP4_A16)).__name__ == nvfp4


@pytest.mark.parametrize(
    "options, kernel",
    [
        ({}, "CutlassInt8LinearKernel"),
        ({"linear_backend_per_quant": {"int8_w8a8": "humming"}}, "HummingInt8LinearKernel"),
    ],
    ids=["default", "int8-profile"],
)
def test_w8a8_kernel_per_backend_option(monkeypatch, options, kernel):
    config = SimpleNamespace(
        kernel_config=KernelConfig(**options),
        quantization_config=None,
        model_config=SimpleNamespace(quantization_config=None),
    )
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: config)
    chosen = init_int8_linear_kernel(
        is_channelwise=True, is_static_input_scheme=False, input_symmetric=True, module_name="mlp"
    )
    assert type(chosen).__name__ == kernel


def test_humming_quantizes_the_w8a8_activations(monkeypatch):
    """The stock kernel passes no input schema, so it runs W8A8 layers as W8A16."""
    from vllm.model_executor.kernels.linear.int8 import humming as int8_humming

    seen = {}
    monkeypatch.setattr(int8_humming, "convert_linear_layer_to_humming_standard", lambda **_: None)
    monkeypatch.setattr(
        int8_humming, "prepare_humming_linear", lambda layer, config, **kwargs: seen.update(kwargs)
    )
    config = int8_humming.Int8LinearLayerConfig(
        is_static_input_scheme=False, is_channelwise=True, input_symmetric=True
    )
    names = ["weight", "weight_scale", "input_scale", "input_zero_point", "azp_adj"]
    layer = SimpleNamespace(weight=torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.int8), False))
    int8_humming.HummingInt8LinearKernel(config, names).process_weights_after_loading(layer)
    assert seen["input_schema"] == quant_key_to_input_schema(kInt8DynamicTokenSym)
    assert seen["input_schema"] is not None
    # Humming stores INT8 codes as UINT8 with an offset of 128. Without it the answers are garbage.
    assert layer.weight.tolist() == [[-128] * 4] * 4
