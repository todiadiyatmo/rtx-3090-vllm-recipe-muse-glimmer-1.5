"""Which kernel the quantized linear layers get on an RTX 3090 (sm_86)."""

import inspect
from types import SimpleNamespace

import humming.device
import pytest
from vllm.config.kernel import KernelConfig
from vllm.model_executor.kernels.linear import (
    init_mxfp8_linear_kernel,
    init_nvfp4_linear_kernel,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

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
