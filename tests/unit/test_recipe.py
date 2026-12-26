"""The recipe and the checkpoints agree with each other and with the image."""

import json
import os
import re
from pathlib import Path

import pytest
import yaml

RECIPE = Path(__file__).resolve().parents[2] / "recipe"
PROFILES = sorted(RECIPE.glob("*.yml"))
PACKAGES = "/usr/local/lib/python3.14/dist-packages/"


def service(path: Path) -> dict:
    return yaml.safe_load(path.read_text())["services"]["vllm"]


def options(path: Path) -> list[str]:
    """The command with every ${NAME:-default} replaced by its default."""
    return [
        re.sub(r"\$\{\w+:-([^}]*)\}", r"\1", str(arg)) for arg in service(path)["command"]
    ]


def load(variable: str) -> dict:
    path = os.environ.get(variable)
    if not path:
        pytest.skip(f"{variable} is not set")
    return json.loads((Path(path) / "config.json").read_text())


@pytest.fixture
def target() -> dict:
    return load("MUSE_MODEL_DIR")


@pytest.fixture
def int8() -> dict:
    return load("MUSE_INT8_DIR")


@pytest.fixture
def draft() -> dict:
    return load("MUSE_DRAFT_DIR")


def recipe(name: str) -> Path:
    return RECIPE / f"muse-glimmer-1.5-30b-tp4-{name}.yml"


def model_dir_and_mounts(path: Path) -> tuple[str, list[str]]:
    model, *mounts = service(path)["volumes"]
    return model["source"], mounts


def patched_files(path: Path) -> dict[str, str]:
    return dict(
        volume.split(":")[:2]
        for volume in service(path)["volumes"]
        if isinstance(volume, str) and volume.startswith("./recipe/")
    )


@pytest.mark.parametrize(
    "name, overlays",
    [
        ("base-fp8", ["base"]),
        ("base-int8", ["base", "int8"]),
        ("humming-offload-dflash", ["offload"]),
        ("marlin-offload-dflash", ["offload"]),
        ("int8-offload-dflash", ["offload"]),
        ("humming-dflash", []),
        ("marlin-dflash", []),
    ],
)
def test_profile_mounts_every_file_of_its_overlays(name, overlays):
    expected = {}
    for overlay in overlays:
        folder = RECIPE / f"overlay-{overlay}"
        for path in (folder / "vllm").rglob("*.py"):
            file = path.relative_to(folder)
            expected[f"./recipe/overlay-{overlay}/{file}"] = f"{PACKAGES}{file}"
    assert patched_files(recipe(name)) == expected


def test_int8_base_changes_only_the_checkpoint_and_one_file():
    fp8, int8 = service(recipe("base-fp8")), service(recipe("base-int8"))
    fp8_model, fp8_mounts = model_dir_and_mounts(recipe("base-fp8"))
    int8_model, int8_mounts = model_dir_and_mounts(recipe("base-int8"))
    assert "${MODEL_DIR:-" in fp8_model and "${INT8_MODEL_DIR:-" in int8_model
    assert [m for m in int8_mounts if "/overlay-int8/" not in m] == fp8_mounts
    del fp8["volumes"], int8["volumes"]
    assert int8 == fp8


def test_int8_profile_changes_only_the_kernels():
    """Without these kernels the W8A8 layers run with Cutlass, which prefills slower."""
    fp8, int8 = options(recipe("humming-offload-dflash")), options(recipe("int8-offload-dflash"))
    changed = [(a, b) for a, b in zip(fp8, int8, strict=True) if a != b]
    assert len(changed) == 1
    assert json.loads(changed[0][1].removeprefix("--kernel-config=")) == {
        "linear_backend_per_quant": {"int8_w8a8": "humming", "mixed_precision": "humming"}
    }


@pytest.mark.parametrize("kernel", ["humming", "marlin"])
@pytest.mark.parametrize("offload", [True, False], ids=["offload", "gpu-only"])
def test_profile_adds_only_what_its_name_says(kernel, offload):
    args = options(recipe(f"{kernel}{'-offload' if offload else ''}-dflash"))
    if offload:
        at = args.index("--kv-offloading-size")
        assert args[at + 1] == "48"
        del args[at : at + 2]
    kernels = next(arg for arg in args if arg.startswith("--kernel-config="))
    assert json.loads(kernels.split("=", 1)[1]) == {"linear_backend_per_quant": {"mxfp8": kernel}}
    args = [arg for arg in args if not arg.startswith(("--kernel-config=", "--speculative-config="))]
    assert args == options(recipe("base-fp8"))


@pytest.mark.parametrize("path", PROFILES, ids=lambda path: path.stem)
def test_image_accepts_the_options(path):
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["--model", *options(path)]
    )
    assert args.max_model_len == 378528
    if "-base-" in path.stem:
        assert not args.speculative_config
        return
    speculative = args.speculative_config
    if isinstance(speculative, str):
        speculative = json.loads(speculative)
    assert speculative["num_speculative_tokens"] == 7


def test_image_has_the_model_drafter_and_parsers():
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.reasoning import ReasoningParserManager
    from vllm.tool_parsers import ToolParserManager

    supported = ModelRegistry.get_supported_archs()
    assert "MuseGlimmerForConditionalGeneration" in supported
    assert "DFlash2DraftModel" in supported
    assert ReasoningParserManager.get_reasoning_parser("muse_glimmer")
    assert ToolParserManager.get_tool_parser("muse_glimmer")


def test_host_slot_holds_one_group_of_layers(target):
    """One KV group is 13 layers; the README's RAM per token follows from it."""
    text = target.get("text_config", target)
    layers = text["layer_types"]
    assert len(layers) == 52
    assert layers.count("full_attention") == 13
    assert text["sliding_window"] == 2048
    heads_per_gpu = max(text["num_key_value_heads"] // 4, 1)
    row = 2 * heads_per_gpu * text["head_dim"] * 2
    assert row * layers.count("full_attention") * 128 == 851968


def test_int8_checkpoint_mixes_w8a8_and_w8a16(int8, target):
    """The README's list of layers per format."""
    config = int8["quantization_config"]
    layers = {}
    for group in config["config_groups"].values():
        assert (group["weights"]["num_bits"], group["weights"]["strategy"]) == (8, "channel")
        activations = group["input_activations"]
        if activations:
            assert activations["num_bits"] == 8 and activations["dynamic"] and activations["symmetric"]
        layers["w8a8" if activations else "w8a16"] = {
            name.removeprefix("re:.*\\.").removesuffix("$") for name in group["targets"]
        }
    assert layers == {
        "w8a8": {f"self_attn\\.{n}_proj" for n in ("q", "k", "v", "gate")}
        | {"mlp\\.gate_proj", "mlp\\.up_proj"},
        "w8a16": {"self_attn\\.o_proj", "mlp\\.down_proj"},
    }
    text, fp8_text = int8.get("text_config", int8), target.get("text_config", target)
    assert text["layer_types"] == fp8_text["layer_types"]


def test_drafter_matches_the_target(target, draft):
    text = target.get("text_config", target)
    assert draft["architectures"] == ["DFlash2DraftModel"]
    assert draft["hidden_size"] == text["hidden_size"]
    assert draft["vocab_size"] == text["vocab_size"]
    assert draft["num_target_layers"] == len(text["layer_types"])
    assert max(draft["dflash_config"]["target_layer_ids"]) < len(text["layer_types"])
    speculative = next(
        arg.split("=", 1)[1]
        for arg in options(recipe("humming-offload-dflash"))
        if arg.startswith("--speculative-config=")
    )
    assert json.loads(speculative)["num_speculative_tokens"] < draft["dflash_config"]["block_size"]
