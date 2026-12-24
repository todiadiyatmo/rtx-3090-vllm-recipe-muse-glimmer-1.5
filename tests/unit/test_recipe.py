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
def draft() -> dict:
    return load("MUSE_DRAFT_DIR")


def recipe(name: str) -> Path:
    return RECIPE / f"muse-glimmer-1.5-30b-tp4-{name}.yml"


def patched_files(path: Path) -> dict[str, str]:
    return dict(
        volume.split(":")[:2]
        for volume in service(path)["volumes"]
        if isinstance(volume, str) and volume.startswith("./recipe/")
    )


@pytest.mark.parametrize(
    "name, overlay",
    [
        ("base", "base"),
        ("humming-offload-dflash", "offload"),
        ("marlin-offload-dflash", "offload"),
        ("humming-dflash", None),
        ("marlin-dflash", None),
    ],
)
def test_profile_mounts_every_file_of_its_overlay(name, overlay):
    folder = RECIPE / f"overlay-{overlay}"
    files = [p.relative_to(folder) for p in (folder / "vllm").rglob("*.py")] if overlay else []
    assert patched_files(recipe(name)) == {
        f"./recipe/overlay-{overlay}/{file}": f"{PACKAGES}{file}" for file in files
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
    assert args == options(recipe("base"))


@pytest.mark.parametrize("path", PROFILES, ids=lambda path: path.stem)
def test_image_accepts_the_options(path):
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["--model", *options(path)]
    )
    assert args.max_model_len == 378528
    if path.stem.endswith("-base"):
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
