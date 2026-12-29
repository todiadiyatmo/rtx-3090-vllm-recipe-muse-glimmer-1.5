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
def w4() -> dict:
    return load("MUSE_W4_DIR")


@pytest.fixture
def draft() -> dict:
    return load("MUSE_DRAFT_DIR")


def recipe(name: str, gpus: int = 4) -> Path:
    return RECIPE / f"muse-glimmer-1.5-30b-tp{gpus}-{name}.yml"


def patched_files(path: Path) -> dict[str, str]:
    return dict(
        volume.split(":")[:2]
        for volume in service(path)["volumes"]
        if isinstance(volume, str) and volume.startswith("./recipe/")
    )


@pytest.mark.parametrize(
    "name, overlays",
    [
        ("base", ["base"]),
        ("humming-offload-dflash", ["offload"]),
        ("marlin-offload-dflash", ["offload"]),
        ("humming-offload-kvfp8-dflash", ["offload"]),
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


def test_kv_fp8_profile_changes_only_the_global_layers():
    """The sliding-window layers and the drafter keep BF16, see test_attention_backend.py."""
    bf16, fp8 = recipe("humming-offload-dflash"), recipe("humming-offload-kvfp8-dflash")
    args = options(fp8)
    at = args.index("--kv-cache-dtype")
    assert args[at : at + 4] == ["--kv-cache-dtype", "fp8", "--kv-cache-dtype-skip-layers", "sliding_window"]
    args[at : at + 4] = ["--kv-cache-dtype", "auto"]
    assert args == options(bf16)
    assert service(fp8)["volumes"] == service(bf16)["volumes"]


def test_two_gpu_base_changes_only_the_gpus_and_the_checkpoint():
    four, two = service(recipe("base")), service(recipe("w4-base", 2))
    assert two["volumes"][0]["source"] == "${W4_MODEL_DIR:-./models/Muse-Glimmer-1.5-30B-W4}"
    assert two["volumes"][1:] == four["volumes"][1:]
    assert two["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"] == ["0", "1"]
    assert two["environment"] == four["environment"] | {"CUDA_VISIBLE_DEVICES": "0,1"}
    at = two["command"].index("--tensor-parallel-size") + 1
    assert two["command"][at] == "2"
    two["command"][at] = "4"
    for key in ("volumes", "deploy", "environment"):
        del four[key], two[key]
    assert two == four


def test_two_gpu_profile_adds_the_drafter_and_kv_fp8():
    args = options(recipe("w4-kvfp8-dflash", 2))
    args = [arg for arg in args if not arg.startswith("--speculative-config=")]
    at = args.index("--kv-cache-dtype")
    assert args[at : at + 4] == ["--kv-cache-dtype", "fp8", "--kv-cache-dtype-skip-layers", "sliding_window"]
    args[at : at + 4] = ["--kv-cache-dtype", "auto"]
    assert args == options(recipe("w4-base", 2))
    assert patched_files(recipe("w4-kvfp8-dflash", 2)) == {}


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


@pytest.mark.parametrize("path", PROFILES, ids=lambda path: path.stem)
def test_server_date_stays_out_of_the_prompt(path):
    """The date is near the start of the prompt, so a new day would drop every cached prefix."""
    prefix = "--default-chat-template-kwargs="
    values = [arg.removeprefix(prefix) for arg in options(path) if arg.startswith(prefix)]
    assert [json.loads(value) for value in values] == [{"current_date": ""}]


def test_template_omits_an_empty_date(target):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(os.environ["MUSE_MODEL_DIR"])
    chat = [{"role": "user", "content": "Hi"}]
    render = lambda **kwargs: tokenizer.apply_chat_template(chat, tokenize=False, **kwargs)
    assert "Current date" in render()
    assert "Current date" not in render(current_date="")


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


def test_w4_checkpoint_is_the_same_model_in_whole_groups_per_gpu(w4, target):
    """A quantization group may not be split between the two GPUs."""
    text, mxfp8 = w4.get("text_config", w4), target.get("text_config", target)
    assert text["layer_types"] == mxfp8["layer_types"]
    sizes = {g["weights"]["group_size"] for g in w4["quantization_config"]["config_groups"].values()}
    assert sizes == {32, 128}
    assert text["intermediate_size"] // 2 % 32 == 0
    assert text["hidden_size"] // 2 % 32 == 0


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


@pytest.mark.parametrize("path", PROFILES, ids=lambda path: path.stem)
def test_eviction_needs_no_settings(path):
    assert "SWA_TAIL" not in path.read_text()
    assert "--kv-transfer-config" not in options(path)
