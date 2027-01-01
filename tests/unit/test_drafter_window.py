"""The drafter keeps the blocks that a shorter request with the same prefix reads."""

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec

BLOCK, ALIGNMENT, WINDOW = 64, 256, 2048


@pytest.mark.parametrize("prompt", [20480, 20541, 20600, 20735])
def test_shortest_request_finds_its_whole_window(prompt):
    layer = DFlashSlidingWindowManager.layer_config(
        AttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32),
        sliding_window=WINDOW,
        num_speculative_tokens=7,
    )
    hit = prompt // ALIGNMENT * ALIGNMENT
    mask = DFlashSlidingWindowManager.reachable_block_mask(
        0, prompt // BLOCK, ALIGNMENT, BLOCK, layer.manager_config, retention_interval=8192, reachable_boundaries=[prompt]
    )
    first = (hit + 2 - WINDOW) // BLOCK
    assert all(mask[first : hit // BLOCK])
