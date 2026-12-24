"""A host-RAM hit never reads a sliding-window block that was not stored.

vLLM can store a chunk that mixes window blocks with empty ones, and a shorter hit then
reads the empty ones: https://github.com/vllm-project/vllm/pull/77329
The recipe is safe because it keeps one block per chunk. Do not set `blocks_per_chunk`
or `block_size` in the connector's extra config without that fix.

A writer has `hit_blocks` blocks cached on the GPU, so its table starts with empty
blocks. The real store selection picks the chunks, then every shorter hit is replayed.
"""
from types import SimpleNamespace as NS

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.offloading import state as S
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    get_sliding_window_size_in_chunks,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers import (
    candidates as C,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheStage,
    ManagerConfig,
)
from vllm.v1.kv_offload.base import StoreTrigger
from vllm.v1.kv_offload.config import OffloadingGroupConfig


def make_config(window, block, bpc, full_block=None, retention=None):
    def group(name, bs, manager):
        spec = AttentionSpec(
            block_size=bs, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
        )
        return KVCacheGroup({name: spec}, manager, bs)

    groups = [
        group(
            "swa",
            block,
            ManagerConfig(
                SlidingWindowManager, SlidingWindowManager.Params(sliding_window=window)
            ),
        )
    ]
    if full_block:
        groups.append(
            group(
                "full",
                full_block,
                ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
            )
        )
    names = ("swa", "full")[: len(groups)]
    kv = KVCacheConfig(1000, [], groups, global_kv_cache_groups=tuple(groups))
    kv.pipeline_stages = (NS(layers=names),)
    spec = NS(
        config=NS(
            groups=tuple(
                OffloadingGroupConfig(
                    group_id=i,
                    tokens_per_block=g.block_size,
                    layer_names=tuple(g.layer_names),
                    sliding_window_size_in_chunks=get_sliding_window_size_in_chunks(
                        g, g.block_size * bpc
                    ),
                )
                for i, g in enumerate(groups)
            )
        ),
        tokens_per_block=tuple(g.block_size for g in groups),
        tokens_per_hash=min(g.block_size for g in groups),
        blocks_per_chunk=bpc,
        offload_prompt_only=True,
        store_triggers=(StoreTrigger.ON_COMPUTE,),
        extra_config={},
    )
    vllm_config = NS(
        cache_config=NS(
            block_size=block,
            prefix_cache_retention_interval=retention,
            prefix_match_unit=None,
            enable_prefix_caching=True,
        ),
        parallel_config=NS(decode_context_parallel_size=1, world_size=4),
        kv_transfer_config=object(),
        num_hash_lookahead_tokens=0,
    )
    return S.SchedulerOffloadConfig.from_spec(spec, vllm_config, kv)


def bad_reads(cfg, hit_blocks, extra_blocks=0):
    """(tokens, null blocks) for each hit the connector would serve wrongly."""
    g = cfg.kv_group_configs[0]
    bs, bpc = g.tokens_per_block, cfg.blocks_per_chunk
    reach = g.manager_cls.sliding_window_reach(g.manager_config)
    total = hit_blocks + extra_blocks
    # Blocks that end at or before the window of the hit are null.
    ids = [
        0 if (b + 1) * bs <= hit_blocks * bs - reach else b + 1 for b in range(total)
    ]
    prompt = total * bs + 4
    req = NS(num_prompt_tokens=prompt, shared_prefix_boundary=None)
    end = total // bpc
    stored = set(
        C.iter_store_chunks(
            cfg,
            g,
            S.RequestGroupState(offload_keys=(), block_ids=ids),
            0,
            end,
            final_segment_end_chunk_idx=end,
            reachable_boundaries=C.store_boundaries(cfg, req),
        )
    )
    bad = []
    for chunk_end in range(1, end + 1):
        for tokens in (chunk_end * bpc * bs, chunk_end * bpc * bs - 1):
            first = max(0, tokens - reach) // bs
            need = range(first, (tokens + bs - 1) // bs)
            if {b // bpc for b in need} <= stored:
                nulls = [b for b in need if ids[b] == 0]
                if nulls:
                    bad.append((tokens, nulls))
    return stored, bad


@pytest.mark.parametrize("retention", [0, 8192])
@pytest.mark.parametrize("block", [128, 64], ids=["model", "drafter"])
def test_recipe_never_serves_an_empty_block(block, retention):
    config = make_config(2048, block, 1, full_block=128, retention=retention)
    for hit_blocks in range(1, 200):
        stored, bad = bad_reads(config, hit_blocks, extra_blocks=7)
        assert not bad, (hit_blocks, bad)
    assert stored
