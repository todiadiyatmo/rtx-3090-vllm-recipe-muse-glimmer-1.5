"""Passed sliding-window tails are evicted before idle sessions, in host RAM and on the GPUs."""

from types import SimpleNamespace as NS

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core import swa_tail_eviction
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, ManagerConfig
from vllm.v1.kv_offload.base import ReqContext, StoreTrigger, get_offload_group_idx, make_offload_key
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.policies import swa_tail_lru
from vllm.v1.request import Request, RequestStatus

CHUNK = {0: 128, 1: 128, 2: 128, 4: 64}  # tokens per chunk of each KV group; 3 is full attention
WINDOW = 2048


@pytest.fixture(params=[128, 256], ids=["bf16", "fp8"], autouse=True)
def full_attention_chunk(monkeypatch, request):
    monkeypatch.setitem(CHUNK, 3, request.param)


@pytest.fixture
def clock(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(swa_tail_lru, "monotonic", lambda: now[0])
    return now


def make_manager(monkeypatch, full="3", chunks=15000):
    monkeypatch.setenv("SWA_TAIL_FULL_GROUPS", full)
    return CPUOffloadingManager(
        num_chunks=chunks,
        cache_policy="SwaTailLRUCachePolicy",
        cache_policy_module_path=swa_tail_lru.__name__,
        store_threshold=0,
    )


def request(manager, name, end, session, fork=None):
    """Store what a prompt of `end` tokens offers. fork=(position, parent session). Returns its tail."""

    def key(group, position):
        owner = fork[1] if fork and position <= fork[0] else session
        return make_offload_key(f"{owner}:{position}".encode().ljust(32), group)

    keys = {}
    for group, size in CHUNK.items():
        for p in range(size, end + 1, size):
            if group == 3 or p > end - WINDOW or (group != 4 and -p % 8192 < WINDOW):
                keys[key(group, p)] = p
    context = ReqContext(req_id=name)
    manager.on_new_request(context)
    stored = manager.prepare_store(list(keys), list(keys.values()), context, trigger=StoreTrigger.ON_COMPUTE).keys_to_store
    manager.complete_store(stored, [keys[k] for k in stored], context, trigger=StoreTrigger.ON_COMPUTE)
    manager.on_request_finished(context)
    return [k for k, p in keys.items() if get_offload_group_idx(k) != 3 and p > end - WINDOW]


def demoted(manager, keys):
    return sum(manager._policy._ranks[k][0] < 0 for k in keys)


def test_passed_tail_is_evicted_first(monkeypatch, clock):
    manager = make_manager(monkeypatch)
    old = request(manager, "a", 60160, "s")
    clock[0] = 5
    new = request(manager, "b", 62720, "s")
    assert (demoted(manager, old), demoted(manager, new)) == (len(old), 0)


@pytest.mark.parametrize("pause, kept", [(31, True), (5, False)])
def test_fork_keeps_the_tail_of_an_idle_parent(monkeypatch, clock, pause, kept):
    manager = make_manager(monkeypatch)
    parent = request(manager, "parent", 60160, "p")
    for turn in range(3):
        clock[0] = pause + turn
        request(manager, f"fork{turn}", 62720 + 2560 * turn, "f", fork=(60160, "p"))
    assert demoted(manager, parent) == (0 if kept else len(parent))


def test_wrong_group_falls_back_to_lru(monkeypatch, clock):
    manager = make_manager(monkeypatch, full="0")
    tails = request(manager, "a", 60160, "s") + request(manager, "b", 62720, "s")
    assert manager._policy._active is False
    assert demoted(manager, tails) == 0


def test_idle_session_survives_a_full_cache(monkeypatch, clock):
    manager = make_manager(monkeypatch, chunks=3000)
    idle = request(manager, "idle", 60160, "idle")
    for turn in range(60):
        clock[0] = turn
        request(manager, f"busy{turn}", 10240 + 2560 * turn, "busy")
    assert all(k in manager._policy.chunks for k in idle)


def test_nothing_is_left_behind(monkeypatch, clock):
    manager = make_manager(monkeypatch)
    request(manager, "a", 60160, "s")
    assert not manager._policy._requests
    manager.reset_cache()
    assert not manager._policy._tails


def groups(*windows):
    return tuple(NS(group_id=i, sliding_window_size_in_chunks=w) for i, w in enumerate(windows))


def test_policy_is_chosen_from_the_groups(monkeypatch, clock):
    monkeypatch.delenv("SWA_TAIL_FULL_GROUPS", raising=False)
    name = swa_tail_lru.default_policy(groups(16, 16, 16, None, 32))
    manager = CPUOffloadingManager(num_chunks=15000, cache_policy=name, store_threshold=0)
    old = request(manager, "a", 60160, "s")
    request(manager, "b", 62720, "s")
    assert manager._policy._full == {3} and manager._policy._active
    assert demoted(manager, old) == len(old)
    assert swa_tail_lru.default_policy(groups(None)) == "lru"
    assert swa_tail_lru.default_policy(groups(16, 16)) == "lru"
    monkeypatch.setenv("SWA_TAIL_DISABLE", "1")
    assert swa_tail_lru.default_policy(groups(16, None)) == "lru"


class Gpu:
    """vLLM's KV cache manager with this model's groups. A prompt is a list of token ids."""

    def __init__(self, monkeypatch, blocks):
        self.now, self.count = 1000.0, 0
        monkeypatch.setattr(swa_tail_eviction, "time", lambda: self.now)
        window = dict(sliding_window=WINDOW)
        draft = dict(num_speculative_tokens=7, max_in_flight_steps=2, num_lookahead_tokens=7, **window)
        kinds = [(128, SlidingWindowManager, window)] * 3
        kinds += [(CHUNK[3], FullAttentionManager, {}), (64, DFlashSlidingWindowManager, draft)]
        kv_groups = [
            KVCacheGroup(
                {str(i): AttentionSpec(block_size=size, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)},
                ManagerConfig(cls, cls.Params(**params)),
                size,
            )
            for i, (size, cls, params) in enumerate(kinds)
        ]
        config = KVCacheConfig(blocks, [], kv_groups, prefix_cache_retention_interval=8192)
        self.kv = KVCacheManager(
            config, 378528, scheduler_block_size=CHUNK[3], hash_block_size=64, max_in_flight_tokens=8192
        )

    def run(self, prompt, status=RequestStatus.FINISHED_STOPPED):
        """Returns the tokens that came from the cache."""
        self.count += 1
        request = Request(str(self.count), prompt, SamplingParams(max_tokens=1), None, arrival_time=self.now)
        digest = 0
        for i in range(64, len(prompt) + 1, 64):
            digest = hash((digest, *prompt[i - 64 : i]))
            request.block_hashes.append(digest.to_bytes(32, "big", signed=True))
        self.kv.new_step_starts()
        blocks, hit, request.shared_prefix_boundary = self.kv.get_computed_blocks(request)
        done, first = hit, (hit, blocks)
        while done < len(prompt):
            step = min(4096, len(prompt) - done)
            assert self.kv.allocate_slots(request, step, *first, num_lookahead_tokens=7) is not None
            done, first = done + step, ()
            request.num_computed_tokens = done
            self.kv.new_step_starts()
        request.status = status
        self.kv.free(request)
        self.kv.new_step_starts()
        return hit

    def demoted(self):
        queue = self.kv.block_pool.free_block_queue
        blocks = queue.get_all_free_blocks()
        return sum(b.block_hash is not None for b in blocks[: blocks.index(queue._cached_head)])


@pytest.mark.parametrize("disabled", ["0", "1"])
def test_idle_session_survives_on_the_gpus(monkeypatch, disabled):
    monkeypatch.setenv("SWA_TAIL_DISABLE", disabled)
    gpu = Gpu(monkeypatch, 3000)
    idle = [1] * 60100
    gpu.run(idle)
    for turn in range(60):
        gpu.now += 5
        gpu.run([2] * (10000 + 1000 * turn))
    survived = gpu.run(idle + [3] * 50) == 60100 // CHUNK[3] * CHUNK[3]
    assert survived == (disabled == "0")


@pytest.mark.parametrize("pause, kept", [(31, True), (5, False)])
def test_fork_keeps_an_idle_tail_on_the_gpus(monkeypatch, pause, kept):
    gpu = Gpu(monkeypatch, 9000)
    gpu.run([1] * 60100)
    gpu.now += pause
    gpu.run([1] * 60100 + [2] * 5000)
    assert (gpu.demoted() == 0) == kept


def test_aborted_request_demotes_nothing_on_the_gpus(monkeypatch):
    gpu = Gpu(monkeypatch, 9000)
    gpu.run([1] * 60100)
    gpu.run([1] * 65100, RequestStatus.FINISHED_ABORTED)
    assert gpu.demoted() == 0
    assert gpu.kv.reset_prefix_cache()
    managers = gpu.kv.coordinator.single_type_managers
    assert not any(m._tail_tracker._ends for i, m in enumerate(managers) if i != 3)
