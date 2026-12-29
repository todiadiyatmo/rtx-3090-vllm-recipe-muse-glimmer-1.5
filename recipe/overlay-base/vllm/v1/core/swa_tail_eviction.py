# SPDX-License-Identifier: Apache-2.0
"""Evict the sliding-window blocks a session has moved past before the blocks of idle sessions.

Every prompt leaves the last window of its sliding-window layers in the prefix cache. Once the session
continues, that tail is dead weight, but plain LRU ranks it above idle sessions that are still needed.
This module holds the rules both cache tiers share, and the tracker for the GPU tier. The host-RAM tier
is in vllm/v1/kv_offload/cpu/policies/swa_tail_lru.py. Only the eviction order changes, never a hit.

SWA_TAIL_DISABLE=1  plain LRU in both tiers
SWA_TAIL_IDLE=30    seconds after which the end of a prompt is kept: the next request may be a fork
"""

import os
from time import time

from vllm.v1.core.kv_cache_utils import resolve_block_hashes


def enabled():
    return os.environ.get("SWA_TAIL_DISABLE", "0") != "1"


def idle_seconds():
    return float(os.environ.get("SWA_TAIL_IDLE", "30"))


def is_parked(finished, continued, idle):
    """Whether a prompt that ended at `finished` was idle long enough to keep its tail."""
    return continued - finished >= idle


class SwaTailTracker:
    """Finds the passed tails of one sliding-window KV group when a request ends.

    Retention checkpoints elsewhere in the prompt stay in LRU order: a fork or an edited prompt restarts there.

    Blocks are looked up by hash, so nothing here keeps a block alive. A block that is still referenced
    (this request, a deferred free, a transfer to host RAM) waits in `_pending` until it is free.
    """

    def __init__(self, pool, group_id, block_size, window):
        self._pool = pool
        self._group = [group_id]
        self._block_size = block_size
        self._window_blocks = -(-window // block_size)
        self._idle = idle_seconds()
        self._ends = {}  # hash of the last block of a prompt -> finished at
        self._pending = {}  # block id -> hash it had when it was passed

    def _cached(self, hashes, first, last):
        for i in range(max(first, 0), min(last, len(hashes))):
            if block := self._pool.get_cached_block(hashes[i], self._group):
                yield i, block[0]

    def request_finished(self, request, alignment, completed):
        """`completed` is false for an aborted request, which must not cost the previous turn its tail."""
        size, need = self._block_size, self._window_blocks
        hashes = resolve_block_hashes(request.block_hashes, self._pool.hash_block_size, size)
        prompt = min(request.num_prompt_tokens, len(hashes) * size)
        resend = min(prompt, request.num_prompt_tokens - max(1, self._pool.num_hash_lookahead_tokens))
        ends = {tokens // alignment * alignment for tokens in (resend, prompt)} - {0}
        if not ends:
            return
        live = min(ends) // size - need
        if completed:
            passed, kept, previous, quick = [], set(), 0, False
            for end in range(alignment, min(ends), alignment) if self._ends else ():
                key = hashes[end // size - 1]
                if (finished := self._ends.get(key)) is None:
                    continue
                previous, quick = end, not is_parked(finished, request.arrival_time, self._idle)
                if quick:
                    del self._ends[key]
                    passed.append(end)
                else:
                    kept.update(range(end // size - need, end // size))
            # Where full attention still matched but this group did not. After a quick next turn that is
            # only the end of the last answer; otherwise other sessions may share the prefix up to there.
            junction = request.shared_prefix_boundary // alignment * alignment
            if junction > previous and quick:
                passed.append(junction)
            elif junction:
                kept.update(range(junction // size - need, junction // size))
            for end in passed:
                for i, block in self._cached(hashes, end // size - need, min(end // size, live)):
                    if i not in kept:
                        self._pending[block.block_id] = block.block_hash
        for _, block in self._cached(hashes, live, max(ends) // size):
            self._pending.pop(block.block_id, None)
        now = time()
        for end in ends:
            self._ends[hashes[end // size - 1]] = now
        if len(self._ends) > self._pool.num_gpu_blocks:
            self._ends = {h: t for h, t in self._ends.items() if self._pool.get_cached_block(h, self._group)}

    def demote_free_blocks(self):
        """Move the passed blocks that nothing references any more to the front of the eviction order."""
        if not self._pending:
            return
        free = []
        for block_id, block_hash in list(self._pending.items()):
            block = self._pool.blocks[block_id]
            if block.block_hash == block_hash and block.ref_cnt:
                continue
            del self._pending[block_id]
            if block.block_hash == block_hash:
                free.append(block)
        self._pool.deprioritize_blocks(free)

    def clear(self):
        self._ends.clear()
        self._pending.clear()
