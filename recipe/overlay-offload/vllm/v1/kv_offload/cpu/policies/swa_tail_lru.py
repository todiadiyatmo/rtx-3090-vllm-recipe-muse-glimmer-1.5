# SPDX-License-Identifier: Apache-2.0
"""CPU offload eviction policy for vLLM models that mix full and sliding-window attention.

Every request leaves the last window of its sliding-window layers in host RAM. Once the session moves on,
that tail is dead weight, but plain LRU ranks it above idle sessions that are still needed. This policy
evicts in this order: tails the session has moved past, passed retention checkpoints, everything else by LRU.

A tail that sat idle before the next request continued it is kept, because the prompt may have been forked.
Only the eviction order changes. If the KV group layout is not the expected one, it logs one ERROR and acts as LRU.

The CPU offload spec selects it when the model has both kinds of KV group and no eviction_policy is set.
The rules it shares with the GPU tier, and their switches, are in vllm/v1/core/swa_tail_eviction.py.

SWA_TAIL_FULL_GROUPS     indexes of the full-attention KV groups, comma separated (default: from the spec)
SWA_TAIL_WINDOW=2048     sliding window in tokens
SWA_TAIL_RETENTION=8192  value of --prefix-cache-retention-interval
"""

import logging
import os
from time import monotonic

from vllm.v1.core.swa_tail_eviction import enabled, idle_seconds, is_parked
from vllm.v1.kv_offload.base import get_offload_group_idx
from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy

logger = logging.getLogger("vllm.swa_tail_lru")
TAIL, CHECKPOINT = -2, -1  # ranks below every LRU rank


def default_policy(groups):
    """The policy name for these offloaded KV groups: this policy, or "lru" when it has nothing to do."""
    full = tuple(g.group_id for g in groups if g.sliding_window_size_in_chunks is None)
    if not enabled() or not full or len(full) == len(groups):
        return "lru"
    name = f"{SwaTailLRUCachePolicy.__name__}{list(full)}"
    policy = type(name, (SwaTailLRUCachePolicy,), {"full_groups": full})
    CachePolicyFactory._registry[name] = lambda: policy
    return name


class SwaTailLRUCachePolicy(LRUCachePolicy):
    full_groups = ()

    def __init__(self, cache_capacity):
        super().__init__(cache_capacity)
        env = os.environ.get
        groups = env("SWA_TAIL_FULL_GROUPS")
        self._full = {int(x) for x in groups.split(",") if x} if groups else set(self.full_groups)
        self._window = int(env("SWA_TAIL_WINDOW", "2048"))
        self._retention = int(env("SWA_TAIL_RETENTION", "8192"))
        self._idle = idle_seconds()
        self._active = None  # None: layout not confirmed yet, False: plain LRU
        self._requests = {}  # req_id -> (first seen, {key: end position})
        self._tails = {}  # full-attention key at the end of a prompt -> (finished at, {tail key: end position})

    def _positions(self, req_context):
        return self._requests.setdefault(req_context.req_id, (monotonic(), {}))[1]

    def insert(self, key, chunk, position, req_context):
        super().insert(key, chunk, position, req_context)
        pos = self._positions(req_context)
        if position is not None:
            pos[key] = position

    def on_request_access(self, keys, positions, req_context):
        keys = list(keys)
        super().on_request_access(keys, positions, req_context)
        self._positions(req_context).update((k, positions[k]) for k in keys if k in positions)

    def _check_layout(self, groups):
        """Full attention covers the prompt from the first chunk without gaps. A partial offer proves nothing."""
        end = max(max(v.values()) for v in groups.values())
        if end < 4 * self._window:
            return
        dense = {
            g
            for g, v in groups.items()
            if len(v) >= 16 and len(v) * min(v.values()) == max(v.values()) > end - self._window
        }
        if dense - self._full:
            self._active = False
            logger.error(
                "KV groups %s hold the full prompt but SWA_TAIL_FULL_GROUPS is %s; using plain LRU",
                sorted(dense - self._full),
                sorted(self._full),
            )
        elif self._active is None and self._full and self._full <= dense and len(groups) > len(self._full):
            self._active = True
            logger.info("swa_tail_lru active: full=%s groups=%s idle=%gs", sorted(self._full), sorted(groups), self._idle)

    def on_request_finished(self, keys, reused_keys, req_context):
        super().on_request_finished(keys, reused_keys, req_context)
        now = monotonic()
        start, pos = self._requests.pop(req_context.req_id, (now, {}))
        if not pos or self._active is False:
            return
        groups = {}
        for k in keys:
            if k in pos:
                groups.setdefault(get_offload_group_idx(k), {})[k] = pos[k]
        if not groups:
            return
        self._check_layout(groups)
        full = {k: p for g in self._full for k, p in groups.get(g, {}).items()}
        if not self._active or not full:
            return
        anchor = max(full, key=full.__getitem__)
        end = full[anchor]
        swa = {k: p for g, v in groups.items() if g not in self._full for k, p in v.items()}
        tail = {k: p for k, p in swa.items() if p > end - self._window}
        passed = {k: p for k, p in swa.items() if k not in tail}
        parked = set()
        for k in full:
            if k == anchor or (old := self._tails.get(k)) is None:
                continue
            finished, old_tail = old
            if is_parked(finished, start, self._idle):
                parked.update(old_tail)
                continue
            del self._tails[k]
            passed.update((o, p) for o, p in old_tail.items() if o not in tail)
        for k, p in passed.items():
            is_checkpoint = (-p) % self._retention < self._window
            if k not in parked:
                self._demote(k, CHECKPOINT if is_checkpoint else TAIL)
        if anchor in self.chunks:
            self._tails[anchor] = (now, tail)
        self._update_recency(tail)

    def _demote(self, key, tier):
        if key not in self.chunks:
            return
        self._next_rank += 1
        rank = self._ranks[key] = (tier, self._next_rank)
        retained = self._evictable.get(key)
        if retained is not None:
            self._indexes[retained].discard(key)
            self._indexes[retained].add(key, rank)

    def remove(self, key):
        super().remove(key)
        self._tails.pop(key, None)

    def evict(self, n, protected):
        evicted = super().evict(n, protected)
        for k, _ in evicted or ():
            self._tails.pop(k, None)
        return evicted

    def clear(self):
        super().clear()
        self._requests.clear()
        self._tails.clear()
