# Overlays: patched vLLM files for nightly `c389fd6fa`

The Compose files mount these files read-only over the copies inside
`vllm/vllm-openai:nightly-c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247` (Python 3.14). There is no image to build. Paths mirror
the package: `vllm/...` here is `/usr/local/lib/python3.14/dist-packages/vllm/...` in the image.
All files are under the Apache License 2.0. See `LICENSE` and `NOTICE` in each directory.

## `overlay-base`: every profile

| File | Change | Origin |
|---|---|---|
| `v1/attention/backends/flashinfer.py` | FlashInfer rejects a batch whose KV length is shorter than the query. With DFlash, padding rows are. Their length is raised for that check only, because attention reads the page tables | This repository |
| `model_executor/layers/quantization/compressed_tensors/transform/module.py`, `model_executor/parameter.py` | The W4A16 drafter uses Hadamard transforms in blocks of 64, which vLLM refuses with tensor parallelism. They are allowed when each GPU holds whole blocks | This repository |
| `v1/core/swa_tail_eviction.py` | A new file: the eviction rules for passed sliding-window tails, shared by GPU memory and host RAM, and the tracker for GPU memory | This repository |
| `v1/core/single_type_kv_cache_manager.py` | Calls that tracker when a request ends, and moves the passed blocks to the front of the eviction order with vLLM's own `deprioritize_blocks` | This repository |
| `v1/core/single_type_kv_cache_manager.py` | Also keeps the drafter blocks that a shorter request sharing the same prefix reads, so that request still hits the cache | Pull request 78095, open |
| `tool_parsers/muse_glimmer_tool_parser.py` | Requests that force a tool with `tool_choice` are constrained to the model's call format | Pull request 77307, open |
| `tool_parsers/muse_tool_parser.py`, `tool_parsers/muse_glimmer_tool_parser.py` | Tool arguments declared as strings stay strings. Without it, a value that looks like JSON, such as the contents of `package.json` or `1.10`, reaches the client as an object or a number | Pull request 76574, open |

## `overlay-offload`: the offload profiles

| Files | Change | Origin |
|---|---|---|
| `offloading/{config,worker}.py`, `kv_offload/{base,config,file_mapper}.py`, `kv_offload/cpu/spec.py`, `kv_offload/cpu/endpoints/local.py`, `kv_offload/cpu/platforms/{base,cuda}.py`, `kv_offload/tiering/spec.py` | A host slot is sized for one KV group instead of all of them. For this model that is 13 layers instead of 52, so the same RAM holds more tokens | Pull request 56953, open |
| `kv_offload/cpu/policies/swa_tail_lru.py` | A new file: the same eviction rules for host RAM. It needs `swa_tail_eviction.py` from `overlay-base` | This repository |
| `kv_offload/cpu/spec.py` | Also selects that policy when the model has both full and sliding-window attention and no `eviction_policy` is set | This repository |

- Pull request 76574:
  https://github.com/vllm-project/vllm/pull/76574
- Pull request 77307:
  https://github.com/vllm-project/vllm/pull/77307
- Pull request 78095:
  https://github.com/vllm-project/vllm/pull/78095
- Pull request 56953:
  https://github.com/vllm-project/vllm/pull/56953

## Eviction settings

No profile needs any. These environment variables change the default:

| Variable | Default | Effect |
|---|---|---|
| `SWA_TAIL_DISABLE` | `0` | `1` uses vLLM's LRU order in GPU memory and in host RAM |
| `SWA_TAIL_IDLE` | `30` | Seconds after which the end of a prompt is kept when the next request continues it |
| `SWA_TAIL_FULL_GROUPS` | from the model | Indexes of the full-attention KV groups, for host RAM only |

## Porting to another nightly

```bash
docker pull <new image>
tools/port.sh <new image>
```

`tools/port.sh` merges each file with the new image's copy and writes the result to `tmp/port`. It lists the files that
merged, that conflict, that moved, and that upstream no longer needs. Fix those, copy the result over `recipe/`, set the
new image in the base Compose file and run `tests/run.sh`. Then boot it: the tests do not use a GPU.

## Checksums

Each overlay has `SHA256SUMS` for its own files and `STOCK_SHA256SUMS` for the stock files they replace.

```bash
(cd recipe/overlay-base && sha256sum -c SHA256SUMS)
(cd recipe/overlay-offload && sha256sum -c SHA256SUMS)
```
