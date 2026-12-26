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
| `tool_parsers/muse_glimmer_tool_parser.py` | Requests that force a tool with `tool_choice` are constrained to the model's call format | Pull request 77307, open |

## `overlay-int8`: the `int8` base

| File | Change | Origin |
|---|---|---|
| `model_executor/kernels/linear/int8/humming.py` | vLLM selects the Humming kernel for W8A8 layers but gives it no input format, so it computes with 16-bit activations. This passes the INT8 one, and refuses asymmetric activations | This repository |

## `overlay-offload`: the offload profiles

| Files | Change | Origin |
|---|---|---|
| `offloading/{config,worker}.py`, `kv_offload/{base,config,file_mapper}.py`, `kv_offload/cpu/spec.py`, `kv_offload/cpu/endpoints/local.py`, `kv_offload/cpu/platforms/{base,cuda}.py`, `kv_offload/tiering/spec.py` | A host slot is sized for one KV group instead of all of them. For this model that is 13 layers instead of 52, so the same RAM holds more tokens | Pull request 56953, open |

- Pull request 77307:
  https://github.com/vllm-project/vllm/pull/77307
- Pull request 56953:
  https://github.com/vllm-project/vllm/pull/56953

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
(cd recipe/overlay-int8 && sha256sum -c SHA256SUMS)
```
