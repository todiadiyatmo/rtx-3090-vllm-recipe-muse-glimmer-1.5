# Muse Glimmer 1.5 30B on 4× or 2× RTX 3090

![Muse Glimmer 1.5 30B on 4× RTX 3090: config, hardware, prefill speed, KV cache tiers, resume time and decode speed with a BF16 and an FP8 KV cache, and the W4 checkpoint on two GPUs](docs/img/summary.svg)

Docker Compose recipes for **Muse Glimmer 1.5 30B** (dense, 13 global and 39 sliding-window layers, text and images) on 24 GiB Ampere GPUs (**4× RTX 3090**, or **2×** with a 4-bit checkpoint, PCIe, no NVLink) with vLLM nightly `c389fd6fa`. A few patched vLLM files are mounted over the official image, so there is nothing to build.

- **Start with Humming kernels, offload and a BF16 KV cache.** It reads a new 43,000-token prompt in **13.3 s** and decodes 236 tok/s on code with one session, at 225 W per card.
- **Need more room? Use the FP8 KV cache profile.** It holds **81% more tokens** on the GPUs, 2.07 instead of 1.14 million, at the same prompt and decode speed in our test.
- **Marlin kernels are also there.** At 225 W they decode at the same speed, but take about 35% longer to read a new prompt.
- **Use an offload profile for agents and long chats.** It adds a second KV cache tier in host RAM. A 110,000-token session that the GPUs had dropped answered again in about **0.6 s** instead of 65 s.
- **Two GPUs are enough for the [W4 checkpoint](#two-gpus).** It decodes 182 tok/s on code with one session and holds 2.08 million KV tokens. A new prompt takes twice as long to read.
- **All profiles use the DFlash-2 drafter** and FlashInfer on the global layers.

## Recipe

This section is for four GPUs. For two, see [Two GPUs](#two-gpus).

Download the model and the drafter, about 35 GB:

```bash
hf download mph/Muse-Glimmer-1.5-30B-MXFP8 \
  --revision c8fda796f6ab560ed7468cb689fafdddb0439d33 --local-dir models/Muse-Glimmer-1.5-30B-MXFP8
hf download nchapman/Muse-Glimmer-1.5-30B-DFlash2-W4A16-HGPTQ \
  --revision 5d3903d44e132335de602e53be022ca37e27a3c3 --local-dir models/Muse-Glimmer-1.5-30B-DFlash2-W4A16-HGPTQ
```

Copy `.env.example` to `.env`, set `VLLM_API_KEY`, and start one profile from the repository root:

```bash
profile=humming-offload-dflash

docker compose --project-directory "$PWD" --env-file .env \
  -f recipe/muse-glimmer-1.5-30b-tp4-base.yml \
  -f recipe/muse-glimmer-1.5-30b-tp4-$profile.yml up -d
```

| Profile | Kernel | KV cache | Extra host RAM | Use it for |
|---|---|---|---:|---|
| [`humming-offload-dflash`](recipe/muse-glimmer-1.5-30b-tp4-humming-offload-dflash.yml) | Humming | BF16 | 48 GiB | Agents and long prompts. Start here |
| [`humming-offload-kvfp8-dflash`](recipe/muse-glimmer-1.5-30b-tp4-humming-offload-kvfp8-dflash.yml) | Humming | FP8 | 48 GiB | More or longer sessions at once |
| [`marlin-offload-dflash`](recipe/muse-glimmer-1.5-30b-tp4-marlin-offload-dflash.yml) | Marlin | BF16 | 48 GiB | Same decode speed, slower prompts. If Humming does not work for you |
| [`humming-dflash`](recipe/muse-glimmer-1.5-30b-tp4-humming-dflash.yml) | Humming | BF16 | none | Long prompts, little host RAM |
| [`marlin-dflash`](recipe/muse-glimmer-1.5-30b-tp4-marlin-dflash.yml) | Marlin | BF16 | none | Short sessions, little host RAM |

Every profile in this table is used with [`base`](recipe/muse-glimmer-1.5-30b-tp4-base.yml), which holds the checkpoint, the image, the mounts and the common options. The base has no drafter and no offload, and is not meant to run alone.

### KV offload

![What each KV cache tier stores](docs/img/offload.svg)

| KV cache | Tier 1: GPUs | Tier 2: 48 GiB of host RAM | Total, at most |
|---|---:|---:|---:|
| BF16 | 1,144,179 tokens | 1,884,291 tokens | 3,028,470 tokens |
| FP8 | 2,071,942 tokens | 3,671,891 tokens | 5,743,833 tokens |

- **It makes resuming fast.** When the GPUs drop an idle session, tier 2 still has it: a 110,000-token session starts in about 0.6 s instead of 65 s.
- **It does not let more tokens run at once.** Tier 1 sets that.
- **The tiers overlap.** Finished blocks are copied to tier 2 while they are still in tier 1, so some tokens are in both. The total is an upper limit: the real capacity is between tier 2 alone and the total. Offload keeps more sessions than the GPUs alone only when tier 2 is the larger one. That is why the default is 48 GiB.
- **Sizing:** with a BF16 KV cache a token takes 26,624 bytes of host RAM for the global layers, so 48 GiB holds about 16 sessions of 110,000 tokens. FP8 takes half of that. Change it with `OFFLOAD_GIB`. The RAM is pinned. 60 GiB also ran, and left at least 23 GiB available on a host with 160 GB.
- **Idle sessions stay longer.** Every profile uses a custom [eviction order](#eviction), so old sliding-window blocks do not push idle sessions out of GPU memory or host RAM.
- **Checkpoints:** the sliding-window layers can only restart where their last 2,048 tokens were kept. Every profile keeps a checkpoint every 8,192 tokens (`--prefix-cache-retention-interval 8192`), so an edited or branched prompt restarts from the nearest one.

Time to first token with offload. Measured with Marlin, nightly `5abeebdb`, 32 GiB and an MXFP8 drafter:

| Request | Time | Tokens from cache |
|---|---:|---:|
| 110,000-token session, computed again | 63 to 66 s | 0 |
| The same session, from host RAM | 0.5 to 0.6 s | all |
| Four such sessions at once, from host RAM | 0.6 to 1.3 s | all |
| Edit near the end of that session | 2.3 to 2.4 s | 106,496 |
| New branch from the middle, about 59,000 tokens | 1.5 to 1.6 s | 57,344 |

### Eviction

Every turn leaves a 2,048-token sliding-window tail in the KV cache. Once a session moves to the next turn, its previous tail is dead weight—yet plain LRU treats those new leftovers as fresh and evicts idle sessions instead.

The [overlays](recipe/OVERLAYS.md) change the eviction order in both tiers: **evict dead sliding-window tails from earlier turns first, and keep idle sessions.** GPU memory is covered in every profile, and host RAM in every offload profile. There is nothing to configure.

Host RAM: time to first token when resuming after five other sessions write ~474K–500K new tokens and the GPU cache is cleared (4 GPUs, Humming, 48 GiB offload, `--max-num-seqs` 6 on BF16 / 8 on FP8):

| Resumed session | BF16, LRU | BF16, this order | FP8, LRU | FP8, this order |
|---|---:|---:|---:|---:|
| Idle (~114,600 tokens) | 38.8 s | **0.61 s** | 38.8 to 38.9 s | **0.53 to 0.58 s** |
| Idle (~57,000 tokens) | 17.9 s | **0.30 s** | 18.0 to 18.1 s | **0.26 to 0.38 s** |
| Fork parent, branched after 32 s (~57,000 tokens) | 17.9 s | **0.28 s** | 18.0 s | **0.26 to 0.28 s** |
| Fork parent, branched after 5 s (~57,000 tokens) | 17.9 s | 2.8 s | 18.1 s | 2.8 to 18.0 s |

GPU memory: the same test without offload and without clearing the cache (4 GPUs, Humming, FP8 KV cache, 2,430,548 tokens of tier 1, `--max-num-seqs` 8):

| Resumed session | LRU | This order |
|---|---:|---:|
| Idle (~114,700 tokens) | 38.3 s | **0.50 s** |
| Idle (~57,000 tokens) | 17.8 s | **0.23 s** |
| Fork parent, branched after 32 s (~57,000 tokens) | 17.8 s | **0.22 s** |
| Fork parent, branched after 5 s (~57,000 tokens) | 17.8 s | 2.7 s |

- **Fork protection (`SWA_TAIL_IDLE=30`):** if a prompt sits idle for 30+ seconds before the next request continues it, its tail is kept so a branched session's parent can still resume.
- **Safe fallback:** the global-attention group is read from the model. If the blocks in host RAM do not match it, the server logs one error and uses plain LRU there.
- **Plain LRU:** set `SWA_TAIL_DISABLE=1`.
- **Not measured:** the Marlin and two-GPU profiles, and GPU memory with a BF16 KV cache.

### Choices

**KV cache: BF16 or FP8.** FP8 applies to the 13 global layers, which hold most of the cache. The sliding-window layers and the drafter stay BF16, because vLLM's Triton backend refuses an FP8 cache on the RTX 3090. It needs no patch beyond the ones every profile already mounts. The speeds are under [Throughput](#throughput).

- **Same in our test:** prompt speed, and decode speed with short prompts.
- **Slower with FP8:** the first token of a short prompt, 0.13 s instead of 0.07 s with one session and 0.36 s instead of 0.18 s with six. At 87,000 tokens of context FP8 decoded 147 tok/s instead of 159, which is within the noise.

BF16 is the default.

**Kernel: Humming or Marlin for the MXFP8 layers.** The drafter stays on Marlin in both. Measured at 225 W per card with 48 GiB of offload, in the order Marlin, Humming, Marlin. The Marlin column is the mean of its two runs:

| | Humming | Marlin | Humming vs Marlin |
|---|---:|---:|---:|
| New prompt, 43,000 tokens | **13.2 s** | 18.0 s | 27% less time |
| New prompt, 87,000 tokens | **28.1 s** | 37.8 s | 26% less time |
| Decode, 1 session, code / prose | 216.0 / 123.7 tok/s | 221.7 / 124.8 tok/s | equal |
| Decode, 4 sessions, code / prose | 159.3 / 88.9 tok/s | 156.8 / 85.9 tok/s | equal |
| Decode, 6 sessions, code / prose | 124.3 / 70.3 tok/s | 125.7 / 71.6 tok/s | equal |

The decode differences are 1 to 3% in both directions, below the 11% that repeated runs can differ.

Humming compiles its kernels on the first start and keeps them in `cache/humming`.

**Attention: FlashInfer for the global layers, Triton for the sliding-window layers.** One session, Marlin, NVFP4 drafter:

| Global / sliding-window layers | Decode at 43,000 tokens | Decode at 87,000 tokens | KV cache on the GPUs |
|---|---:|---:|---:|
| FlashAttention (vLLM default) | 117 tok/s | not measured | 1,210,189 tokens |
| **FlashInfer / Triton** | **154 tok/s** | **139 tok/s** | 1,133,177 tokens |
| FlashInfer / FlashAttention | 149 tok/s | not measured | 1,136,844 tokens |

With short prompts the three are equal within the noise of the test.

**Drafter: DFlash-2 W4A16 with 7 draft tokens.** Compared with Meta's NVFP4 drafter it was 3 to 7% faster on the default attention backend, and between 2% slower and 4% faster on this one. Both differences are inside the noise of about 11%. The checkpoint has no MTP head.

These choices were measured with nightly `5abeebdb` and an MXFP8 drafter:

- **7 draft tokens, not 15.** With one session, 15 was 11% slower on prose and 2% faster on code. With six sessions it was 41 to 46% slower.
- **4,096 tokens per step.** 8,192 did not prefill faster, held 18% fewer KV tokens, and made running sessions wait twice as long during a large prefill.

**No HiSparse.** vLLM supports it only for models with sparse attention. The layers of this model are dense.

### Checkpoints

| Checkpoint | Used as |
|---|---|
| [`mph/Muse-Glimmer-1.5-30B-MXFP8`](https://huggingface.co/mph/Muse-Glimmer-1.5-30B-MXFP8) | Model, four GPUs |
| [`GuilhermeCBR/Muse-Glimmer-1.5-30B-W4`](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-W4) | Model, two GPUs |
| [`nchapman/Muse-Glimmer-1.5-30B-DFlash2-W4A16-HGPTQ`](https://huggingface.co/nchapman/Muse-Glimmer-1.5-30B-DFlash2-W4A16-HGPTQ) | DFlash-2 drafter |

### Settings

Set these in `.env`. Only `VLLM_API_KEY` is required:

| Variable | Default | Meaning |
|---|---|---|
| `VLLM_API_KEY` | required | API key of the server |
| `MODEL_DIR` | `./models/Muse-Glimmer-1.5-30B-MXFP8` | Model checkpoint, four GPUs |
| `W4_MODEL_DIR` | `./models/Muse-Glimmer-1.5-30B-W4` | Model checkpoint, two GPUs |
| `DRAFT_DIR` | `./models/Muse-Glimmer-1.5-30B-DFlash2-W4A16-HGPTQ` | Drafter checkpoint |
| `HOST_IP`, `HOST_PORT` | `127.0.0.1`, `8000` | Published address |
| `SERVED_MODEL_NAME` | `muse-glimmer-1.5-30b` | Model name in the API |
| `MAX_MODEL_LEN` | `378528` | Context length |
| `MAX_NUM_BATCHED_TOKENS` | `4096` | Tokens per engine step |
| `GPU_MEMORY_UTILIZATION` | `0.92` | Share of each GPU |
| `OFFLOAD_GIB` | `48` | Offload profiles only: host RAM for the KV cache |
| `NCCL_P2P_DISABLE` | `0` | Set to `1` without a P2P-capable driver |
| `VLLM_IMAGE` | pinned nightly | Another image needs new overlays, see [Porting](recipe/OVERLAYS.md#porting-to-another-nightly) |

The chat template accepts the reasoning efforts `low`, `medium`, `high` and `xhigh`, and rejects others. It uses `xhigh` when a request does not set one.

**No date in the prompt.** The model's chat template writes the server's current date at the start of every prompt. When the date changes, no cached prefix matches any more, on the GPUs or in host RAM, and every open session is computed again. The recipes set `current_date` to an empty string, which removes that line. A client that needs it can send `"chat_template_kwargs": {"current_date": "2026-12-31"}`, or put the date in its latest message.

## Two GPUs

[`GuilhermeCBR/Muse-Glimmer-1.5-30B-W4`](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-W4) keeps the MLP and attention weights in 4 bits and the output head and vision tower in 8, with 16-bit activations. It takes 18 GB instead of 32. Download it and the drafter:

```bash
hf download GuilhermeCBR/Muse-Glimmer-1.5-30B-W4 \
  --revision b85be8985db70c2bceec0391f84347636f410851 --local-dir models/Muse-Glimmer-1.5-30B-W4
hf download nchapman/Muse-Glimmer-1.5-30B-DFlash2-W4A16-HGPTQ \
  --revision 5d3903d44e132335de602e53be022ca37e27a3c3 --local-dir models/Muse-Glimmer-1.5-30B-DFlash2-W4A16-HGPTQ
```

Copy `.env.example` to `.env`, set `VLLM_API_KEY`, and start it on GPUs 0 and 1:

```bash
docker compose --project-directory "$PWD" --env-file .env \
  -f recipe/muse-glimmer-1.5-30b-tp2-w4-base.yml \
  -f recipe/muse-glimmer-1.5-30b-tp2-w4-kvfp8-dflash.yml up -d
```

The profile uses Marlin kernels, an FP8 KV cache on the global layers, the DFlash-2 drafter and no offload. Measured like the four-GPU table under [Throughput](#throughput), at 225 W per card, one run:

| | W4, 2 GPUs | MXFP8, 4 GPUs, KV cache FP8 |
|---|---:|---:|
| Decode, 1 session, code / prose | 181.9 / 99.8 | 240.0 / 131.1 |
| Decode, 4 sessions | 121.2 / 65.2 | 162.2 / 87.8 |
| Decode, 6 sessions | 96.1 / 52.4 | 135.2 / 70.4 |
| New prompt, 43,000 tokens | 26.7 s | 13.3 s |
| New prompt, 87,000 tokens | 56.8 s | 28.2 s |
| KV cache on the GPUs | 2,077,393 tokens | 2,071,942 tokens |

- **First start:** 165 seconds from a clean clone with empty compile caches. Text, tool calls and images work.
- **Not tested:** offload to host RAM with two GPUs.
- **Licence:** the checkpoint is published under Apache 2.0. Its author notes that the calibration data includes a dataset under CC-BY-NC-4.0 and asks you to check the licences of the data before commercial use.

## Throughput

Humming at **225 W per card** with `OFFLOAD_GIB=48`. Decode is in tokens per second per session, code / prose: 378,528-token context, 800 output tokens, temperature 0, low reasoning effort. Measured in the order BF16, FP8, BF16. The BF16 column is the mean of its two runs:

| | KV cache BF16 | KV cache FP8 |
|---|---:|---:|
| Decode, 1 session | 235.9 / 121.7 | 240.0 / 131.1 |
| Decode, 4 sessions | 164.7 / 88.1 | 162.2 / 87.8 |
| Decode, 6 sessions | 133.1 / 70.4 | 135.2 / 70.4 |
| Decode at 43,000 tokens of context, 1 session | 163 | 167 |
| Decode at 87,000 tokens of context, 1 session | 159 | 147 |
| New prompt, 43,000 tokens | 13.3 s | 13.3 s |
| New prompt, 87,000 tokens | 28.3 s | 28.2 s |
| First token, prompt still cached on the GPUs | 0.2 to 0.4 s | 0.2 to 0.4 s |
| **KV cache on the GPUs** | 1,144,179 tokens | **2,071,942 tokens** |

Repeated runs differ by up to 11%, so the two decode at the same speed. For Humming against Marlin in one run, see [Choices](#choices).

### 200 W and 225 W

With a BF16 KV cache. The columns come from separate test runs. `OFFLOAD_GIB` was 48, and 60 for Marlin at 200 W:

| | Humming, 225 W | Marlin, 225 W | Humming, 200 W | Marlin, 200 W |
|---|---:|---:|---:|---:|
| 1 session | 221.7 / 128.4 | 221.7 / 124.8 | 162.7 / 95.5 | 172.2 / 97.1 |
| 4 sessions | 157.7 / 87.8 | 156.8 / 85.9 | 114.8 / 64.5 | 126.1 / 72.4 |
| 6 sessions | 123.9 / 69.3 | 125.7 / 71.6 | 97.2 / 52.4 | not measured / 58.4 |
| New prompt, 43,000 tokens | **13.4 s** | 18.0 s | 17.7 s | 23.6 s |
| New prompt, 87,000 tokens | **28.4 s** | 37.8 s | 38.0 s | 47.4 s |

**The power limit matters.** With Humming, 225 W per card was 27 to 37% faster than 200 W, with GPU temperatures up to 71 °C. The two limits were measured once each, one after the other.

At 225 W the two kernels decode at the same speed. At 200 W Humming was 4 to 11% slower with four and six sessions, but that did not repeat at 225 W.

The Marlin prompt times at 200 W were measured with the NVFP4 drafter.

**Checks**

- Text, streamed tool calls, images and the `low` to `xhigh` reasoning efforts work.
- Six sessions of up to 144,000 tokens lost none of their 42 cached contexts, with Humming and offload.
- `humming-dflash`, without offload, holds 1,367,880 KV tokens.
- **Not tested:** `marlin-dflash` on a GPU with this nightly.

## System requirements

| Requirement | Details |
|---|---|
| GPUs | 4× RTX 3090 24 GiB, PCIe, or 2× with the W4 checkpoint |
| Host RAM | Offload pins `OFFLOAD_GIB`, 48 GiB by default, on top of what vLLM itself uses |
| Disk | About 35 GB for the checkpoints, or 20 GB for two GPUs, plus the container image and compile caches |
| Software | Docker Engine, Compose v2, NVIDIA Container Toolkit |
| Optional | GPU P2P through a patched driver |

## Overlays

The Compose files mount these files read-only over the copies in the image. Paths are relative to `vllm/`.

**[`overlay-base`](recipe/overlay-base/): every profile, seven files**

| File | What it does | Origin |
|---|---|---|
| `v1/attention/backends/flashinfer.py` | Lets FlashInfer run with the DFlash drafter, whose padding rows it otherwise rejects | This repository |
| `model_executor/parameter.py`<br>`model_executor/layers/quantization/compressed_tensors/transform/module.py` | Load the W4A16 drafter, which uses Hadamard transforms, on more than one GPU | This repository |
| `v1/core/swa_tail_eviction.py` (new)<br>`v1/core/single_type_kv_cache_manager.py` | The [eviction order](#eviction) in GPU memory | This repository |
| `v1/core/single_type_kv_cache_manager.py` (also in the row above) | Keeps the drafter's cache usable when the next request shares a prefix but is shorter | [PR 78095](https://github.com/vllm-project/vllm/pull/78095) |
| `tool_parsers/muse_glimmer_tool_parser.py` | Constrains requests that force a tool with `tool_choice` to the model's call format | [PR 77307](https://github.com/vllm-project/vllm/pull/77307) |
| `tool_parsers/muse_tool_parser.py`<br>`tool_parsers/muse_glimmer_tool_parser.py` (also in the row above) | Keeps string tool arguments as strings when they look like JSON | [PR 76574](https://github.com/vllm-project/vllm/pull/76574) |

**[`overlay-offload`](recipe/overlay-offload/): the offload profiles, eleven more files**

| File | What it does | Origin |
|---|---|---|
| `distributed/kv_transfer/kv_connector/v1/offloading/{config,worker}.py`<br>`v1/kv_offload/{base,config,file_mapper}.py`<br>`v1/kv_offload/cpu/spec.py`<br>`v1/kv_offload/cpu/endpoints/local.py`<br>`v1/kv_offload/cpu/platforms/{base,cuda}.py`<br>`v1/kv_offload/tiering/spec.py` | Size a host RAM slot for one KV group instead of all of them, so the same RAM holds more tokens | [PR 56953](https://github.com/vllm-project/vllm/pull/56953) |
| `v1/kv_offload/cpu/policies/swa_tail_lru.py` (new)<br>`v1/kv_offload/cpu/spec.py` (also in the row above) | The [eviction order](#eviction) in host RAM | This repository |

All four pull requests are open. [`recipe/OVERLAYS.md`](recipe/OVERLAYS.md) has the details, the eviction settings, checksums and porting steps.

- `tests/run.sh` checks the overlays, the options and the checkpoints inside the image, without a GPU.
- `tools/port.sh <image>` merges the overlays into another nightly and lists the conflicts.

## Acknowledgements

- [Meta](https://huggingface.co/meta-models) for the model and the original drafter, [mph](https://huggingface.co/mph) for the MXFP8 checkpoint, [GuilhermeCBR](https://huggingface.co/GuilhermeCBR) for the W4 checkpoint, and [nchapman](https://huggingface.co/nchapman) for the W4A16 drafter.
- [vLLM](https://github.com/vllm-project/vllm) and the authors of the pull requests listed in the overlay notes.

## License

MIT ([`LICENSE`](LICENSE)). The files under `recipe/overlay-base/` and `recipe/overlay-offload/` are modified vLLM source and stay under the Apache License 2.0. Model weights and the container image are not distributed here.
