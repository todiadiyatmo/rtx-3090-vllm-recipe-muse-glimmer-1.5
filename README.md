# Muse Glimmer 1.5 30B on 4× RTX 3090

![Muse Glimmer 1.5 30B on 4× RTX 3090: config, hardware, prefill speed of INT8 and MXFP8, KV cache tiers, resume time and decode speed](docs/img/summary.svg)

Docker Compose recipes for **Muse Glimmer 1.5 30B** (dense, 13 global and 39 sliding-window layers, text and images) on four 24 GiB Ampere GPUs (**4× RTX 3090**, PCIe, no NVLink) with vLLM nightly `c389fd6fa`. A few patched vLLM files are mounted over the official image, so there is nothing to build.

- **Two checkpoints, one base file each.** The INT8 one reads new prompts 20 to 22% faster than MXFP8: **3,959 tok/s** instead of 3,240 at 43,000 tokens, or 10.9 s instead of 13.3 s. It decodes 1 to 10% faster.
- **Start with MXFP8 and Humming.** It is the better tested of the two. Marlin kernels are also there: they read prompts slower and decode about 10% faster with four to six sessions.
- **Use an offload profile for agents and long chats.** It adds a second KV cache tier in host RAM. A 110,000-token session that the GPUs had dropped answered again in about **0.6 s** instead of 65 s.
- **All profiles use the DFlash-2 drafter** and FlashInfer on the global layers.

## Recipe

Download a model and the drafter, about 35 GB:

```bash
hf download mph/Muse-Glimmer-1.5-30B-MXFP8 \
  --revision c8fda796f6ab560ed7468cb689fafdddb0439d33 --local-dir models/Muse-Glimmer-1.5-30B-MXFP8
hf download nchapman/Muse-Glimmer-1.5-30B-DFlash2-W4A16-HGPTQ \
  --revision 5d3903d44e132335de602e53be022ca37e27a3c3 --local-dir models/Muse-Glimmer-1.5-30B-DFlash2-W4A16-HGPTQ
```

For the INT8 model, download this instead of the first one:

```bash
hf download todiadiyatmo/muse-glimmer-1.5-ampere \
  --revision 1a7883c225151a7650fc72e8c5a596f379df33ea --local-dir models/muse-glimmer-1.5-ampere
```

Copy `.env.example` to `.env`, set `VLLM_API_KEY`, and start one profile from the repository root:

```bash
base=fp8 profile=humming-offload-dflash     # or: base=int8 profile=int8-offload-dflash

docker compose --project-directory "$PWD" --env-file .env \
  -f recipe/muse-glimmer-1.5-30b-tp4-base-$base.yml \
  -f recipe/muse-glimmer-1.5-30b-tp4-$profile.yml up -d
```

| Base | Profile | Kernel | Extra host RAM | Use it for |
|---|---|---|---:|---|
| `fp8` | [`humming-offload-dflash`](recipe/muse-glimmer-1.5-30b-tp4-humming-offload-dflash.yml) | Humming | 48 GiB | Agents and long prompts. Start here |
| `fp8` | [`marlin-offload-dflash`](recipe/muse-glimmer-1.5-30b-tp4-marlin-offload-dflash.yml) | Marlin | 48 GiB | Several sessions that write long answers |
| `fp8` | [`humming-dflash`](recipe/muse-glimmer-1.5-30b-tp4-humming-dflash.yml) | Humming | none | Long prompts, little host RAM |
| `fp8` | [`marlin-dflash`](recipe/muse-glimmer-1.5-30b-tp4-marlin-dflash.yml) | Marlin | none | Short sessions, little host RAM |
| `int8` | [`int8-offload-dflash`](recipe/muse-glimmer-1.5-30b-tp4-int8-offload-dflash.yml) | Humming | 48 GiB | The fastest prompts |

Use a profile only with the base in its row. A base holds the checkpoint, the image, the mounts and the common options: [`base-fp8`](recipe/muse-glimmer-1.5-30b-tp4-base-fp8.yml) and [`base-int8`](recipe/muse-glimmer-1.5-30b-tp4-base-int8.yml). It has no drafter and no offload, and is not meant to run alone.

### KV offload

![What each KV cache tier stores](docs/img/offload.svg)

The offload profiles hold 1,144,179 tokens on the GPUs (tier 1) and about 1.88 million in 48 GiB of RAM (tier 2).

- **It makes resuming fast.** When the GPUs drop an idle session, tier 2 still has it: a 110,000-token session starts in about 0.6 s instead of 65 s.
- **It does not let more tokens run at once.** Tier 1 sets that.
- **The tiers overlap.** Finished blocks are copied to tier 2 while they are still in tier 1, so do not add the two numbers. Offload keeps more sessions than the GPUs alone only when tier 2 is the larger one. That is why the default is 48 GiB.
- **Sizing:** a token takes 26,624 bytes of host RAM for the global layers, so 48 GiB holds about 16 sessions of 110,000 tokens. Change it with `OFFLOAD_GIB`. The RAM is pinned. 60 GiB also ran, and left at least 23 GiB available on a host with 160 GB.
- **Checkpoints:** the sliding-window layers can only restart where their last 2,048 tokens were kept. Every profile keeps a checkpoint every 8,192 tokens (`--prefix-cache-retention-interval 8192`), so an edited or branched prompt restarts from the nearest one.

Time to first token with offload. These were measured with Marlin, nightly `5abeebdb`, 32 GiB and an MXFP8 drafter, and not repeated with the current setup:

| Request | Time | Tokens from cache |
|---|---:|---:|
| 110,000-token session, computed again | 63 to 66 s | 0 |
| The same session, from host RAM | 0.5 to 0.6 s | all |
| Four such sessions at once, from host RAM | 0.6 to 1.3 s | all |
| Edit near the end of that session | 2.3 to 2.4 s | 106,496 |
| New branch from the middle, about 59,000 tokens | 1.5 to 1.6 s | 57,344 |

### Choices

**Checkpoint: MXFP8 or INT8.** RTX 3090 has INT8 matrix units but none for FP8, so the MXFP8 layers compute in 16-bit. The INT8 checkpoint computes about two thirds of the model's weights in INT8 and keeps the layers that lose the most accuracy at 16-bit:

| Layers | Weights | Activations |
|---|---|---|
| MLP `gate_proj`, `up_proj`; attention `q_proj`, `k_proj`, `v_proj`, `gate_proj` | INT8 | INT8 (W8A8) |
| MLP `down_proj`; attention `o_proj` | INT8 | 16-bit (W8A16) |
| Vision tower, `lm_head` | BF16 | BF16 |

Both ran with Humming, `OFFLOAD_GIB=48`, 225 W per card, on the same day:

| | MXFP8 | INT8 |
|---|---:|---:|
| New prompt, 43,000 tokens | 3,240 tok/s | **3,959 tok/s** |
| New prompt, 87,000 tokens | 3,084 tok/s | **3,693 tok/s** |
| Decode, 1 session, code / prose | 218.1 / 125.3 tok/s | **224.6 / 128.7 tok/s** |
| Decode, 4 sessions | 154.9 / 89.7 tok/s | **170.3 / 90.2 tok/s** |
| Decode, 6 sessions | 125.2 / 71.4 tok/s | **133.6 / 75.6 tok/s** |
| Loss on 26 held-out texts, nats per token | 2.265 | 2.253 |

The decode differences of up to 11% are within the noise of one run. The loss is the same for practical purposes: the calibration data of the INT8 checkpoint comes from the same sources as these texts, which favours it slightly. The patched kernel in [`recipe/overlay-int8`](recipe/OVERLAYS.md) is what makes the W8A8 layers use INT8 activations. Without it vLLM runs them in 16-bit.

**Kernel: Humming or Marlin for the MXFP8 layers.** The drafter stays on Marlin in both. Measured at 200 W per card:

| | Humming | Marlin |
|---|---:|---:|
| New prompt, 43,000 tokens | **17.7 s** | 23.6 s |
| New prompt, 87,000 tokens | **38.0 s** | 47.4 s |
| Decode, 4 sessions, code / prose | 114.8 / 64.5 tok/s | **126.1 / 72.4 tok/s** |

Both gave the same answers to 60 questions about 230 to 430-line logs. 56 were right, and the same 4 were wrong. Humming compiles its kernels on the first start and keeps them in `cache/humming`.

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
- **KV cache: BF16.** FP8 held 66% more tokens on the GPUs, but decoded 19 to 21% slower with one session and 7 to 11% slower with six. It also needs another vLLM patch on Ampere, which is not included.
- **4,096 tokens per step.** 8,192 did not prefill faster, held 18% fewer KV tokens, and made running sessions wait twice as long during a large prefill.

**No HiSparse.** vLLM supports it only for models with sparse attention. The layers of this model are dense.

### Checkpoints

| Checkpoint | Used as |
|---|---|
| [`mph/Muse-Glimmer-1.5-30B-MXFP8`](https://huggingface.co/mph/Muse-Glimmer-1.5-30B-MXFP8) | Model, `fp8` base |
| [`todiadiyatmo/muse-glimmer-1.5-ampere`](https://huggingface.co/todiadiyatmo/muse-glimmer-1.5-ampere) | Model, `int8` base. SmoothQuant and GPTQ from Meta's BF16 release, made for RTX 3090 |
| [`nchapman/Muse-Glimmer-1.5-30B-DFlash2-W4A16-HGPTQ`](https://huggingface.co/nchapman/Muse-Glimmer-1.5-30B-DFlash2-W4A16-HGPTQ) | DFlash-2 drafter |

### Settings

Set these in `.env`. Only `VLLM_API_KEY` is required:

| Variable | Default | Meaning |
|---|---|---|
| `VLLM_API_KEY` | required | API key of the server |
| `MODEL_DIR` | `./models/Muse-Glimmer-1.5-30B-MXFP8` | Model checkpoint, `fp8` base |
| `INT8_MODEL_DIR` | `./models/muse-glimmer-1.5-ampere` | Model checkpoint, `int8` base |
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

## Throughput

MXFP8 checkpoint, decode in tokens per second per session, code / prose. BF16 KV, 378,528-token context, 800 output tokens, temperature 0, low reasoning effort. Humming ran with `OFFLOAD_GIB=48`, Marlin with 60, in separate test runs. The [INT8 numbers](#choices) are above.

| | Humming, 225 W | Humming, 200 W | Marlin, 200 W |
|---|---:|---:|---:|
| 1 session | **221.7 / 128.4** | 162.7 / 95.5 | 172.2 / 97.1 |
| 4 sessions | **157.7 / 87.8** | 114.8 / 64.5 | 126.1 / 72.4 |
| 6 sessions | **123.9 / 69.3** | 97.2 / 52.4 | not measured / 58.4 |
| New prompt, 43,000 tokens | **13.4 s** | 17.7 s | 23.6 s |
| New prompt, 87,000 tokens | **28.4 s** | 38.0 s | 47.4 s |

**The power limit matters.** 225 W per card was 27 to 37% faster than 200 W, with GPU temperatures up to 71 °C. The two limits were measured once each, one after the other. Marlin was not measured at 225 W.

Repeated runs differ by up to 11%, so with one session the two kernels are equal. With four and six sessions Humming was slower in every comparison, by 4 to 11%.

With Humming at 225 W, one session decoded 182 tok/s at 43,000 tokens of context and 166 at 87,000. The Marlin prompt times above were measured with the NVFP4 drafter. With the prompt still cached on the GPUs, the first token came in 0.2 to 0.4 s.

**Checks**

- Answers from host RAM and from a fresh prefill were identical for all 60 questions, with Humming and with Marlin.
- The `low` to `xhigh` reasoning efforts returned answers with Humming.
- A text request, a tool call and a streamed tool call passed with Marlin and `OFFLOAD_GIB=48`.
- With MXFP8 and Humming, 75 of 80 tool-call cases passed, 30 of 30 facts were found in contexts of 67,000 to 203,000 tokens, and six sessions of up to 144,000 tokens lost none of their 42 cached contexts. 3 of 4 image questions were right.
- With INT8 and Humming, a coding agent built a complete web application from a written specification, tool calls included. The same checkpoint with stock vLLM kernels passed 74 of 80 tool-call cases, found 30 of 30 facts, answered 3 of 4 image questions, and lost none of 42 cached contexts. These four tests were not repeated with Humming.
- **Not tested:** the two profiles without offload on a GPU with this nightly.

## System requirements

| Requirement | Details |
|---|---|
| GPUs | 4× RTX 3090 24 GiB, PCIe |
| Host RAM | Offload pins `OFFLOAD_GIB`, 48 GiB by default, on top of what vLLM itself uses |
| Disk | About 35 GB for the checkpoints, plus the container image and compile caches |
| Software | Docker Engine, Compose v2, NVIDIA Container Toolkit |
| Optional | GPU P2P through a patched driver |

## Overlays

Every profile mounts four patched vLLM files, the offload profiles mount ten more, and the `int8` base mounts one. They come from two open vLLM pull requests and three fixes made here. See [`recipe/OVERLAYS.md`](recipe/OVERLAYS.md).

- `tests/run.sh` checks the overlays, the options and the checkpoints inside the image, without a GPU.
- `tools/port.sh <image>` merges the overlays into another nightly and lists the conflicts.

## Acknowledgements

- [Beling86](https://huggingface.co/Beling86) for the split between W8A8 and W8A16 layers that the INT8 checkpoint started from.
- [Meta](https://huggingface.co/meta-models) for the model and the original drafter, [mph](https://huggingface.co/mph) for the MXFP8 checkpoint, and [nchapman](https://huggingface.co/nchapman) for the W4A16 drafter.
- [vLLM](https://github.com/vllm-project/vllm) and the authors of the pull requests listed in the overlay notes.

## License

MIT ([`LICENSE`](LICENSE)). The files under `recipe/overlay-base/`, `recipe/overlay-offload/` and `recipe/overlay-int8/` are modified vLLM source and stay under the Apache License 2.0. Model weights and the container image are not distributed here.
