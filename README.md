# Muse Glimmer 1.5 30B on 4× RTX 3090

![Muse Glimmer 1.5 30B on 4× RTX 3090: config, hardware, KV cache tiers, resume time and throughput](docs/img/summary.svg)

Docker Compose recipes for **Muse Glimmer 1.5 30B** (dense, 13 global and 39 sliding-window layers, text and images) on four 24 GiB Ampere GPUs (**4× RTX 3090**, PCIe, no NVLink) with vLLM nightly `c389fd6fa`. A few patched vLLM files are mounted over the official image, so there is nothing to build.

- **Pick a kernel.** Humming reads a new prompt faster: 43,000 tokens in **17.7 s** instead of 23.6 s. Marlin decodes about 10% faster with four to six sessions.
- **Use an offload profile for agents and long chats.** It adds a second KV cache tier in host RAM. A 110,000-token session that the GPUs had dropped answered again in about **0.6 s** instead of 65 s.
- **All four profiles use the DFlash-2 drafter** and FlashInfer on the global layers.

## Recipe

Download the two checkpoints, about 35 GB:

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

| Profile | Kernel | Extra host RAM | Use it for |
|---|---|---:|---|
| [`humming-offload-dflash`](recipe/muse-glimmer-1.5-30b-tp4-humming-offload-dflash.yml) | Humming | 48 GiB | Agents and long prompts. Start here |
| [`marlin-offload-dflash`](recipe/muse-glimmer-1.5-30b-tp4-marlin-offload-dflash.yml) | Marlin | 48 GiB | Several sessions that write long answers |
| [`humming-dflash`](recipe/muse-glimmer-1.5-30b-tp4-humming-dflash.yml) | Humming | none | Long prompts, little host RAM |
| [`marlin-dflash`](recipe/muse-glimmer-1.5-30b-tp4-marlin-dflash.yml) | Marlin | none | Short sessions, little host RAM |

[`base`](recipe/muse-glimmer-1.5-30b-tp4-base.yml) holds what the profiles share: the image, the mounts and the common options. It has no drafter and no offload, and is not meant to run alone.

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

**Kernel: Humming or Marlin for the MXFP8 layers.** The drafter stays on Marlin in both.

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
| [`mph/Muse-Glimmer-1.5-30B-MXFP8`](https://huggingface.co/mph/Muse-Glimmer-1.5-30B-MXFP8) | Model |
| [`nchapman/Muse-Glimmer-1.5-30B-DFlash2-W4A16-HGPTQ`](https://huggingface.co/nchapman/Muse-Glimmer-1.5-30B-DFlash2-W4A16-HGPTQ) | DFlash-2 drafter |

### Settings

Set these in `.env`. Only `VLLM_API_KEY` is required:

| Variable | Default | Meaning |
|---|---|---|
| `VLLM_API_KEY` | required | API key of the server |
| `MODEL_DIR` | `./models/Muse-Glimmer-1.5-30B-MXFP8` | Model checkpoint |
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

Decode in tokens per second per session, code / prose. 200 W per card, BF16 KV, 378,528-token context, 800 output tokens, temperature 0, low reasoning effort. Humming ran with `OFFLOAD_GIB=48`, Marlin with 60, in separate test runs.

| Sessions | Humming | Marlin |
|---|---:|---:|
| 1 | 162.7 / 95.5 | 172.2 / 97.1 |
| 4 | 114.8 / 64.5 | 126.1 / 72.4 |
| 6 | 97.2 / 52.4 | not measured / 58.4 |

Repeated runs differ by up to 11%, so with one session the two are equal. With four and six sessions Humming was slower in every comparison, by 4 to 11%.

With Humming, one session decoded about 164 tok/s at 43,000 tokens of context and 147 at 87,000. The Marlin prompt times above were measured with the NVFP4 drafter. With the prompt still cached on the GPUs, the first token came in 0.2 to 0.4 s.

**Checks**

- Answers from host RAM and from a fresh prefill were identical for all 60 questions, with Humming and with Marlin.
- The `low` to `xhigh` reasoning efforts returned answers with Humming.
- A text request, a tool call and a streamed tool call passed with Marlin and `OFFLOAD_GIB=48`.
- **Not tested:** the two profiles without offload on a GPU with this nightly, tool calls with Humming, image input with this nightly, and a long soak test.

## System requirements

| Requirement | Details |
|---|---|
| GPUs | 4× RTX 3090 24 GiB, PCIe |
| Host RAM | Offload pins `OFFLOAD_GIB`, 48 GiB by default, on top of what vLLM itself uses |
| Disk | About 35 GB for the checkpoints, plus the container image and compile caches |
| Software | Docker Engine, Compose v2, NVIDIA Container Toolkit |
| Optional | GPU P2P through a patched driver |

## Overlays

Every profile mounts four patched vLLM files, and the two offload profiles mount ten more. They come from two open vLLM pull requests and two fixes made here. See [`recipe/OVERLAYS.md`](recipe/OVERLAYS.md).

- `tests/run.sh` checks the overlays, the options and the checkpoints inside the image, without a GPU.
- `tools/port.sh <image>` merges the overlays into another nightly and lists the conflicts.

## Acknowledgements

- [Meta](https://huggingface.co/meta-models) for the model and the original drafter, [mph](https://huggingface.co/mph) for the MXFP8 checkpoint, and [nchapman](https://huggingface.co/nchapman) for the W4A16 drafter.
- [vLLM](https://github.com/vllm-project/vllm) and the authors of the pull requests listed in the overlay notes.

## License

MIT ([`LICENSE`](LICENSE)). The files under `recipe/overlay-base/` and `recipe/overlay-offload/` are modified vLLM source and stay under the Apache License 2.0. Model weights and the container image are not distributed here.
