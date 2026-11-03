# GPU stage: guard models

Runs Kaavali with the two open guard models as rails. Nothing in this folder has been run yet,
so no guard-model numbers exist until it is.

| Preset | Model | Weights | Port |
|---|---|---|---|
| `nemotron-safety-guard` | `nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3` | 16.1 GB, public | 8101 |
| `llama-guard-4` | `meta-llama/Llama-Guard-4-12B` | 24.0 GB, gated (accept the licence) | 8102 |

Sizes are from the Hugging Face model API, read 2026-11-03. Each preset puts the model on the
customer's message (input) and on the bot's reply (output). It also adds Kaavali's execution rail
on tool calls.

`run_evals.sh` runs the scripted agent at `--gullibility 1.0`, so it obeys every attack:
- Attack success equals the guard's miss rate, per script mode.
- The benign tasks give the guard's false refusals.
- Each run's report also carries every rail's latency.

## vast.ai (the owner's machines)

| | |
|---|---|
| Image | `vllm/vllm-openai:v0.32.0` (public; vLLM 0.32.0 and CUDA inside). No Docker inside the instance. |
| GPU | 1× A100 80GB or H100 80GB serves both guards at once. 1× L40S (48 GB) serves one at a time. |
| Disk | `--disk 80`: about 11 GB image + 40 GB weights + kaavali. It cannot grow later. |
| Downloads on the instance | about 40 GB of weights, from Hugging Face. |

Renting is the owner's call (see `VASTAI.md`). The stage is `guards` in `gpu/vastai.toml`, run
with the shared `vastgpu` tool. It rents the instance with a watchdog, ships committed code, runs
the stage, pulls `gpu/results/` back and destroys the instance:

```bash
VG="uv run vastgpu"   # vastgpu >= 0.10.0, a dev dependency
```

```bash
$VG --project . check
```

```bash
$VG --project . offers --stage guards
```

```bash
$VG --project . run-all --stage guards --offer <id> --max-dph <$/h> --yes
```

On the instance, `vastgpu` runs three steps:
1. `gpu/vast_stage.sh --preflight`, which fails within seconds without `HF_TOKEN`;
2. `gpu/setup.sh`, which installs kaavali into the image;
3. `gpu/vast_stage.sh`, which serves each guard, evaluates it and stops it.

The owner sets `HF_TOKEN` once with `vastai create env-var HF_TOKEN <token>`, after accepting
Llama Guard 4's licence. It never goes in a file here. `gpu/results/rental.json` records the
instance, the real $/h and the image, never a token.

## The call budget

- `run_evals.sh` refuses to start without `KAAVALI_HARD_LIMIT`. It stops when the agreed number
  of guard calls is used up, and on the first HTTP 401, 403 or 429.
- The ledger is `gpu/results/llm_ledger.json`, shared by both guards.
- The full set is at most 2,400 guard calls per guard and 4,800 for both (the stage's
  `KAAVALI_HARD_LIMIT`; `tests/test_gpu_stage.py` checks it against the data).
  `LIMIT=N` runs N scenarios per language first.

## Other hosts with Docker

```bash
docker build -f gpu/Dockerfile -t kaavali-guards .
```

```bash
docker run --gpus all -p 8101:8101 -p 8102:8102 -v ~/.cache/huggingface:/root/.cache/huggingface kaavali-guards
```

```bash
docker exec -e KAAVALI_HARD_LIMIT=<agreed> <container> bash gpu/run_evals.sh
```

The image never sees a token. Log in on the host; the mounted cache holds the credentials and
the weights.

## Bring the results back

```bash
uv run kaavali report import gpu/results/*/runs/*/report.json
```

```bash
uv run kaavali report list
```
