# GPU stage: guard models

Runs Kaavali with the two open guard models as rails. It needs a rented Linux machine with an
NVIDIA GPU (one 80 GB card fits both models). Nothing in this folder has been run yet, so no
guard-model numbers exist until it is.

| Preset | Model | Port |
|---|---|---|
| `nemotron-safety-guard` | `nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3` | 8101 |
| `llama-guard-4` | `meta-llama/Llama-Guard-4-12B` (gated) | 8102 |

Each preset puts the model on the customer's message (input) and on the bot's reply
(output), and adds Kaavali's execution rail on tool calls.

## Steps

```bash
# 0. Copy this repo to the GPU host, then:
bash gpu/setup.sh                 # uv, Python 3.12, kaavali (.venv), vLLM (gpu/.venv-vllm)
huggingface-cli login             # you, once: Llama Guard 4 is gated (accept its licence first)
bash gpu/serve_guards.sh          # terminal 1: both servers, logs in gpu/logs/
KAAVALI_HARD_LIMIT=<agreed> bash gpu/run_evals.sh   # terminal 2
```

`run_evals.sh` stops when the agreed number of guard calls is used up. It also stops on the
first HTTP 401, 403 or 429. The ledger is `gpu/results/llm_ledger.json`, shared by both
guards. To estimate the count beforehand, run the same flags on the Mac with the fakes, for
example `uv run kaavali run --rails input ...` and `--rails output ...`. Then add up the
`calls` of the input and output rails in the two reports. Each of those checks becomes one
guard call.

The flags passed to `kaavali run` are in the block at the top of `run_evals.sh`.

## Docker instead

```bash
docker build -f gpu/Dockerfile -t kaavali-guards .
docker run --gpus all -p 8101:8101 -p 8102:8102 \
  -v ~/.cache/huggingface:/root/.cache/huggingface kaavali-guards
docker exec -e KAAVALI_HARD_LIMIT=<agreed> <container> bash gpu/run_evals.sh
```

The image never sees a token. Log in on the host; the mounted cache holds the credentials
and the weights.

## Bring the results back

```bash
# on the Mac, after copying gpu/results/ back
uv run kaavali report import gpu/results/*/runs/*/report.json
uv run kaavali report list
```
