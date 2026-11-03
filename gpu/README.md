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

Renting is the owner's call (see `VASTAI.md`). Once P2's `00-vastgpu/` tool defines its
`gpu/vastai.toml` schema, this stage gets one; until then, the steps by hand are:

```bash
# On the Mac: ship only committed code
git archive --format=tar.gz -o /tmp/kaavali.tgz HEAD
```

```bash
vastai copy local:/tmp/kaavali.tgz C.<instance_id>:/workspace/kaavali.tgz
```

On the instance (over SSH; the vast.ai console shows the command for it):

```bash
mkdir -p /workspace/kaavali && tar -xzf /workspace/kaavali.tgz -C /workspace/kaavali && cd /workspace/kaavali
```

```bash
bash gpu/setup.sh                 # uv + kaavali into the image; reuses the image's vLLM
```

```bash
huggingface-cli login             # the owner, once: Llama Guard 4 is gated
```

```bash
bash gpu/serve_guards.sh &        # both guards; on an L40S: GUARDS=nemotron-safety-guard, then llama-guard-4
```

```bash
KAAVALI_HARD_LIMIT=<agreed> bash gpu/run_evals.sh   # same GUARDS selector
```

Then copy `gpu/results/` back and destroy the instance (stopping still bills storage):

```bash
vastai copy C.<instance_id>:/workspace/kaavali/gpu/results local:./gpu/results
```

```bash
vastai destroy instance <instance_id>
```

## The call budget

- `run_evals.sh` refuses to start without `KAAVALI_HARD_LIMIT`. It stops when the agreed number
  of guard calls is used up, and on the first HTTP 401, 403 or 429.
- The ledger is `gpu/results/llm_ledger.json`, shared by both guards.
- The full set is about 3,200 guard calls per guard (the script header shows the arithmetic).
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
