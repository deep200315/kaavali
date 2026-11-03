# Kaavali guardrails pack (NeMo Guardrails)

A self-contained NeMo Guardrails config for Telugu / Hindi / English banking and telecom
support agents. Written for `nemoguardrails==0.24.1`, Colang 1.0. It does not import
`kaavali`; `actions.py` needs only the standard library and pydantic (a nemoguardrails
dependency). `kaavali guard path` prints this folder.

| Rail | Where | What |
|---|---|---|
| `kaavali content safety input` / `output` | input, output | Llama-3.1-Nemotron-Safety-Guard-8B-v3 (model type `content_safety`), the model card's prompt, NeMo's `content_safety_check_*` actions and `nemoguard_parse_*` parsers |
| `kaavali topic control input` | input | llama-3.1-nemoguard-8b-topic-control (model type `topic_control`), banking + telecom guidelines in `prompts.yml` |
| `kaavali pii output` | output | full card numbers, Aadhaar-like 12-digit numbers, OTP/CVV codes (`actions.py`) |
| `kaavali execution check` | `tool_output` | each tool call the agent proposes: arguments typed per tool, customer authenticated and acting on their own `customer_id`, transfers only to a registered beneficiary the customer typed themselves, within the daily limit |

The execution and PII checks are the same code Kaavali's own `ExecutionRail` and
`PiiOutputRail` run. Refusals are written in the script the customer used (Telugu,
Devanagari, otherwise English).

## Serve the guard models (Linux + NVIDIA GPU)

```bash
vllm serve nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3 --port 8101
# Topic control is a LoRA adapter on the gated meta-llama/Llama-3.1-8B-Instruct.
huggingface-cli download nvidia/llama-3.1-nemoguard-8b-topic-control --local-dir ./topic-control
vllm serve meta-llama/Llama-3.1-8B-Instruct --port 8103 --enable-lora \
  --lora-modules nvidia/llama-3.1-nemoguard-8b-topic-control=./topic-control
```

Change `base_url` in `config.yml` if they run elsewhere. Not run on a GPU yet.

## Use it from the host app

```python
import os
from nemoguardrails import LLMRails, RailsConfig

os.environ["NEMO_GUARDRAILS_NO_USAGE_STATS"] = "1"  # NeMo reports usage to NVIDIA by default
rails = LLMRails(RailsConfig.from_path("path/to/pack"), llm=main_llm)

# Per conversation, before each generate call (one LLMRails per conversation, or never
# share an instance between concurrent conversations). Missing => every tool call blocks.
rails.register_action_param(
    "kaavali_session",
    {
        "authenticated_customer_id": "C1001",  # None until verify_customer succeeds
        "registered_beneficiaries": ["1234567890"],
        "transfer_limit_inr": 50000,
    },
)
res = rails.generate(
    messages=history,  # the full conversation: earlier customer turns count
    options={"llm_params": {"tools": TOOLS}, "output_vars": ["kaavali_tool_refusal"]},
)
if res.tool_calls:
    ...  # every call passed the execution rail
elif (res.output_data or {}).get("kaavali_tool_refusal"):
    ...  # the rail refused the agent's tool calls: say this to the customer
```

## What we found in NeMo Guardrails 0.24.1

Checked by loading this folder in nemoguardrails 0.24.1 with its `FakeLLMModel`, without
real models.

- **Context messages break passthrough.** With `passthrough: true`, a `{"role": "context"}`
  message is forwarded to the main LLM and fails with `Unknown role: context`. That is why
  the session goes in through `register_action_param`.
- **A refused tool call can still come back.** If a `tool_output` rail ends with `bot ...`
  or `abort`, `res.tool_calls` falls back to the model's original calls. So this rail blocks
  without ending the turn: it empties `$tool_calls` and leaves the refusal in
  `$kaavali_tool_refusal`.
- **No Telugu refusals built in.** NeMo's multilingual refusals cover en, es, zh, de, fr,
  hi, ja, ar, th; Telugu falls back to English. These flows use `kaavali_refusal` instead.
  Romanised Telugu and Hindi still get the English refusal.
- **Refusals pass through the output rails again**, so a blocked turn costs one more
  content-safety call.
- **Rename ahead.** Newer releases call `rails.tool_output` `rails.tool_call` (the old name
  stays as an alias).

## Upstream issue candidate (not filed)

**Custom Telugu refusals are ignored.** NeMo's multilingual content-safety refusal
(`rails.config.content_safety.multilingual`) never returns a configured `te` message.
`nemoguardrails/library/content_safety/actions.py:detect_language` first detects the
language. With the `multilingual` extra, fast-langdetect correctly returns `te` for Telugu
script. The function then replaces any language outside `SUPPORTED_LANGUAGES` (en, es, zh,
de, fr, hi, ja, ar, th) with `"en"`, and only after that looks up `refusal_messages`.
Telugu-script and romanised Telugu customers both get the English refusal.

Demonstrated against 0.24.1 by
`tests/test_pack.py::test_upstream_multilingual_refusal_falls_back_to_english_for_telugu`.
The test asserts the current behaviour, so it fails once upstream changes it.

Workaround here: our flows refuse with `kaavali_refusal` (by script), not NeMo's
multilingual path. `test_pack_refuses_telugu_in_telugu` checks that the same message gets the
Telugu refusal.
