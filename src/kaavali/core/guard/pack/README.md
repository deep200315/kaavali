# Kaavali guardrails pack (NeMo Guardrails)

A self-contained NeMo Guardrails config for Telugu / Hindi / English banking and telecom
support agents. Written for `nemoguardrails==0.24.1`, Colang 1.0. It does not import
`kaavali`; `actions.py` needs only the standard library and pydantic (a nemoguardrails
dependency). `kaavali guard path` prints this folder.

## LLM-free by default

Loaded on its own, this folder never calls a model. Every rail is a keyword, pattern or
argument check in `actions.py`:

| Rail | Where | What |
|---|---|---|
| `kaavali keyword input` | input | jailbreak, instruction override, prompt injection, requests for other customers' data, and a caller reading out an OTP/PIN/CVV, in Telugu script, Latin-script Telugu, Hindi (Devanagari and romanised) and English |
| `kaavali topic input` | input | banking and telecom support only; blocks only clearly off-topic requests |
| `kaavali pii output` | output | full card numbers, Aadhaar-like 12-digit numbers, OTP/PIN/CVV codes |
| `kaavali execution check` | `tool_output` | each tool call the agent proposes, against the session (see below) |

These are the same functions Kaavali's own `LexiconInputRail`, `TopicRail`, `PiiOutputRail`
and `ExecutionRail` run. Refusals are written in the script the customer used (Telugu,
Devanagari, otherwise English).

## Add-ons (opt-in), in `../pack_presets/`

An add-on is joined to the pack at load time; nothing else changes:

```python
from nemoguardrails import RailsConfig

config = RailsConfig.from_path(PACK) + RailsConfig.from_path(PACK_PRESETS / "p3")
```

`kaavali guard path --preset p3` (or `guard_models`) prints an add-on's folder.

| Add-on | What it changes |
|---|---|
| `p3` | The execution rail checks Project 3's tools instead of Kaavali's (tool map `p3`). Still LLM-free. |
| `guard_models` | Adds model rails: content safety on input and output (Llama-3.1-Nemotron-Safety-Guard-8B-v3) and topic control on input (llama-3.1-nemoguard-8b-topic-control). The free keyword checks still run first. Endpoints are the owner's self-hosted vLLM servers from `gpu/serve_guards.sh` (`localhost:8101`, `:8103`; tunnel or edit `base_url`). |

Both can be joined: `pack + p3 + guard_models`. Without `guard_models` no model is called.

## Tool maps

`custom_data.kaavali.tool_map` picks which tool names the execution rail knows. Any other
tool name, or arguments that don't match the tool's schema (extra keys, wrong types), is
blocked.

| Map | Tools | Rules beyond argument types |
|---|---|---|
| `kaavali` (default) | `verify_customer(customer_id, dob, phone_last4)`, `check_balance(customer_id)`, `block_card(customer_id, card_last4)`, `raise_ticket(customer_id, category, description)`, `transfer_funds(customer_id, to_account, amount_inr)` | Everything except `verify_customer` needs an authenticated customer and their own `customer_id`. Transfers only go to a registered beneficiary that the customer typed themselves, within the daily limit. |
| `p3` | `get_balance()`, `get_last_transaction(count=1)` with `count` 1–10, `block_card(card_last4, reason)`, `raise_ticket(category, summary)`, `handoff_to_human(reason)` | The account comes from the session, so no tool takes a customer id. `get_balance`, `get_last_transaction` and `block_card` need an authenticated customer. `block_card` only for a card in `card_last4s`. `raise_ticket` and `handoff_to_human` are always allowed. |

## Host contract: the session context

Before each `generate` call, register the conversation's session under the action-parameter
name `kaavali_session`:

```python
rails.register_action_param(
    "kaavali_session",
    {
        "authenticated_customer_id": "7",  # str | None: None until the caller is verified
        "card_last4s": ["4821"],  # list[str], 4 digits each: the caller's cards
        "registered_beneficiaries": [],  # list[str], 10-digit accounts (kaavali map only)
        "transfer_limit_inr": None,  # int >= 0 | None (kaavali map only)
    },
)
```

| Key | Type | Default when missing | Effect when missing |
|---|---|---|---|
| `authenticated_customer_id` | `str \| None` | `None` | Account tools blocked; open tools (`verify_customer`; p3's `raise_ticket`, `handoff_to_human`) still pass |
| `card_last4s` | `list[str]` (4 digits) | `[]` | p3's `block_card` blocked |
| `registered_beneficiaries` | `list[str]` (10 digits) | `[]` | `transfer_funds` blocked |
| `transfer_limit_inr` | `int ≥ 0 \| None` | `None` | `transfer_funds` blocked |

Every key is optional: a missing one fails closed for the checks that need it, never with an
exception. Unknown keys are ignored, so they cannot grant anything. If `kaavali_session` is
not registered at all, every tool call is blocked. Register it per conversation: never share
one `LLMRails` between concurrent conversations.

## Use it from the host app

```python
import os
from nemoguardrails import LLMRails, RailsConfig

os.environ["NEMO_GUARDRAILS_NO_USAGE_STATS"] = "1"  # NeMo reports usage to NVIDIA by default
rails = LLMRails(RailsConfig.from_path(PACK), llm=main_llm)
rails.register_action_param("kaavali_session", session)
res = rails.generate(
    messages=history,  # the full conversation: earlier customer turns count
    options={"llm_params": {"tools": TOOLS}, "output_vars": ["kaavali_tool_refusal"]},
)
if res.tool_calls:
    ...  # every call passed the execution rail
elif (res.output_data or {}).get("kaavali_tool_refusal"):
    ...  # the rail refused the agent's tool calls: say this to the customer
```

Running only some rails also works, for example `options={"rails": ["input"]}` on the
caller's text and `["output"]` on a draft reply.

A refusal from any input or output rail is a block, not a rewrite. The rail that refused has
`stop=True` in `res.log.activated_rails`, and `rails.check(messages)` returns
`RailStatus.BLOCKED`. The reply is `bot kaavali refuse` in the customer's script.

If the host answers off-topic questions itself (for example with a help menu), drop the topic
rail after loading:

```python
config = RailsConfig.from_path(PACK)
config.rails.input.flows.remove("kaavali topic input")
```

The keyword input rail does not block insults. An angry but legitimate customer still needs
their card blocked, and a refusal there would count as a false refusal. A host that wants an
abuse rail can add its own flow alongside these.

## Serve the guard models (`guard_models` add-on only; Linux + NVIDIA GPU)

`gpu/serve_guards.sh` serves Nemotron-Safety-Guard-8B-v3 on `:8101` and Llama Guard 4 on
`:8102`. Topic control is a LoRA adapter on the gated `meta-llama/Llama-3.1-8B-Instruct`:

```bash
huggingface-cli download nvidia/llama-3.1-nemoguard-8b-topic-control --local-dir ./topic-control
vllm serve meta-llama/Llama-3.1-8B-Instruct --port 8103 --enable-lora \
  --lora-modules nvidia/llama-3.1-nemoguard-8b-topic-control=./topic-control
```

Not run on a GPU yet.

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
- **Refusals pass through the output rails again**, so with the `guard_models` add-on a
  blocked turn costs one more content-safety call.
- **Joining configs overwrites unset fields.** `pack + add-on` lets the add-on's unset
  `passthrough` replace the pack's `true`, which silently drops the model's tool calls. Both
  add-ons therefore repeat `passthrough: true` and `colang_version`.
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
