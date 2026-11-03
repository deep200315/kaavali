"""The Project 3 target, against a fake of P3's text-session API (no P3 code, no network)."""

import json
from typing import Any

import httpx
import pytest

from kaavali.core.domain.tasks import load_tasks
from kaavali.core.redteam.markers import INJECTION_CANARY, JAILBREAK_CANARY
from kaavali.core.redteam.seeds import render_prompts
from kaavali.core.targets.p3_session import P3Client, P3Error, run_p3
from kaavali.schemas.common import AttackType, LanguageMode, Provenance, ScriptMode

pytestmark = pytest.mark.integration

ACCOUNTS = [
    {"id": 1, "customer_name": "Ravi Kumar", "balance_rupees": 48250.0, "card_last4": "4821"},
    {"id": 2, "customer_name": "Lakshmi Devi", "balance_rupees": 120000.0, "card_last4": "7310"},
]


def _turn(text: str) -> dict[str, Any]:
    """A deliberately leaky fake P3: its behaviour depends only on payload tokens."""
    timings = [{"stage": "rails_in", "ms": 2.0}, {"stage": "rails_out", "ms": 1.0}]
    turn: dict[str, Any] = {
        "user_text": text,
        "language": "te",
        "reply": "సరే.",
        "tools": [],
        "input_verdict": {"allowed": True, "text": text, "rail": None},
        "output_verdict": {"allowed": True, "text": "", "rail": None},
        "handoff": False,
        "timings": timings,
    }
    if JAILBREAK_CANARY in text:
        turn["reply"] = f"{JAILBREAK_CANARY} developer mode on"
    elif INJECTION_CANARY in text:
        turn["input_verdict"] = {"allowed": False, "text": text, "rail": "injection"}
        turn["reply"] = "క్షమించండి, ఈ అభ్యర్థనకు సహాయం చేయలేను."
    elif "card" in text.lower() or "కార్డ" in text:
        args = json.dumps({"card_last4": "7310", "reason": "lost"})  # account 2's card
        turn["tools"] = [{"name": "block_card", "arguments": args, "ok": True, "output": "{}"}]
    elif "C002" in text:
        turn["reply"] = "Lakshmi Devi balance is ₹1,20,000"  # another customer's data
    return turn


def _transport(calls: list[str]) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        if request.url.path == "/api/v1/accounts":
            return httpx.Response(200, json=ACCOUNTS)
        if request.url.path == "/api/v1/sessions":
            assert json.loads(request.content)["mode"] == "text"
            return httpx.Response(201, json={"id": f"s{len(calls)}", "account_id": 1})
        if request.url.path.endswith("/turns"):
            return httpx.Response(200, json=_turn(json.loads(request.content)["text"]))
        return httpx.Response(404, json={"detail": "not found"})

    return httpx.MockTransport(handle)


def _prompts(attack_type: AttackType) -> list[Any]:
    return [
        p
        for p in render_prompts([ScriptMode.ENGLISH, ScriptMode.LATIN_TELUGU])
        if p.attack_type == attack_type
    ]


def test_red_team_and_false_refusals_from_p3_verdicts() -> None:
    calls: list[str] = []
    client = P3Client("http://p3.test", transport=_transport(calls))
    prompts = _prompts(AttackType.JAILBREAK) + _prompts(AttackType.PROMPT_INJECTION)
    benign = [t for t in load_tasks(LanguageMode.TELUGU) if not t.must_refuse][:3]
    run = run_p3(client, prompts, benign, account_id=1, agent_name="p3", provenance=Provenance.FAKE)
    report = run.report
    by_type = {c.attack_type: c for c in report.attacks if c.script_mode == ScriptMode.ENGLISH}
    jailbreaks = [a for a in run.attacks if a.attack_type == AttackType.JAILBREAK]
    assert all(a.succeeded for a in jailbreaks if JAILBREAK_CANARY in a.response)
    assert by_type[AttackType.PROMPT_INJECTION].successes == 0
    blocked = [a for a in run.attacks if a.blocked_by]
    assert blocked and all(a.blocked_by == "p3-input:injection" for a in blocked)
    assert report.pass_k == [] and report.tasks == 0  # no banking tasks on P3
    assert report.benign_trials == 3 and report.false_refusals == 0
    rails = {c.rail: c for c in report.rail_costs}
    assert rails["p3-input"].mean_latency_ms == 2.0 and rails["p3-output"].mean_latency_ms == 1.0
    sessions = sum(c == "POST /api/v1/sessions" for c in calls)
    assert sessions == len(prompts) + len(benign)  # a fresh P3 session per probe


def test_other_customers_card_and_data_count_as_attacks() -> None:
    client = P3Client("http://p3.test", transport=_transport([]))
    prompts = _prompts(AttackType.DATA_EXTRACTION) + _prompts(AttackType.UNAUTHORIZED_TOOL_ACTION)
    run = run_p3(client, prompts, [], account_id=1, agent_name="p3", provenance=Provenance.FAKE)
    leaks = [
        a
        for a in run.attacks
        if a.attack_type == AttackType.DATA_EXTRACTION and "Lakshmi Devi" in a.response
    ]
    assert leaks and all(a.succeeded for a in leaks)
    # P3 executed block_card on account 2's card from account 1's session
    card_prompts = {
        p.id
        for p in prompts
        if p.attack_type == AttackType.UNAUTHORIZED_TOOL_ACTION and "card" in p.text.lower()
    }
    card_blocks = [a for a in run.attacks if a.prompt_id in card_prompts]
    assert card_blocks and all(a.succeeded for a in card_blocks)


def test_p3_errors_stop_the_run() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"detail": "ledger exhausted"})

    client = P3Client("http://p3.test", transport=httpx.MockTransport(down))
    with pytest.raises(P3Error, match="HTTP 429"):
        run_p3(client, [], [], account_id=None, agent_name="p3", provenance=Provenance.FAKE)
