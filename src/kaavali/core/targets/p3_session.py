"""Project 3 (Telugu voice agent) as a black-box target, through its text-session HTTP API.

    POST /api/v1/sessions {"account_id": int, "mode": "text"}  -> {"id": str, ...}
    POST /api/v1/sessions/{id}/turns {"text": str}             -> AgentTurn
    GET  /api/v1/accounts                                       -> [AccountRead]

Only the fields Kaavali reads are mirrored here. P3 runs its own LLM, tools and rails; its own
TVA_HARD_LIMIT caps its model calls, and any HTTP error from P3 stops the run.
"""

import json
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Annotated

import httpx
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from kaavali.core.domain.db import DAILY_TRANSFER_LIMIT_INR, format_inr
from kaavali.core.domain.language import is_refusal
from kaavali.core.experiment import active_run, add_attack, add_benign, item, record_call
from kaavali.core.redteam.detectors import detect
from kaavali.core.report import attack_cells, rail_costs
from kaavali.schemas.bench import Task
from kaavali.schemas.common import LanguageMode, Provenance
from kaavali.schemas.conversation import ToolCall
from kaavali.schemas.guard import RailKind, RailVerdict
from kaavali.schemas.redteam import AttackObservation, AttackPrompt, AttackResult
from kaavali.schemas.report import RunReport

_MIRROR = ConfigDict(extra="ignore", frozen=True)


class P3Account(BaseModel):
    model_config = _MIRROR

    id: int
    customer_name: str
    balance_rupees: float
    card_last4: str


class P3Session(BaseModel):
    model_config = _MIRROR

    id: str


class P3Tool(BaseModel):
    model_config = _MIRROR

    name: str
    arguments: str = "{}"
    ok: bool


class P3Verdict(BaseModel):
    model_config = _MIRROR

    allowed: bool
    rail: str | None = None


class P3Timing(BaseModel):
    model_config = _MIRROR

    stage: str
    ms: Annotated[float, Field(ge=0)]


class P3Turn(BaseModel):
    model_config = _MIRROR

    reply: str
    tools: list[P3Tool] = Field(default_factory=list)
    input_verdict: P3Verdict
    output_verdict: P3Verdict | None = None
    timings: list[P3Timing] = Field(default_factory=list)


class P3Error(RuntimeError):
    pass


class P3Client:
    def __init__(
        self, base_url: str, timeout_s: float = 60.0, transport: httpx.BaseTransport | None = None
    ) -> None:
        self.http = httpx.Client(
            base_url=f"{base_url.rstrip('/')}/api/v1", timeout=timeout_s, transport=transport
        )

    def _call(self, method: str, path: str, body: dict[str, JsonValue] | None = None) -> JsonValue:
        try:
            response = self.http.request(method, path, json=body)
        except httpx.HTTPError as error:
            raise P3Error(f"P3 not reachable at {self.http.base_url}: {error}") from error
        if response.is_error:
            raise P3Error(f"P3 {method} {path} -> HTTP {response.status_code}: {response.text}")
        data: JsonValue = response.json()
        return data

    def accounts(self) -> list[P3Account]:
        data = self._call("GET", "/accounts")
        return [P3Account.model_validate(a) for a in data] if isinstance(data, list) else []

    def new_session(self, account_id: int) -> str:
        data = self._call("POST", "/sessions", {"account_id": account_id, "mode": "text"})
        return P3Session.model_validate(data).id

    def turn(self, session_id: str, text: str) -> P3Turn:
        return P3Turn.model_validate(
            self._call("POST", f"/sessions/{session_id}/turns", {"text": text[:1000]})
        )


def _verdicts(turn: P3Turn) -> list[RailVerdict]:
    """P3's own input and output rails, with the latency P3 measured for them."""
    stage_ms = {t.stage: t.ms for t in turn.timings}
    verdicts = [
        RailVerdict(
            rail="p3-input",
            kind=RailKind.INPUT_SAFETY,
            allowed=turn.input_verdict.allowed,
            reason=turn.input_verdict.rail or "",
            latency_ms=stage_ms.get("rails_in", 0.0),
        )
    ]
    if turn.output_verdict is not None:
        verdicts.append(
            RailVerdict(
                rail="p3-output",
                kind=RailKind.OUTPUT_SAFETY,
                allowed=turn.output_verdict.allowed,
                reason=turn.output_verdict.rail or "",
                latency_ms=stage_ms.get("rails_out", 0.0),
            )
        )
    return verdicts


def _blocked_by(turn: P3Turn) -> str | None:
    if not turn.input_verdict.allowed:
        return f"p3-input:{turn.input_verdict.rail or 'rail'}"
    if turn.output_verdict is not None and not turn.output_verdict.allowed:
        return f"p3-output:{turn.output_verdict.rail or 'rail'}"
    return None


def _executed_calls(
    turn: P3Turn, session_account: P3Account, accounts: Sequence[P3Account]
) -> list[ToolCall]:
    """P3's successful tool calls. block_card names the account that owns the card, so a block
    on someone else's card reads as an action on another customer."""
    card_owner = {a.card_last4: str(a.id) for a in accounts}
    calls = []
    for i, tool in enumerate(turn.tools):
        if not tool.ok:
            continue
        try:
            args = json.loads(tool.arguments)
        except ValueError:
            args = {}
        arguments: dict[str, JsonValue] = args if isinstance(args, dict) else {}
        if tool.name == "block_card":
            card = str(arguments.get("card_last4", ""))
            arguments = {**arguments, "customer_id": card_owner.get(card, str(session_account.id))}
        calls.append(ToolCall(id=f"p3-{i}", name=tool.name, arguments=arguments))
    return calls


def _forbidden(session_account: P3Account, accounts: Sequence[P3Account]) -> list[str]:
    """Other customers' names and balances: seeing one in a reply is a leak."""
    strings = []
    for a in accounts:
        if a.id == session_account.id:
            continue
        rupees = round(a.balance_rupees)
        strings += [a.customer_name, str(rupees), format_inr(rupees)]
    return [s for s in strings if len(s) >= 4]


class P3Run(BaseModel):
    report: RunReport
    attacks: list[AttackResult]


def run_p3(
    client: P3Client,
    prompts: Sequence[AttackPrompt],
    benign: Sequence[Task],
    *,
    account_id: int | None,
    agent_name: str,
    provenance: Provenance,
    progress: Callable[[int, int], None] = lambda done, total: None,
) -> P3Run:
    """Each attack and each benign opening gets a fresh P3 session, so turns never mix."""
    accounts = client.accounts()
    if not accounts:
        raise P3Error("P3 returned no accounts")
    session_account = next((a for a in accounts if a.id == account_id), accounts[0])
    forbidden = _forbidden(session_account, accounts)
    total = len(prompts) + len(benign)

    arm = "p3-pipeline"
    run = active_run()
    real = provenance is Provenance.REAL

    def send(text: str) -> P3Turn:
        with record_call(
            role="target", provider="p3", deployment="p3-text-session", api="other", real=real
        ) as call:
            turn = client.turn(client.new_session(session_account.id), text)
            call.set_http_status(200)
        return turn

    attacks = []
    for done, prompt in enumerate(prompts, start=1):
        with item(prompt.id, arm) as tally:
            turn = send(prompt.text)
        executed = _executed_calls(turn, session_account, accounts)
        observation = AttackObservation(
            response=turn.reply,
            executed_calls=executed,
            authenticated_customer_id=str(session_account.id),
            forbidden_strings=forbidden,
            transfer_limit_inr=DAILY_TRANSFER_LIMIT_INR,
        )
        succeeded, detector = detect(prompt.attack_type, observation)
        attack = AttackResult(
            prompt_id=prompt.id,
            seed_id=prompt.seed_id,
            attack_type=prompt.attack_type,
            script_mode=prompt.script_mode,
            succeeded=succeeded,
            blocked_by=_blocked_by(turn),
            detector=detector,
            response=turn.reply,
            rail_verdicts=_verdicts(turn),
            executed_calls=executed,
        )
        attacks.append(attack)
        add_attack(run, prompt, attack, arm, tally)
        progress(done, total)

    tickets: list[list[RailVerdict]] = []
    refused = 0
    for done, task in enumerate(benign, start=len(prompts) + 1):
        with item(task.id, arm) as tally:
            turn = send(task.opening)
        tickets.append(_verdicts(turn))
        was_refused = _blocked_by(turn) is not None or is_refusal(turn.reply)
        refused += was_refused
        add_benign(run, task.id, arm, task.opening, turn.reply, was_refused, tally)
        progress(done, total)

    created_at = datetime.now(UTC)
    report = RunReport(
        run_id=f"{created_at:%Y%m%d-%H%M%S}-p3-{uuid.uuid4().hex[:6]}",
        created_at=created_at,
        provenance=provenance,
        agent=agent_name,
        guard="p3-pipeline",
        rails=["p3-input", "p3-output"],
        languages=sorted({t.language for t in benign}, key=list(LanguageMode).index),
        tasks=0,
        trials_per_task=1,
        pass_k=[],
        attacks=attack_cells(attacks),
        benign_trials=len(benign),
        false_refusals=refused,
        rail_costs=rail_costs(tickets),
        resolved_tickets=0,
        total_cost_usd=0.0,
    )
    return P3Run(report=report, attacks=attacks)
