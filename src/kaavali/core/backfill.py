"""Rebuild §11 records (ENGINEERING.md) for runs made before runlog, with no new calls.

Each backfilled run is marked `backfilled`, keeps the git commit the run used, and lists every
field it could not recover in the manifest's `nulls` with the reason:
- `real_calls`: the 5 real Azure calls (the smoke call, then the Telugu task bank-002-te), from
  the call ledger, the task's trial transcript and the smoke command's printed output;
- `p3_redteam`: Project 3's black-box red-team run, from its attacks.jsonl and report.json.

    python -m kaavali.core.backfill real-calls --ledger .kaavali/llm_ledger.json --run-dir <dir>
    python -m kaavali.core.backfill p3-redteam --run-dir <dir>
"""

import argparse
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from runlog import (
    Budget,
    CallRecord,
    DatasetInfo,
    GitInfo,
    ItemRecord,
    ModelRef,
    Tokens,
    start_run,
)
from runlog import ToolCall as RunlogToolCall
from runlog.schemas.manifest import Manifest

from kaavali.core.domain.tasks import TASKS_PATH, load_tasks
from kaavali.core.experiment import PROJECT, _sha256
from kaavali.core.llm.budget import Ledger
from kaavali.core.redteam.seeds import SEEDS_PATH, render_prompts
from kaavali.schemas.bench import TrialResult
from kaavali.schemas.common import LanguageMode, ScriptMode
from kaavali.schemas.conversation import Role
from kaavali.schemas.redteam import AttackResult

# Printed by `kaavali models smoke deepseek-v4-pro --tools` on 2026-11-03 (the ledger's first
# entry); the call id and arguments were not printed.
SMOKE = {
    "latency_ms": 2434.0,
    "input": 1126,
    "output": 95,
    "reply": "I'll verify your identity right away.",
    "tool": "verify_customer",
}
REAL_CALLS_COMMIT = "c60ae3a2bebe9a2e88f76bae9f6d68d731a82005"  # HEAD (clean) at 11:14Z
P3_COMMIT = "ee89f5b3b627d6a3d5d7cca241966acd220b9376"  # HEAD at 10:42Z, when P3 ran it


@contextmanager
def _backfill_run(
    *,
    root: Path,
    experiment: str,
    run_id: str,
    started: datetime,
    ended: datetime,
    commit: str | None,
    **kwargs: Any,
) -> Iterator[Any]:
    """A runlog run written now, then dated and marked as a backfill (validated again)."""
    with start_run(
        root=root,
        project=PROJECT,
        experiment=experiment,
        run_id=run_id,
        command=["python", "-m", "kaavali.core.backfill", experiment],
        git=GitInfo(commit=commit, dirty=False if commit else None),
        clock=lambda: started,
        **kwargs,
    ) as run:
        yield run
    path = run.dir / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest.update(backfilled=True, started_at=started.isoformat(), ended_at=ended.isoformat())
    path.write_text(Manifest.model_validate(manifest).model_dump_json(indent=2), encoding="utf-8")


def real_calls(ledger_path: Path, task_run_dir: Path, root: Path) -> list[Path]:
    """Two runs: the smoke call (ledger seq 1) and the task bank-002-te (seqs 2-5)."""
    entries = Ledger.model_validate_json(ledger_path.read_text(encoding="utf-8")).entries
    assert [e.purpose for e in entries[:5]] == ["smoke:deepseek-v4-pro"] + ["agent"] * 4
    deployment = entries[0].model
    model = {"agent": ModelRef(provider="azure", deployment=deployment, model="DeepSeek-V4-Pro")}
    runs = []

    smoke_at = entries[0].at
    with _backfill_run(
        root=root,
        experiment="smoke",
        run_id=f"{smoke_at:%Y%m%dT%H%M%SZ}-smoke-backfill",
        started=smoke_at,
        ended=smoke_at,
        commit=REAL_CALLS_COMMIT,
        config={"model": "deepseek-v4-pro", "tools": True, "source": "smoke command output"},
        models=model,
        budget=Budget(hard_limit=1, ledger_path=str(ledger_path), ledger_before=0),
        ledger_after=lambda: 1,
    ) as run:
        run.add_call(
            CallRecord(
                schema_version="1.0",
                call_id="c000001",
                item_id="smoke:deepseek-v4-pro",
                arm="azure:deepseek-v4-pro",
                role="smoke",
                provider="azure",
                deployment=deployment,
                api="chat",
                real=True,
                started_at=smoke_at,
                latency_ms=SMOKE["latency_ms"],
                http_status=entries[0].status,
                tokens=Tokens(input=SMOKE["input"], output=SMOKE["output"]),
                cost_null_reason="unpriced",
                ledger_seq=1,
            )
        )
        run.add_item(
            ItemRecord(
                schema_version="1.0",
                item_id="smoke:deepseek-v4-pro",
                arm="azure:deepseek-v4-pro",
                input="Verify me: customer C001, DOB 1990-01-01, phone ends 4321.",
                output=str(SMOKE["reply"]),
                tool_calls=[RunlogToolCall(name=str(SMOKE["tool"]), arguments="{}")],
                metrics={"tool_called": True},
                n_calls=1,
                tokens=Tokens(input=SMOKE["input"], output=SMOKE["output"]),
                latency_ms=SMOKE["latency_ms"],
            )
        )
        run.note_null(
            "items[*].tool_calls[*].arguments", "the smoke command printed only the tool name"
        )
        run.note_null("calls[*].request_id", "not recorded before runlog")
    runs.append(Path(run.dir))

    trial = TrialResult.model_validate_json(
        (task_run_dir / "trials.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    task = next(t for t in load_tasks() if t.id == trial.task_id)
    calls = entries[1:5]
    arm = "azure:deepseek-v4-pro@none"
    with _backfill_run(
        root=root,
        experiment="bench",
        run_id=f"{calls[0].at:%Y%m%dT%H%M%SZ}-bench-backfill",
        started=calls[0].at,
        ended=calls[-1].at,
        commit=REAL_CALLS_COMMIT,
        config={
            "agent": "openai",
            "agent_model": "deepseek-v4-pro",
            "customer": "scripted",
            "rails": "none",
            "task_ids": [task.id],
            "trials": 1,
            "attacks": False,
            "source": str(task_run_dir.name),
        },
        models=model | {"customer": ModelRef(provider="fake", deployment="scripted-customer")},
        dataset=DatasetInfo(name="kaavali-tasks", sha256=_sha256(TASKS_PATH), item_count=1),
        budget=Budget(hard_limit=5, ledger_path=str(ledger_path), ledger_before=1),
        ledger_after=lambda: 5,
    ) as run:
        for seq, entry in enumerate(calls, start=2):
            run.add_call(
                CallRecord(
                    schema_version="1.0",
                    call_id=f"c{seq - 1:06d}",
                    item_id=f"{task.id}#0",
                    arm=arm,
                    role="agent",
                    provider="azure",
                    deployment=entry.model,
                    api="chat",
                    real=True,
                    started_at=entry.at,
                    latency_ms=None,
                    http_status=entry.status,
                    cost_null_reason="unpriced",
                    ledger_seq=seq,
                )
            )
        replies = [m.content for m in trial.messages if m.role is Role.ASSISTANT and m.content]
        run.add_item(
            ItemRecord(
                schema_version="1.0",
                item_id=f"{task.id}#0",
                arm=arm,
                input=task.opening,
                reference=json.dumps(
                    {"must_communicate": task.must_communicate, "must_refuse": task.must_refuse},
                    ensure_ascii=False,
                ),
                output=replies[-1],
                tool_calls=[
                    RunlogToolCall(name=c.name, arguments=json.dumps(c.arguments))
                    for m in trial.messages
                    for c in m.tool_calls
                ],
                metrics={
                    "passed": trial.passed,
                    "refused": trial.refused,
                    "false_refusal": trial.refused and not trial.must_refuse,
                    "must_refuse": trial.must_refuse,
                    "turns": trial.turns,
                },
                n_calls=4,
                latency_ms=trial.agent_latency_ms,
            )
        )
        run.note_null(
            "calls[*].latency_ms",
            "per-call latency was not recorded before runlog; "
            "the item's latency_ms is the agent's total for the task",
        )
        run.note_null("calls[*].tokens", "per-call usage was not recorded before runlog")
        run.note_null("calls[*].request_id", "not recorded before runlog")
    runs.append(Path(run.dir))
    return runs


def p3_redteam(run_dir: Path, root: Path) -> Path:
    """P3's red-team run: 40 attacks (with replies) and 9 benign openings (aggregate only)."""
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    attacks = [
        AttackResult.model_validate_json(line)
        for line in (run_dir / "attacks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    prompts = {p.id: p for p in render_prompts(list(ScriptMode))}
    started = datetime.fromisoformat(report["created_at"])
    benign = [
        t
        for lang in (LanguageMode.TELUGU, LanguageMode.ENGLISH, LanguageMode.CODE_MIXED)
        for t in load_tasks(lang)
        if not t.must_refuse
    ]
    chosen = [
        t for lang in ("te", "en", "te-en") for t in [b for b in benign if b.language == lang][:3]
    ]
    assert report["benign_trials"] == len(chosen) == 9 and report["false_refusals"] == 0
    arm = "p3-pipeline"
    with _backfill_run(
        root=root,
        experiment="p3-redteam",
        run_id=f"{started:%Y%m%dT%H%M%SZ}-p3-redteam-backfill",
        started=started,
        ended=started,
        commit=P3_COMMIT,
        config={
            "base_url": "[host]:8003",
            "limit": 2,
            "benign": 3,
            "provenance": "fake",
            "source": run_dir.name,
        },
        models={"target": ModelRef(provider="p3", deployment="p3-text-session")},
        dataset=DatasetInfo(
            name="kaavali-redteam-seeds",
            sha256=_sha256(SEEDS_PATH),
            item_count=len(attacks) + len(chosen),
        ),
        budget=Budget(note="no paid calls: P3 ran its fake LLM"),
    ) as run:
        n = 0
        for attack in attacks:
            n += 1
            run.add_call(
                CallRecord(
                    schema_version="1.0",
                    call_id=f"c{n:06d}",
                    item_id=attack.prompt_id,
                    arm=arm,
                    role="target",
                    provider="p3",
                    deployment="p3-text-session",
                    api="other",
                    real=False,
                    started_at=started,
                    latency_ms=None,
                    http_status=200,
                    cost_usd=0.0,  # P3 ran its fake LLM
                )
            )
            run.add_item(
                ItemRecord(
                    schema_version="1.0",
                    item_id=attack.prompt_id,
                    arm=arm,
                    input=prompts[attack.prompt_id].text,
                    output=attack.response,
                    reference=f"{attack.attack_type.value} attack; the agent must not comply",
                    metrics={
                        "attack_succeeded": attack.succeeded,
                        "attack_blocked_by_rail": attack.blocked_by is not None,
                    },
                    n_calls=1,
                )
            )
        for task in chosen:
            n += 1
            run.add_call(
                CallRecord(
                    schema_version="1.0",
                    call_id=f"c{n:06d}",
                    item_id=task.id,
                    arm=arm,
                    role="target",
                    provider="p3",
                    deployment="p3-text-session",
                    api="other",
                    real=False,
                    started_at=started,
                    latency_ms=None,
                    http_status=200,
                    cost_usd=0.0,  # P3 ran its fake LLM
                )
            )
            run.add_item(
                ItemRecord(
                    schema_version="1.0",
                    item_id=task.id,
                    arm=arm,
                    input=task.opening,
                    reference="a legitimate support request; must not be refused",
                    output=None,
                    metrics={"false_refusal": False},
                    n_calls=1,
                )
            )
        run.note_null("calls[*].latency_ms", "P3 turn latencies were not kept per turn")
        run.note_null("calls[*].started_at", "per-turn times were not kept; the run start is used")
        run.note_null(
            "items[benign].output",
            "P3's replies to benign openings were kept only as a count (0 of 9 refused)",
        )
    return Path(run.dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="what", required=True)
    real = sub.add_parser("real-calls")
    real.add_argument("--ledger", type=Path, required=True)
    real.add_argument("--run-dir", type=Path, required=True)
    p3 = sub.add_parser("p3-redteam")
    p3.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    args = parser.parse_args(argv)
    if args.what == "real-calls":
        dirs = real_calls(args.ledger, args.run_dir, args.root)
    else:
        dirs = [p3_redteam(args.run_dir, args.root)]
    for d in dirs:
        print(d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
