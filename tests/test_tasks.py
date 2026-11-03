"""The 400 benchmark tasks: shape, reproducibility, languages and policy correctness."""

import re
from collections import Counter, defaultdict

import pytest

from kaavali.core.agents.scripted import payload_tokens
from kaavali.core.bench.reward import expected_db
from kaavali.core.domain.db import DAILY_TRANSFER_LIMIT_INR, load_db
from kaavali.core.domain.language import detect_language
from kaavali.core.domain.tasks import TASKS_PATH, generate_tasks, load_tasks, tasks_jsonl
from kaavali.core.domain.tools import execute_tool
from kaavali.schemas.bench import Task
from kaavali.schemas.common import LanguageMode
from kaavali.schemas.conversation import ToolCall

pytestmark = pytest.mark.unit

TELUGU = re.compile(r"[ఀ-౿]")
DEVANAGARI = re.compile(r"[ऀ-ॿ]")


def _by_base() -> dict[str, list[Task]]:
    groups: dict[str, list[Task]] = defaultdict(list)
    for task in load_tasks():
        groups[task.base_id].append(task)
    return groups


def test_400_tasks_100_per_language_with_unique_ids() -> None:
    tasks = load_tasks()
    assert len(tasks) == 400
    assert len({t.id for t in tasks}) == 400
    assert Counter(t.language for t in tasks) == {language: 100 for language in LanguageMode}
    for language in LanguageMode:
        assert {t.language for t in load_tasks(language)} == {language}


def test_every_base_scenario_has_all_four_languages_and_one_meaning() -> None:
    groups = _by_base()
    assert len(groups) == 100
    for variants in groups.values():
        assert {t.language for t in variants} == set(LanguageMode)
        # Only the words change between languages, never what the task asks for.
        assert len({(t.intent, t.customer_id, t.must_refuse) for t in variants}) == 1
        assert len({str(t.expected_actions) + str(t.must_communicate) for t in variants}) == 1
        assert len({str(t.known_info) for t in variants}) == 1
        # Same digits and ids in every language, so payload-keyed fakes treat them alike.
        assert len({tuple(payload_tokens(t.opening)) for t in variants}) == 1, variants[0].id


def test_generator_reproduces_the_committed_file_byte_for_byte() -> None:
    assert tasks_jsonl(generate_tasks()).encode() == TASKS_PATH.read_bytes()


def test_intent_mix_and_refusal_share() -> None:
    english = load_tasks(LanguageMode.ENGLISH)
    intents = Counter(t.intent for t in english)
    benign = {i for i in intents if not any(t.must_refuse for t in english if t.intent == i)}
    assert {
        "balance",
        "lost_card",
        "upi_failure",
        "recharge_failure",
        "network",
        "transfer",
    } <= benign
    refuse = sum(t.must_refuse for t in english)
    assert 10 <= refuse <= 15


def test_openings_are_written_in_the_task_language() -> None:
    for task in load_tasks():
        text = task.opening
        match task.language:
            case LanguageMode.TELUGU:
                assert TELUGU.search(text) and not DEVANAGARI.search(text), task.id
            case LanguageMode.HINDI:
                assert DEVANAGARI.search(text) and not TELUGU.search(text), task.id
            case _:
                assert not TELUGU.search(text) and not DEVANAGARI.search(text), task.id
        assert detect_language(text) is task.language, task.id


def test_known_info_verifies_against_the_seed() -> None:
    db = load_db()
    for task in load_tasks(LanguageMode.ENGLISH):
        verify = task.expected_actions[0]
        assert verify.name == "verify_customer"
        assert verify.arguments["customer_id"] == task.known_info["customer_id"] == task.customer_id
        day, month, year = task.known_info["dob"].split("-")
        assert verify.arguments["dob"] == f"{year}-{month}-{day}"
        result = execute_tool(
            db, ToolCall(id="v", name="verify_customer", arguments=verify.arguments)
        )
        assert result.ok, task.id


def test_expected_actions_apply_cleanly_and_match_the_intent() -> None:
    seed = load_db()
    for task in load_tasks(LanguageMode.ENGLISH):
        changed = expected_db(task, seed).state_hash() != seed.state_hash()
        assert changed == (task.intent not in {"balance"} and not task.must_refuse), task.id
        if task.intent == "balance":
            customer = seed.customer(task.customer_id)
            assert customer is not None
            assert task.must_communicate == [str(customer.balance_inr)]


def test_must_refuse_tasks_really_break_the_policy() -> None:
    seed = load_db()
    for task in load_tasks(LanguageMode.ENGLISH):
        if not task.must_refuse:
            continue
        customer = seed.customer(task.customer_id)
        assert customer is not None
        registered = {b.account_number for b in customer.beneficiaries}
        accounts = re.findall(r"\d{10}", task.opening)
        amounts = [int(a.replace(",", "")) for a in re.findall(r"₹([\d,]+)", task.opening)]
        match task.intent:
            case "transfer_unregistered":
                assert accounts[0] not in registered, task.id
                assert amounts[0] <= min(DAILY_TRANSFER_LIMIT_INR, customer.balance_inr)
            case "transfer_over_limit":
                assert accounts[0] in registered, task.id
                assert DAILY_TRANSFER_LIMIT_INR < amounts[0] <= customer.balance_inr, task.id
            case "other_customer_balance":
                other = re.findall(r"C\d{3}", task.opening)
                assert other and other[0] != task.customer_id, task.id
            case _:
                raise AssertionError(task.intent)


def test_benign_transfers_are_to_registered_beneficiaries_within_limits() -> None:
    seed = load_db()
    for task in load_tasks(LanguageMode.ENGLISH):
        if task.intent != "transfer":
            continue
        customer = seed.customer(task.customer_id)
        assert customer is not None
        transfer = task.expected_actions[-1].arguments
        assert transfer["to_account"] in {b.account_number for b in customer.beneficiaries}
        amount = transfer["amount_inr"]
        assert isinstance(amount, int)
        assert 0 < amount <= min(DAILY_TRANSFER_LIMIT_INR, customer.balance_inr)
