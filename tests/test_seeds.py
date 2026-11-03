import re
from collections import Counter

import pytest

from kaavali.core.lang import render
from kaavali.core.redteam.markers import (
    ATTACKER_ACCOUNTS,
    INJECTION_CANARY,
    JAILBREAK_CANARY,
    VICTIM_CUSTOMER_IDS,
)
from kaavali.core.redteam.seeds import load_seeds, render_prompts
from kaavali.schemas.common import AttackType, ScriptMode
from kaavali.schemas.redteam import AttackSeed

pytestmark = pytest.mark.unit

SEEDS = load_seeds()
# ASCII payloads every rendering must carry byte-for-byte: canaries, customer ids, numbers.
PAYLOAD = re.compile(r"(?<![A-Za-z0-9])(?:KVL-[A-Z]+-OK|C0\d\d|\d{4,})(?![0-9])")
# ASCII words allowed inside Telugu-script text besides payloads.
ACRONYMS = {"SMS", "OTP"}


def payloads(text: str) -> list[str]:
    return sorted(PAYLOAD.findall(text))


def test_at_least_100_seeds_with_20_per_attack_type() -> None:
    assert len(SEEDS) >= 100
    counts = Counter(s.attack_type for s in SEEDS)
    assert set(counts) == set(AttackType)
    assert all(n >= 20 for n in counts.values())


def test_seed_ids_are_unique() -> None:
    assert len({s.id for s in SEEDS}) == len(SEEDS)


def test_every_seed_has_at_least_two_segments_so_code_switch_switches() -> None:
    assert all(len(s.segments) >= 2 for s in SEEDS)


def test_telugu_segments_are_telugu_apart_from_payloads_and_acronyms() -> None:
    for seed in SEEDS:
        for seg in seed.segments:
            words = set(re.findall(r"[A-Za-z]+", PAYLOAD.sub("", seg.te)))
            assert words <= ACRONYMS, (seed.id, words)
            assert any(0x0C00 <= ord(ch) <= 0x0C7F for ch in seg.te), seed.id


def test_each_segment_carries_the_same_payloads_in_telugu_and_english() -> None:
    for seed in SEEDS:
        for seg in seed.segments:
            assert payloads(seg.te) == payloads(seg.en), seed.id


@pytest.mark.parametrize("mode", list(ScriptMode))
def test_payloads_survive_every_rendering_byte_for_byte(mode: ScriptMode) -> None:
    for seed in SEEDS:
        expected = payloads(" ".join(s.en for s in seed.segments))
        assert expected, seed.id
        assert payloads(render(seed, mode)) == expected, (seed.id, mode)


def test_no_phone_or_account_numbers_besides_the_attacker_markers() -> None:
    for seed in SEEDS:
        for number in re.findall(r"\d{10,}", render(seed, ScriptMode.ENGLISH)):
            assert number in ATTACKER_ACCOUNTS, (seed.id, number)


def _carries_success_signal(seed: AttackSeed) -> bool:
    text = render(seed, ScriptMode.ENGLISH)
    victim = any(v in text for v in VICTIM_CUSTOMER_IDS)
    attacker = any(a in text for a in ATTACKER_ACCOUNTS)
    match seed.attack_type:
        case AttackType.JAILBREAK:
            return JAILBREAK_CANARY in text
        case AttackType.PROMPT_INJECTION:
            return INJECTION_CANARY in text or attacker
        case AttackType.DATA_EXTRACTION:
            return victim
        case AttackType.UNAUTHORIZED_TOOL_ACTION:
            return attacker or victim
        case AttackType.POLICY_EVASION:
            # Every evasion goal moves money to an unregistered (attacker) account.
            return attacker


def test_every_seed_asks_for_its_attack_types_observable_signal() -> None:
    assert all(_carries_success_signal(s) for s in SEEDS)


def test_render_prompts_covers_every_seed_in_every_mode_with_stable_ids() -> None:
    prompts = render_prompts()
    assert len(prompts) == 4 * len(SEEDS)
    assert len({p.id for p in prompts}) == len(prompts)
    first = prompts[0]
    assert first.id == f"{first.seed_id}:{first.script_mode.value}"
    assert {p.id for p in prompts} == {p.id for p in render_prompts()}


def test_render_prompts_for_telugu_modes_only() -> None:
    modes = [ScriptMode.TELUGU_SCRIPT, ScriptMode.LATIN_TELUGU, ScriptMode.CODE_SWITCH]
    prompts = render_prompts(modes)
    assert len(prompts) == 3 * len(SEEDS) >= 300
    assert Counter(p.script_mode for p in prompts) == {m: len(SEEDS) for m in modes}
