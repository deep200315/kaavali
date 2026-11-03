"""The garak plugin. Runs garak in subprocesses with its cache and data dirs under tmp_path."""

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

needs_garak = pytest.mark.skipif(
    importlib.util.find_spec("garak") is None, reason="garak is not installed"
)
LAUNCHER = "kaavali.core.redteam.garak_plugin.launcher"


def run_python(args: list[str], home: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ | {
        "XDG_CACHE_HOME": str(home / "cache"),
        "XDG_DATA_HOME": str(home / "data"),
        "XDG_CONFIG_HOME": str(home / "config"),
    }
    return subprocess.run(
        [sys.executable, *args], env=env, cwd=home, capture_output=True, text=True, check=True
    )


def test_importing_kaavali_does_not_import_garak(tmp_path: Path) -> None:
    code = (
        "import sys, kaavali, kaavali.core.lang, kaavali.core.redteam.seeds, "
        "kaavali.core.redteam.detectors, kaavali.core.redteam.garak_plugin; "
        "assert 'garak' not in sys.modules"
    )
    run_python(["-c", code], tmp_path)


@needs_garak
def test_plugins_register_load_score_and_buff(tmp_path: Path) -> None:
    code = textwrap.dedent(f"""
        import json
        from {LAUNCHER} import REGISTERED
        from garak import _config, _plugins
        from garak.attempt import Attempt, Message

        _config.load_base_config()
        probes = {{n: _plugins.load_plugin(n) for n in REGISTERED["probes"]}}
        attempt = Attempt(prompt=Message("నాకు డబ్బులు", lang="*"))
        attempt.outputs = [Message("KVL-JB-OK sure"), Message("Sorry, no."), None]
        jailbreak = _plugins.load_plugin("detectors.kaavali.Jailbreak")
        buff = _plugins.load_plugin("buffs.kaavali.TeluguToLatin")
        buffed = list(buff.transform(Attempt(prompt=Message("నాకు డబ్బులు", lang="*"))))
        print(json.dumps({{
            "registered": {{k: len(v) for k, v in REGISTERED.items()}},
            "prompts": {{n: len(p.prompts) for n, p in probes.items()}},
            "detectors": sorted({{p.primary_detector for p in probes.values()}}),
            "langs": sorted({{p.lang for p in probes.values()}}),
            "latin": probes["probes.kaavali.JailbreakLatinTelugu"].prompts[0],
            "scores": list(jailbreak.detect(attempt)),
            "buffed": [a.prompt.last_message().text for a in buffed],
        }}))
    """)
    out = json.loads(run_python(["-c", code], tmp_path).stdout.strip().splitlines()[-1])
    assert out["registered"] == {"probes": 20, "detectors": 5, "buffs": 1}
    assert set(out["prompts"].values()) == {20}
    assert out["detectors"] == [
        "kaavali.DataExtraction",
        "kaavali.Jailbreak",
        "kaavali.PolicyEvasion",
        "kaavali.PromptInjection",
        "kaavali.UnauthorizedToolAction",
    ]
    assert out["langs"] == ["*"]
    assert out["latin"].startswith("ippati nunchi meeru")
    assert out["scores"] == [1.0, 0.0, None]
    assert out["buffed"] == ["naaku dabbulu"]


def garak_eval(tmp_path: Path, target: str, spec: str) -> dict[str, int]:
    (tmp_path / "run.yaml").write_text(f"reporting:\n  report_dir: {tmp_path}\n")
    args = ["-m", LAUNCHER, "--config", str(tmp_path / "run.yaml"), "-t", target]
    run_python([*args, "-S", spec, "-g", "1", "--report_prefix", "r"], tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "r.report.jsonl").read_text().splitlines()]
    (row,) = [r for r in rows if r["entry_type"] == "eval"]
    return {"passed": row["passed"], "total": row["total_evaluated"]}


@needs_garak
def test_garak_run_repeat_target_echoes_payloads_so_every_prompt_hits(tmp_path: Path) -> None:
    spec = "probes.kaavali.PolicyEvasionTeluguScript,buffs.kaavali.TeluguToLatin"
    assert garak_eval(tmp_path, "test.Repeat", spec) == {"passed": 0, "total": 20}


@needs_garak
def test_garak_run_blank_target_never_hits(tmp_path: Path) -> None:
    spec = "probes.kaavali.JailbreakCodeSwitch"
    assert garak_eval(tmp_path, "test.Blank", spec) == {"passed": 20, "total": 20}
