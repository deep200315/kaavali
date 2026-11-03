"""The secret scan finds planted secrets without printing them, and the repo itself is clean."""

import subprocess
from pathlib import Path

import pytest

from kaavali.core.secret_scan import env_secrets, main, scan

pytestmark = pytest.mark.unit
PROJECT = Path(__file__).resolve().parents[1]
REAL_ENV = PROJECT.parent / ".env.azure"


def _repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    return tmp_path


def test_finds_planted_values_hosts_and_tokens(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repo(tmp_path / "repo")
    env = tmp_path / ".env.azure"
    key = "planted-key-0123456789abcdef"
    env.write_text(
        f"AZURE_X_API_KEY={key}\nAZURE_X_BASE_URL=https://private-res.example.com/openai/v1\n"
        "AZURE_X_DEPLOYMENT=public-model-name\n",
        encoding="utf-8",
    )
    (repo / "notes.md").write_text(f"oops {key}\n", encoding="utf-8")
    (repo / ".kaavali").mkdir()
    (repo / ".kaavali" / "log.jsonl").write_text('{"url": "private-res.example.com"}\n')
    (repo / "token.txt").write_text("hf_" + "a" * 34 + "\n")
    (repo / "README.md").write_text("we use public-model-name\n")  # not a secret
    subprocess.run(["git", "add", "notes.md", "token.txt", "README.md"], cwd=repo, check=True)
    kinds = {(f.path, f.kind) for f in scan(repo, env_secrets(env))}
    assert ("notes.md", "value of AZURE_X_API_KEY") in kinds
    assert (".kaavali/log.jsonl", "host of AZURE_X_BASE_URL") in kinds
    assert ("token.txt", "hugging face token") in kinds
    assert not any(path == "README.md" for path, _ in kinds)
    assert main(["--root", str(repo), "--env-file", str(env)]) == 1
    out = capsys.readouterr().out
    assert key not in out and "private-res" not in out  # paths and kinds only


@pytest.mark.integration
def test_this_repo_and_its_outputs_hold_no_secret(capsys: pytest.CaptureFixture[str]) -> None:
    """The canary: the owner's real Azure values, in memory only, appear nowhere here."""
    if not REAL_ENV.is_file():
        pytest.skip("no ../.env.azure on this machine")
    assert main(["--root", str(PROJECT), "--env-file", str(REAL_ENV)]) == 0
    assert "SECRET" not in capsys.readouterr().out
