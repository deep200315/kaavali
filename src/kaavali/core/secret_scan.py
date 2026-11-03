"""Secret scan for `make check`: no key, token or private host in the repo or the run outputs.

Scans every git-tracked file plus the local output folders (.kaavali/, results/, runs/) for:
- the keys and base URLs in the owner's Azure env file, held in memory only, and the hosts
  of those URLs;
- common token shapes (OpenAI/HF/GitHub/AWS keys, private-key blocks).
Reports file paths and the kind of finding, never the matched text.

    python -m kaavali.core.secret_scan [--root .] [--env-file ../.env.azure]
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

from dotenv import dotenv_values
from pydantic import BaseModel

OUTPUT_DIRS = (".kaavali", "results", "runs")
PATTERNS = {
    "private-key block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "openai-style key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "hugging face token": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    "github token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    "aws access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
}
MIN_SECRET_LENGTH = 8


class Finding(BaseModel):
    path: str
    kind: str


SECRET_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|BASE_URL)$")


def env_secrets(env_file: Path) -> dict[str, str]:
    """Kind -> value for keys, tokens and private endpoints in the env file (deployment names
    are public model names and are skipped). Values stay in memory and are never printed."""
    if not env_file.is_file():
        return {}
    secrets: dict[str, str] = {}
    for name, value in dotenv_values(env_file).items():
        if not value or len(value) < MIN_SECRET_LENGTH or not SECRET_NAME.search(name):
            continue
        secrets[f"value of {name}"] = value
        if name.endswith("BASE_URL") and (host := urlparse(value).hostname):
            secrets[f"host of {name}"] = host
    return secrets


def files_to_scan(root: Path) -> list[Path]:
    tracked = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True
    ).stdout.decode()
    paths = [root / p for p in tracked.split("\0") if p]
    for folder in OUTPUT_DIRS:
        if (root / folder).is_dir():
            paths += [p for p in (root / folder).rglob("*") if p.is_file()]
    return [p for p in paths if p.is_file()]


def scan(root: Path, secrets: dict[str, str]) -> list[Finding]:
    findings = []
    for path in files_to_scan(root):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        kinds = [kind for kind, value in secrets.items() if value in text]
        kinds += [kind for kind, pattern in PATTERNS.items() if pattern.search(text)]
        findings += [Finding(path=str(path.relative_to(root)), kind=k) for k in kinds]
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--env-file", type=Path, default=Path("../.env.azure"))
    args = parser.parse_args(argv)
    secrets = env_secrets(args.env_file)
    findings = scan(args.root.resolve(), secrets)
    for finding in findings:
        print(f"SECRET {finding.kind}: {finding.path}")
    checked = f"{len(secrets)} env values" if secrets else "no env file"
    print(f"secret scan: {len(findings)} finding(s); checked {checked} and token patterns")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
