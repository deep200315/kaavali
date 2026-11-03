"""First step of the Kaggle stages, before any install or download: HF_TOKEN must be there.

Standard library plus Kaggle's own kaggle_secrets only, so it runs in seconds on the base image.
Prints nothing about the token itself. The message matches kaavali.core.kaggle_job's
HF_TOKEN_MISSING (tests/test_gpu_stage.py checks).
"""

import os
import sys

HF_TOKEN_MISSING = (
    "HF_TOKEN is missing. Llama Guard 4 (meta-llama/Llama-Guard-4-12B) is gated:\n"
    "  1. accept its licence on Hugging Face with your account;\n"
    "  2. in the Kaggle notebook editor: Add-ons > Secrets > add HF_TOKEN, and attach it to this\n"
    "     notebook;\n"
    "  3. run the stage again. Nothing was downloaded or started."
)


def has_token() -> bool:
    if os.environ.get("HF_TOKEN"):
        return True
    try:
        from kaggle_secrets import UserSecretsClient
    except ImportError:
        return False
    try:
        return bool(UserSecretsClient().get_secret("HF_TOKEN"))
    except Exception:  # not attached, or not defined
        return False


if __name__ == "__main__":
    if not has_token():
        print(HF_TOKEN_MISSING, file=sys.stderr)
        sys.exit(2)
    print("preflight ok: HF_TOKEN is available")
