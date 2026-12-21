"""Hugging Face token storage. Order of precedence: HF_TOKEN env var, then the saved file."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from .store import models_dir


def token_path() -> Path:
    return models_dir().parent / "hf_token"


def get_token() -> Optional[str]:
    env = os.environ.get("HF_TOKEN", "").strip()
    if env:
        return env
    path = token_path()
    if path.is_file():
        saved = path.read_text(encoding="utf-8").strip()
        return saved or None
    return None


def save_token(token: str) -> Path:
    path = token_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Create the file owner-only from the start, so the token is never world-readable.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(token.strip() + "\n")
    os.chmod(path, 0o600)
    return path


def clear_token() -> bool:
    path = token_path()
    if path.is_file():
        path.unlink()
        return True
    return False


def check_token(token: str) -> str:
    """Return the Hugging Face username for a valid token; raises on an invalid one."""
    from huggingface_hub import HfApi

    info = HfApi().whoami(token=token)
    return info["name"]
