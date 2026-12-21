"""Download and locate GGUF files. Only downloads touch the network."""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import hf_hub_download

from .registry import ModelSpec, get_model


def models_dir() -> Path:
    base = os.environ.get("LOCALMODEL_HOME", str(Path.home() / ".localmodel"))
    path = Path(base) / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def model_path(spec: ModelSpec) -> Path:
    return models_dir() / spec.id / spec.filename


def is_installed(spec: ModelSpec) -> bool:
    return model_path(spec).is_file()


def pull(model_id: str) -> Path:
    """Download a model into the local store. Needs internet once."""
    spec = get_model(model_id)
    target_dir = models_dir() / spec.id
    target_dir.mkdir(parents=True, exist_ok=True)
    from .auth import get_token

    downloaded = hf_hub_download(
        repo_id=spec.hf_repo,
        filename=spec.filename,
        local_dir=str(target_dir),
        token=get_token(),
    )
    return Path(downloaded)


def installed_models() -> list[str]:
    root = models_dir()
    return sorted(p.name for p in root.iterdir() if p.is_dir() and any(p.glob("*.gguf")))
