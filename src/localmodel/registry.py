"""Curated model list and license checks."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    hf_repo: str
    filename: str
    license: str
    commercial_use: bool
    params_b: float
    min_ram_gb: float
    tags: list[str] = field(default_factory=list)


def load_registry() -> list[ModelSpec]:
    data = json.loads(
        resources.files("localmodel").joinpath("models.json").read_text(encoding="utf-8")
    )
    return [ModelSpec(**{k: v for k, v in m.items()}) for m in data["models"]]


def get_model(model_id: str) -> ModelSpec:
    for spec in load_registry():
        if spec.id == model_id:
            return spec
    raise KeyError(f"Unknown model id: {model_id!r}. Run `localmodel list`.")


def recommend(ram_gb: float) -> list[ModelSpec]:
    """Models that fit in RAM with headroom, largest first."""
    fits = [m for m in load_registry() if m.commercial_use and m.min_ram_gb <= ram_gb * 0.6]
    return sorted(fits, key=lambda m: m.params_b, reverse=True)
