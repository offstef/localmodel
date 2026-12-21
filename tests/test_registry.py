import os
import stat

import pytest

from localmodel import auth
from localmodel.registry import get_model, load_registry, recommend


def test_token_saved_owner_only_and_read_back(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALMODEL_HOME", str(tmp_path))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    auth.save_token("hf_test123")
    path = auth.token_path()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert auth.get_token() == "hf_test123"
    assert auth.clear_token() is True
    assert auth.get_token() is None


def test_env_token_takes_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALMODEL_HOME", str(tmp_path))
    auth.save_token("hf_saved")
    monkeypatch.setenv("HF_TOKEN", "hf_env")
    assert auth.get_token() == "hf_env"


def test_registry_loads_and_ids_unique():
    models = load_registry()
    assert models, "registry must not be empty"
    ids = [m.id for m in models]
    assert len(ids) == len(set(ids))


def test_every_model_is_commercially_usable():
    for m in load_registry():
        assert m.commercial_use is True, f"{m.id} must allow commercial use"
        assert m.license in {"Apache-2.0", "MIT"}, f"{m.id} has unreviewed license {m.license}"


def test_get_model_unknown_raises():
    with pytest.raises(KeyError):
        get_model("does-not-exist")


def test_recommend_respects_ram():
    small = recommend(ram_gb=2.5)
    assert all(m.min_ram_gb <= 2.5 * 0.6 for m in small)
    big = recommend(ram_gb=32)
    assert len(big) >= len(small)
