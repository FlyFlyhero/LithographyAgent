import re
import shutil

import pytest

from ai4s_sds.settings import ConfigError, get_settings, load_settings

from .conftest import REPO


def test_repo_config_loads():
    s = get_settings()
    assert s.paths.solvent_data_dir == REPO / "data" / "solvents"
    assert s.paths.solvent_data_dir.is_absolute()
    assert s.model("critic").model == "gpt-5.1"
    assert s.model("recaller").extra_body == {"enable_thinking": False}
    assert s.physics.target == {"dD": 18.27, "dP": 7.11, "dH": 8.20, "r0": 6.28}
    assert s.search.use_subagents is False


def test_paths_resolve_relative_to_config_file(tmp_path, monkeypatch):
    shutil.copy(REPO / "config.toml", tmp_path / "config.toml")
    monkeypatch.chdir(REPO.parent)
    s = load_settings(tmp_path / "config.toml")
    assert s.paths.output_dir == tmp_path / "outputs"


def test_missing_api_key_names_the_env_var(monkeypatch):
    from ai4s_sds.llm import get_chat_model

    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        get_chat_model("critic")


def test_chat_model_uses_role_settings(monkeypatch):
    from ai4s_sds.llm import get_chat_model

    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:9/v1")
    m = get_chat_model("critic_fallback")
    assert m.model_name == "deepseek-v4-pro"
    assert m.temperature == 0.3
    assert m.openai_api_base == "http://localhost:9/v1"


def test_undefined_provider_is_rejected(tmp_path):
    text = (REPO / "config.toml").read_text(encoding="utf-8")
    text, n = re.subn(r'(\[models\.critic\][^\n]*\nprovider = )"gateway"', r'\1"nope"', text)
    assert n == 1
    (tmp_path / "config.toml").write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="nope"):
        load_settings(tmp_path / "config.toml")
