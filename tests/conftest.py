import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("AI4S_SDS_CONFIG", str(REPO / "config.toml"))


@pytest.fixture(autouse=True)
def _restore_settings():
    """Tests may load other configs; always restore the repo config afterwards."""
    from ai4s_sds.settings import load_settings

    yield
    load_settings(REPO / "config.toml")


@pytest.fixture
def engine(monkeypatch):
    """Route the physics client's HTTP calls to an in-process engine."""
    from fastapi.testclient import TestClient

    from ai4s_sds.physics import client
    from ai4s_sds.physics.engine import app
    from ai4s_sds.settings import get_settings

    tc = TestClient(app)
    base = get_settings().physics.engine_url

    class _Requests:
        RequestException = Exception

        @staticmethod
        def post(url, json=None, timeout=None):
            return tc.post(url[len(base):], json=json)

        @staticmethod
        def get(url, timeout=None):
            return tc.get(url[len(base):])

    monkeypatch.setattr(client, "requests", _Requests)
    return tc
