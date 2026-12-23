"""Experiment-history storage against SQLite (stands in for PostgreSQL)."""
import json

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from sqlalchemy import create_engine

from ai4s_sds.search.memory.extractor import extract_experiment_data, filter_useless_messages
from ai4s_sds.search.memory.history import (
    ExperimentHistoryManager as H,
    save_exact_record,
    search_failed_recipes,
    search_successful_recipes,
)
from ai4s_sds.search.memory.models import Base


@pytest.fixture
def sqlite_db(monkeypatch):
    from ai4s_sds.db import db

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    monkeypatch.setattr(db, "_engine", engine)
    monkeypatch.setattr(db, "ensure_ready", lambda: None)
    yield engine
    monkeypatch.setattr(db, "_engine", None)


def test_fingerprint_is_order_and_case_insensitive():
    assert H.generate_fingerprint(["B ", "a"]) == H.generate_fingerprint(["A", "b"]) == "a|b"


def test_save_dedup_and_sample(sqlite_db):
    save_exact_record(["苯甲醚", "乙酸正丁酯"], {"RED": 0.7}, {"verdict": "PASS", "score": 9, "insight": "好"}, {"苯甲醚": 50, "乙酸正丁酯": 50})
    save_exact_record(["乙酸正丁酯", "苯甲醚"], {"RED": 0.9}, {"verdict": "FAIL", "score": 1, "insight": "重复"}, {"苯甲醚": 10, "乙酸正丁酯": 90})
    save_exact_record(["丙酮"], {"RED": 2.0}, {"verdict": "FAIL", "score": 2, "insight": "差"}, {"丙酮": 100})

    records = H.fetch_all_records(strict=True)
    assert len(records) == 2  # second save is a duplicate fingerprint
    assert "苯甲醚: 50%" in search_successful_recipes.invoke({"min_score": 7})
    assert "丙酮: 100%" in search_failed_recipes.invoke({"max_score": 4})


def test_extract_experiment_data_uses_last_valid_verify():
    good = {"verdict": "PASS", "optimized_recipe": {"苯甲醚": 60, "MIBK": 40}, "metrics": {"RED_target": 0.7}}
    msgs = [
        HumanMessage(content="任务"),
        ToolMessage(content=json.dumps(good, ensure_ascii=False), tool_call_id="1", name="verify_mixture_performance"),
        ToolMessage(content=json.dumps({"verdict": "ERROR"}), tool_call_id="2", name="verify_mixture_performance"),
        ToolMessage(content="ignored", tool_call_id="3", name="get_dataset"),
    ]
    filtered = filter_useless_messages(msgs)
    assert len(filtered) == 3
    data = extract_experiment_data(filtered)
    assert data["solvent_names"] == ["苯甲醚", "MIBK"]
    assert data["metrics"] == {"RED_target": 0.7}
