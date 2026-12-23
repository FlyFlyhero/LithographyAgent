import pytest

from ai4s_sds.physics.solvent_db import build_solvent_list_from_names, normalize_name
from ai4s_sds.physics.tools import (
    audit_fixed_mixture,
    audit_mixture_physics,
    get_dataset,
    verify_mixture_performance,
)

RECIPE = {"苯甲醚": 50, "乙酸正丁酯": 30, "MIBK": 20}


def test_normalize_name():
    assert normalize_name(" 1，4-丁内酯 ") == "1-4-丁内酯"
    assert normalize_name("N,N-二甲基甲酰胺") == "N-N二甲基甲酰胺"


def test_aliases_resolve_to_table_rows():
    rows = build_solvent_list_from_names(["MIBK", "苯甲醚", "不存在的溶剂"])
    assert {r["name"] for r in rows} == {"4-甲基-2-戊酮", "苯甲醚"}
    assert all(isinstance(r["dD"], float) for r in rows)


@pytest.mark.parametrize("soluble", [True, False])
@pytest.mark.parametrize("post", [True, False])
def test_get_dataset(soluble, post):
    df = get_dataset.invoke({"is_soluble": soluble, "is_post_exposure": post})
    assert len(df) > 0
    assert {"name", "delta_d", "delta_p", "delta_h"} <= set(df.columns)


def test_verify_mixture_performance(engine):
    res = verify_mixture_performance.invoke({"recipe": RECIPE})
    assert res["verdict"] in {"PASS", "WARN", "FAIL"}
    assert set(res["optimized_recipe"]) == set(RECIPE)
    assert "RED_target" in res["metrics"]


def test_verify_unknown_solvent_is_error(engine):
    res = verify_mixture_performance.invoke({"recipe": {"不存在的溶剂": 100}})
    assert res["verdict"] == "ERROR"


def test_audit_fixed_mixture(engine):
    res = audit_fixed_mixture.invoke({"recipe": RECIPE})
    assert res.get("audit_verdict") in {"PASS", "WARN", "FAIL"}


def test_audit_solvent_pool(engine):
    res = audit_mixture_physics.invoke({"candidate_solvent_names": list(RECIPE)})
    assert "error" not in res
    assert res.get("audit_verdict") in {"PASS", "WARN", "FAIL"}


def test_engine_unreachable_returns_error(monkeypatch):
    from ai4s_sds.physics import client

    monkeypatch.setattr(client, "_url", lambda path: "http://127.0.0.1:9" + path)
    res = verify_mixture_performance.invoke({"recipe": RECIPE})
    assert res["verdict"] == "ERROR"
