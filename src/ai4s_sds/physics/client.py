"""HTTP client for the physics engine service (see ``physics/engine.py``)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import requests

from ..log import get_logger
from ..settings import get_settings
from .solvent_db import _resolve_mixture_names, build_solvent_list_from_names

logger = get_logger(__name__)


def _url(path: str) -> str:
    return f"{get_settings().physics.engine_url}{path}"


def _target_params() -> tuple[dict, dict]:
    phys = get_settings().physics
    return dict(phys.target), dict(phys.protect)


def engine_alive(timeout: float = 3) -> bool:
    try:
        return requests.get(_url("/health"), timeout=timeout).status_code == 200
    except requests.RequestException:
        return False


def audit_solvent_pool(candidate_solvent_names: List[str]) -> Dict[str, Any]:
    """审计候选溶剂库能优化出的最好结果（前置筛查用，不用于验收具体配方）。"""
    target, protect = _target_params()
    payload = {
        "candidate_solvents": build_solvent_list_from_names(candidate_solvent_names),
        "target_substance": target,
        "protect_substance": protect,
        "epochs": get_settings().physics.audit_epochs,
    }
    try:
        logger.info("正在发送候选库审计请求: %s", candidate_solvent_names)
        response = requests.post(_url("/audit_solvent"), json=payload, timeout=45)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        logger.error("候选库审计请求失败: %s", e)
        return {"error": f"审计引擎连接失败: {str(e)}", "audit_verdict": "FAIL"}


def _mixture_payload(
    mixture: Dict[str, float], candidate_solvent_names: Optional[List[str]]
) -> Dict[str, Any] | None:
    if candidate_solvent_names is None:
        candidate_solvent_names = list(mixture.keys())
    solvent_db = build_solvent_list_from_names(candidate_solvent_names)
    mixture_payload = _resolve_mixture_names(mixture, solvent_db)
    if not mixture_payload:
        return None
    target, protect = _target_params()
    return {
        "solvent_db": solvent_db,
        "mixture": mixture_payload,
        "target_substance": target,
        "protect_substance": protect,
    }


def verify_fixed_mixture(
    mixture: Dict[str, float], candidate_solvent_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """验证一个给定配方，只返回物理结果。比例支持 0-100 或 0-1。"""
    payload = _mixture_payload(mixture, candidate_solvent_names)
    if payload is None:
        return {
            "error": "No recipe components matched the solvent database",
            "unresolved_recipe": list(mixture),
        }
    try:
        logger.info("正在验证给定配方: %s", mixture)
        response = requests.post(_url("/verify_mixture"), json=payload, timeout=30)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        logger.error("配方验证失败: %s", e)
        return {"error": f"verify_mixture 失败: {str(e)}"}


def audit_fixed_mixture(
    mixture: Dict[str, float], candidate_solvent_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """审核一个给定配方并打分（Critic 使用）。"""
    payload = _mixture_payload(mixture, candidate_solvent_names)
    if payload is None:
        return {
            "error": "No recipe components matched the solvent database",
            "audit_verdict": "FAIL",
            "unresolved_recipe": list(mixture),
        }
    try:
        logger.info("正在审计给定配方: %s", mixture)
        response = requests.post(_url("/audit_mixture"), json=payload, timeout=30)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        logger.error("配方审计失败: %s", e)
        return {"error": f"audit_mixture 失败: {str(e)}", "audit_verdict": "FAIL"}
