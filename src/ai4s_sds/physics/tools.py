"""LangChain tools exposed to the agents.

The docstrings are part of the prompt the LLM sees; edit them with care.
"""
from __future__ import annotations

import os
from typing import Any, List

import pandas as pd
from langchain.tools import tool

from ..log import get_logger
from ..settings import get_settings
from . import client
from .solvent_db import build_solvent_list_from_names, load_solvent_table

logger = get_logger(__name__)


@tool
def audit_mixture_physics(candidate_solvent_names: list[str]) -> dict:
    """
    物理极限审计工具（候选库级）：
    调用后端 /audit_solvent，评估“这批候选溶剂库在最优情况下能达到什么物理上限”。

    【适用场景】
    - 早期筛选候选溶剂池是否值得继续探索
    - 判断某一批候选名单是否具备潜力

    【不适用场景】
    - 不适合审核 Generator 已经给出的“具体配方比例”
    - 若要审具体配方，请改用 audit_fixed_mixture

    Args:
        candidate_solvent_names: 溶剂名称列表，例如 ["溴苯", "2-丁酮", "甲苯"]

    Returns:
        dict: 包含 audit_verdict / score / metrics / optimized_recipe
    """
    try:
        candidate_data = build_solvent_list_from_names(candidate_solvent_names)

        if not candidate_data:
            return {
                "audit_verdict": "FAIL",
                "error": "提供的溶剂列表无法解析为有效数据。",
                "metrics": {},
            }

        result = client.audit_solvent_pool(candidate_solvent_names)
        return result

    except ValueError as e:
        return {
            "audit_verdict": "FAIL",
            "error": f"溶剂识别失败: {str(e)}",
            "suggestion": "请修正溶剂名称后重新提交审计。",
            "metrics": {},
        }

    except Exception as e:
        return {
            "audit_verdict": "FAIL",
            "error": f"审计引擎连接中断: {str(e)}",
        }


@tool
def verify_mixture_performance(recipe: dict[str, float]) -> dict[str, Any]:
    """
    【配方验证工具】
    输入经过工程修正后的配方比例，基于真实数据库验证其物理性能。

    这个工具现在不再只用“能溶 + 安全”做二元判断，
    而是优先透传后端严格审计结果：
    - 若后端已经返回 verdict / score / hard_fail_tags，则直接使用
    - 若后端还是旧格式，则退回到兼容模式

    Args:
        recipe: 溶剂配方字典，如 {"环己酮": 60, "二丙酮醇": 20, "3-乙氧基丙酸乙酯": 20}
                只支持溶剂中文名
                数值支持百分比 (0-100) 或 小数 (0-1)，但必须统一。

    Returns:
        dict:
            {
              "verdict": "PASS/WARN/FAIL/ERROR",
              "score": ...,
              "hard_fail_tags": [...],
              "optimized_recipe": {...},
              "metrics": {...},
              "risk_tags": [...]
            }
    """
    logger.info("Received recipe for verify_mixture_performance: %s", recipe)

    if not recipe:
        return {"verdict": "ERROR", "message": "配方为空"}

    try:
        result = client.verify_fixed_mixture(recipe)

        if result.get("error"):
            return {
                "verdict": "ERROR",
                "message": result["error"],
            }

        # --------------------------------------------------
        # 1. 优先使用后端新版严格输出
        # --------------------------------------------------
        if "verdict" in result or "score" in result or "hard_fail_tags" in result:
            final_verdict = result.get("verdict", "ERROR")
            final_score = result.get("score")
            hard_fail_tags = result.get("hard_fail_tags", [])

            # 新版后端可能已经把 metrics 整理好了
            metrics = result.get("metrics")
            if metrics is None:
                metrics = {
                    "RED_target": round(result.get("red_pre", 999.0), 3),
                    "RED_protect": round(result.get("red_post_norm", -999.0), 3),
                    "mix_hsp": [round(x, 2) for x in result.get("mix_hsp", [])],
                    "dist_target": round(result.get("dist_t", -1.0), 3),
                    "dist_protect": round(result.get("dist_p", -1.0), 3),
                    "selectivity_ratio": round(result.get("selectivity_ratio", -1.0), 3),
                    "avg_vm": round(result.get("avg_vm", -1.0), 1),
                    "avg_bp": round(result.get("avg_bp", -1.0), 1),
                    "fast_fraction": round(result.get("fast_fraction", -1.0), 2),
                    "anchor_fraction": round(result.get("anchor_fraction", -1.0), 2),
                    "heavy_fraction": round(result.get("heavy_fraction", -1.0), 2),
                    "dissolve_status": "OK" if result.get("is_dissolvable") else "FAIL",
                    "protect_status": "OK" if result.get("is_safe") else "FAIL",
                    "swelling_risk": bool(result.get("is_swelling_risk", False)),
                    "slow_diffusion_risk": bool(result.get("slow_diffusion_risk", False)),
                    "weak_anchor_risk": bool(result.get("weak_anchor_risk", False)),
                    "low_fast_risk": bool(result.get("low_fast_risk", False)),
                }

            return {
                "verdict": final_verdict,
                "score": final_score,
                "hard_fail_tags": hard_fail_tags,
                "optimized_recipe": recipe,
                "metrics": metrics,
                "risk_tags": result.get("risk_tags", []),
            }

        # --------------------------------------------------
        # 2. 兼容旧后端：如果 verify_fixed_mixture_debug 还是旧格式，
        #    就不要轻易 PASS，只要有明显动力学风险就降级为 WARN
        # --------------------------------------------------
        is_dissolvable = bool(result.get("is_dissolvable"))
        is_safe = bool(result.get("is_safe"))
        is_swelling_risk = bool(result.get("is_swelling_risk", False))
        slow_diffusion_risk = bool(result.get("slow_diffusion_risk", False))
        weak_anchor_risk = bool(result.get("weak_anchor_risk", False))
        low_fast_risk = bool(result.get("low_fast_risk", False))

        avg_vm = float(result.get("avg_vm", -1.0))
        avg_bp = float(result.get("avg_bp", -1.0))
        fast_fraction = float(result.get("fast_fraction", -1.0))
        heavy_fraction = float(result.get("heavy_fraction", -1.0))

        hard_fail_tags: list[str] = []

        if not is_dissolvable:
            hard_fail_tags.append("THERMO_FAIL")
        if not is_safe:
            hard_fail_tags.append("OVER_AGGRESSIVE_TO_POST")
        if (avg_bp > 205.0) or (avg_vm > 170.0) or (fast_fraction <= 0.02 and heavy_fraction >= 0.85):
            hard_fail_tags.append("SEVERE_SLOW_KINETICS")

        if hard_fail_tags:
            final_verdict = "FAIL"
            final_score = 0
        else:
            risk_count = sum([
                1 if is_swelling_risk else 0,
                1 if slow_diffusion_risk else 0,
                1 if weak_anchor_risk else 0,
                1 if low_fast_risk else 0,
            ])

            if risk_count == 0 and is_dissolvable and is_safe:
                final_verdict = "PASS"
                final_score = 8
            elif is_dissolvable and is_safe:
                final_verdict = "WARN"
                final_score = 5
            else:
                final_verdict = "FAIL"
                final_score = 0

        return {
            "verdict": final_verdict,
            "score": final_score,
            "hard_fail_tags": hard_fail_tags,
            "optimized_recipe": recipe,
            "metrics": {
                "RED_target": round(result.get("red_pre", 999.0), 3),
                "RED_protect": round(result.get("red_post_norm", -999.0), 3),
                "mix_hsp": [round(x, 2) for x in result.get("mix_hsp", [])],
                "dist_target": round(result.get("dist_t", -1.0), 3),
                "dist_protect": round(result.get("dist_p", -1.0), 3),
                "selectivity_ratio": round(result.get("selectivity_ratio", -1.0), 3),
                "avg_vm": round(result.get("avg_vm", -1.0), 1),
                "avg_bp": round(result.get("avg_bp", -1.0), 1),
                "fast_fraction": round(result.get("fast_fraction", -1.0), 2),
                "anchor_fraction": round(result.get("anchor_fraction", -1.0), 2),
                "heavy_fraction": round(result.get("heavy_fraction", -1.0), 2),
                "dissolve_status": "OK" if is_dissolvable else "FAIL",
                "protect_status": "OK" if is_safe else "FAIL",
                "swelling_risk": is_swelling_risk,
                "slow_diffusion_risk": slow_diffusion_risk,
                "weak_anchor_risk": weak_anchor_risk,
                "low_fast_risk": low_fast_risk,
            },
            "risk_tags": result.get("risk_tags", []),
        }

    except Exception as e:
        logger.exception("verify_mixture_performance failed")
        return {
            "verdict": "ERROR",
            "message": f"配方验证失败: {str(e)}",
        }


@tool
def audit_fixed_mixture(recipe: dict[str, float]) -> dict[str, Any]:
    """
    配方审核工具（具体配方级，推荐给 Critic 使用）：
    输入一个具体配方，调用后端 /audit_mixture 给出审核结论和评分。

    【适用场景】
    - Critic 审核 Generator 提出的具体配方
    - 判断一个给定方案是否值得通过/警告/驳回

    Args:
        recipe: 配方字典，如
            {"溴苯": 50, "2-丁酮": 30, "甲苯": 20}

    Returns:
        dict:
            {
              "audit_verdict": "PASS/WARN/FAIL",
              "score": ...,
              "metrics": {...},
              "risk_tags": [...]
            }
    """
    logger.info("Received recipe for audit_fixed_mixture: %s", recipe)

    if not recipe:
        return {"audit_verdict": "FAIL", "error": "配方为空"}

    try:
        result = client.audit_fixed_mixture(recipe)

        if result.get("error"):
            return {
                "audit_verdict": "FAIL",
                "error": result["error"],
            }

        return result

    except Exception as e:
        logger.exception("audit_fixed_mixture failed")
        return {
            "audit_verdict": "FAIL",
            "error": f"配方审计失败: {str(e)}",
        }


@tool
def load_solvent_data(names: List[str] = None) -> pd.DataFrame:
    """
    Parameters
    ----------
    names : Optional[List[str]], optional
        要查询的溶剂中文名称列表。若为 None，返回完整数据集。
    Returns
    -------
    pd.DataFrame
        匹配的溶剂数据。若无匹配项，返回空 DataFrame（保留列结构）。
    Examples
    --------
    >>> df = load_solvent_data()  # 获取全部数据
    >>> df = load_solvent_data(names=["丙酮", "乙醇"])
    """
    return load_solvent_table(names=names)
    


@tool
def get_dataset(is_soluble: bool, is_post_exposure: bool) -> pd.DataFrame:
    """
    根据溶解状态和曝光阶段，读取对应的数据集。

    参数:
        is_soluble (bool): True 表示 "溶", False 表示 "不容"
        is_post_exposure (bool): True 表示 "曝光后", False 表示 "曝光前"

    返回:
        pd.DataFrame: 包含 name, delta_d, delta_p, delta_h 列的数据框
    例如：  is_soluble (bool): True is_post_exposure (bool): True :获取的就是能够溶解曝光后物质的溶剂
    """
    DATA_CONFIG = {
        True: {  # 溶
            True: "post_in.csv",   # 曝光后
            False: "pre_in.csv",   # 曝光前
        },
        False: {  # 不容
            True: "post_out.csv",  # 曝光后
            False: "pre_out.csv",  # 曝光前
        },
    }
    try:
        file_path = get_settings().paths.solvent_data_dir / DATA_CONFIG[is_soluble][is_post_exposure]
        logger.info(f"正在读取文件: {file_path}")
    except KeyError:
        raise ValueError(f"未找到对应的配置: 溶解={is_soluble}, 曝光后={is_post_exposure}")
    # 2. 检查文件是否存在
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到 CSV 文件: {file_path}，请检查 config.toml 中的 paths.solvent_data_dir。")

    # 3. 读取 CSV 文件
    # 使用 utf-8-sig 兼容 Excel 生成的 CSV，防止中文乱码
    df = pd.read_csv(file_path, encoding='utf-8-sig')

    # 4. 数据清洗（核心步骤）
    # 去除列名的前后空格，防止因为 Excel 里的空格导致找不到列
    df.columns = [str(col).strip() for col in df.columns]
    
    # 定义需要的列
    required_columns = ['name','smiles' ,'delta_d', 'delta_p', 'delta_h','蒸气危害 (VHI)','生物蓄积 (logKow)','反应活性 (MIR)','挥发稳定性 (Evap)','综合评价总结']
    
    # 检查是否包含所有必需列
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"文件 {file_path} 缺少必要的列: {missing_cols}")

    # 5. 只返回需要的列，并去除可能存在的全空行
    return df[required_columns].dropna(how='all')
