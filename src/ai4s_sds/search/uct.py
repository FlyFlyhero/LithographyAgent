"""
uct.py
主流程 MCTS 搜索（含记忆存储）。
"""
from typing import Dict

from ..db import db
from ..log import get_logger, get_tracker
from .base import BaseMCTSSearch
from .node import TreeState
from .memory import extract_experiment_data, filter_useless_messages, interface_reviewer, save_exact_record

logger = get_logger(__name__)


def _build_memory_record(filtered_messages, experience) -> Dict:
    """提取实验数据并构造统一的存储结构"""
    structured = extract_experiment_data(messages=filtered_messages)
    return {
        "solvent_names": structured["solvent_names"],
        "recipe": structured["recipe"],
        "metrics": structured["metrics"],
        "verdict": "PASS" if experience.score >= 7 else "FAIL",
        "score": experience.score,
        "insight": experience.insight,
    }


class UCTSearch(BaseMCTSSearch):
    """
    带记忆存储的主流程搜索。
    每次 MCTS 迭代后自动将结果存入实验记录库。
    """

    def _memory_node(self, state: TreeState) -> Dict:
        tracker = get_tracker("memory_system")
        history = state.get("latest_step_conversation")
        if not history:
            tracker.warning("无历史记录，跳过记忆存储")
            return state

        try:
            filtered = filter_useless_messages(history)
            experience = interface_reviewer(conversation=filtered, db_manager=db)
            record = _build_memory_record(filtered, experience)

            if record["solvent_names"]:
                save_exact_record(
                    solvents=record["solvent_names"],
                    metrics=record["metrics"],
                    critic_result={
                        "verdict": record["verdict"],
                        "score": record["score"],
                        "insight": record["insight"],
                    },
                    optimized_recipe=record["recipe"],
                )
            tracker.success("记忆存储完成")
        except Exception as e:
            tracker.error("记忆模块出错", error=e)

        return state
