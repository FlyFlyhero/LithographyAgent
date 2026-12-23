"""Experiment history: fingerprint-based dedup storage and sampling of past recipes."""
import random
from typing import List, Dict
from sqlalchemy.orm import Session
from sqlalchemy import desc, asc
from langchain.tools import tool

from ...db import db
from ...log import get_logger
from .models import ExperimentRecord

logger = get_logger(__name__)


class ExperimentHistoryManager:
    """
    实验历史记录管理器：统一负责指纹生成、查重、存取、采样等操作。
    所有方法均为静态方法，便于测试和复用。
    """

    @staticmethod
    def _get_engine():
        """返回 SQLAlchemy Engine（首次调用时建表）"""
        db.ensure_ready()
        return db.engine

    @staticmethod
    def generate_fingerprint(solvent_names: List[str]) -> str:
        """生成溶剂组合唯一指纹（排序 + 小写 + 去空格）"""
        if not solvent_names:
            return ""
        cleaned = [str(n).strip().lower() for n in solvent_names if n]
        cleaned.sort()
        return "|".join(cleaned)

    @staticmethod
    def save_record(
        solvents: List[str],
        metrics: dict,
        critic_result: dict,
        optimized_recipe: dict
    ):
        """保存实验记录（去重插入）"""
        fp = ExperimentHistoryManager.generate_fingerprint(solvents)
        engine = ExperimentHistoryManager._get_engine()
        session = Session(engine)
        try:
            exists = session.query(ExperimentRecord).filter_by(fingerprint=fp).first()
            if exists:
                logger.info(f"记录已存在: {fp}")
                return

            new_record = ExperimentRecord(
                fingerprint=fp,
                recipe_json=optimized_recipe,
                physics_metrics=metrics,
                critic_verdict=critic_result.get('verdict', 'UNKNOWN'),
                critic_score=critic_result.get('score', 0),
                critic_summary=critic_result.get('insight', '')
            )
            session.add(new_record)
            session.commit()
            logger.info(f"实验记录已归档: {fp}")
        except Exception as e:
            logger.error(f"保存记录失败: {e}")
        finally:
            session.close()

    @staticmethod
    def fetch_all_records(strict: bool = False) -> List[Dict]:
        """读取数据库中所有实验记录"""
        engine = ExperimentHistoryManager._get_engine()
        session = Session(engine)
        try:
            records = session.query(ExperimentRecord).all()
            return [
                {
                    "fingerprint": rec.fingerprint,
                    "recipe_json": rec.recipe_json,
                    "physics_metrics": rec.physics_metrics,
                    "critic_verdict": rec.critic_verdict,
                    "critic_score": float(rec.critic_score) if rec.critic_score is not None else 0.0,
                    "critic_summary": rec.critic_summary or "",
                    "created_at": rec.created_at,
                }
                for rec in records
            ]
        except Exception as e:
            if strict:
                raise
            logger.error(f"读取全部记录失败: {e}")
            return []
        finally:
            session.close()

    @staticmethod
    def _fetch_and_sample_recipes(
        mode: str,
        threshold: float,
        return_limit: int = 3,
        pool_size: int = 20
    ) -> str:
        """通用采样函数（支持 good/bad 模式）"""
        engine = ExperimentHistoryManager._get_engine()
        session = Session(engine)
        try:
            query = session.query(ExperimentRecord)
            if mode == 'good':
                candidates = (
                    query.filter(ExperimentRecord.critic_score >= threshold)
                    .order_by(desc(ExperimentRecord.critic_score))
                    .limit(pool_size)
                    .all()
                )
                title_emoji = "🏆"
            else:
                candidates = (
                    query.filter(ExperimentRecord.critic_score < threshold)
                    .order_by(asc(ExperimentRecord.critic_score))
                    .limit(pool_size)
                    .all()
                )
                title_emoji = "⚠️"

            if not candidates:
                condition = f"高于 {threshold}" if mode == 'good' else f"低于 {threshold}"
                return f"📭 档案柜为空，没有找到分数 {condition} 的记录。"

            selected = random.sample(candidates, min(return_limit, len(candidates)))

            result_lines = [f"{title_emoji} 从 Top {len(candidates)} 候选池中随机采样 {len(selected)} 个方案:\n"]
            for i, rec in enumerate(selected):
                recipe_str = ", ".join(f"{k}: {v}%" for k, v in rec.recipe_json.items())
                summary = (rec.critic_summary[:150].replace("\n", " ") + "...") if rec.critic_summary else "无评价"
                icon = "🧪" if mode == 'good' else "💀"
                result_lines.append(
                    f"--- 案例 #{i+1} (得分: {rec.critic_score}) ---\n"
                    f"{icon} 配方: {recipe_str}\n"
                    f"📊 指标: {rec.critic_verdict} | RED={rec.physics_metrics.get('RED', 'N/A')}\n"
                    f"📝 关键评价: {summary}\n"
                )
            return "\n".join(result_lines)
        except Exception as e:
            return f"查询出错: {str(e)}"
        finally:
            session.close()

    @staticmethod
    def check_recipe_history_impl(solvent_candidates: List[str]) -> str:
        """内部实现：检查配方是否重复"""
        fp = ExperimentHistoryManager.generate_fingerprint(solvent_candidates)
        if not fp:
            return "❌ 溶剂列表为空，无法检查。"
        engine = ExperimentHistoryManager._get_engine()
        session = Session(engine)
        try:
            record = session.query(ExperimentRecord).filter_by(fingerprint=fp).first()
            if record:
                icon = "✅" if record.critic_verdict == "PASS" else "❌"
                return (
                    f"🛑 【重复实验警告】该组合已于 {record.created_at.strftime('%Y-%m-%d')} 测试过。\n"
                    f"指纹: {fp}\n"
                    f"历史结论: {icon} {record.critic_verdict} (得分: {record.critic_score})\n"
                    f"Critic 评价: {record.critic_summary}\n\n"
                    f"👉 请不要重复测试此组合！请根据评价尝试新的方向。"
                )
            else:
                return f"✅ 【新组合】数据库中未找到指纹 '{fp}'，可以进行测试。"
        except Exception as e:
            return f"查重工具出错: {str(e)}"
        finally:
            session.close()

    @staticmethod
    def search_successful_recipes_impl(min_score: float = 7.0, limit: int = 3) -> str:
        return ExperimentHistoryManager._fetch_and_sample_recipes(
            mode='good', threshold=min_score, return_limit=limit, pool_size=20
        )

    @staticmethod
    def search_failed_recipes_impl(max_score: float = 4.0, limit: int = 3) -> str:
        return ExperimentHistoryManager._fetch_and_sample_recipes(
            mode='bad', threshold=max_score, return_limit=limit, pool_size=20
        )

    @staticmethod
    def delete_record(solvent_names: List[str]) -> str:
        """
        [新增] 根据溶剂列表删除特定的实验记录
        """
        fp = ExperimentHistoryManager.generate_fingerprint(solvent_names)
        if not fp:
            return "❌ 溶剂列表为空，无法生成指纹进行删除。"
            
        engine = ExperimentHistoryManager._get_engine()
        session = Session(engine)
        try:
            record = session.query(ExperimentRecord).filter_by(fingerprint=fp).first()
            if record:
                session.delete(record)
                session.commit()
                return f"✅ [删除成功] 指纹为 '{fp}' 的记录已移除。"
            else:
                return f"⚠️ [删除失败] 未找到指纹为 '{fp}' 的记录。"
        except Exception as e:
            session.rollback()
            return f"❌ 删除操作出错: {str(e)}"
        finally:
            session.close()

    @staticmethod
    def clear_all_records() -> str:
        """
        [新增] 清空所有实验历史记录（慎用！）
        """
        engine = ExperimentHistoryManager._get_engine()
        session = Session(engine)
        try:
            num_rows = session.query(ExperimentRecord).delete()
            session.commit()
            return f"🧹 [清空完成] 已删除 {num_rows} 条实验记录。"
        except Exception as e:
            session.rollback()
            return f"❌ 清空操作出错: {str(e)}"
        finally:
            session.close()
# =============================================================================
# 🛠️ 公开接口：兼容原有函数调用 + LangChain Tools
# =============================================================================

# LangChain Tools（必须是顶层函数，不能是类方法）
@tool
def search_successful_recipes(min_score: float = 7.0, limit: int = 3) -> str:
    """Search for high-scoring historical recipes to use as a baseline for optimization."""
    return ExperimentHistoryManager.search_successful_recipes_impl(min_score, limit)

@tool
def search_failed_recipes(max_score: float = 4.0, limit: int = 3) -> str:
    """Search for historical FAILURE cases to identify forbidden paths and 'dead ends'."""
    return ExperimentHistoryManager.search_failed_recipes_impl(max_score, limit)

def save_exact_record(solvents: List[str], metrics: dict, critic_result: dict, optimized_recipe: dict):
    ExperimentHistoryManager.save_record(solvents, metrics, critic_result, optimized_recipe)
