"""
recaller.py
Recall Agent：从向量库检索历史经验，生成给主 Agent 的"锦囊"。

vector_store 采用懒加载，避免模块导入时触发 DB 连接。
"""
from pydantic import BaseModel, Field
from typing import List
from langchain.agents import create_agent
from langchain.tools import tool

from ..db import db
from ..llm import get_chat_model
from ..settings import get_settings
from .prompts import ADVISOR_PROMPT

_vector_store = None


def _get_vector_store():
    """懒加载：首次调用时才初始化 DB 连接"""
    global _vector_store
    if _vector_store is None:
        _vector_store = db.vector_store()
    return _vector_store


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------

class ExpertAdvice(BaseModel):
    """Recall Agent 返回给主 Agent 的锦囊"""
    relevant_context: str = Field(..., description="针对当前任务的背景知识补充")
    pitfalls: List[str] = Field(..., description="历史经验中需要避免的坑（Don'ts）")
    suggested_tricks: List[str] = Field(..., description="建议复用的技巧或最佳实践（Dos）")
    confidence_score: int = Field(..., description="检索经验与当前任务的相关度，1~10 分")


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

@tool
def retrieval_experience(query: str) -> str:
    """检索经验库，获取与当前任务相关的历史经验"""
    docs = _get_vector_store().similarity_search(query, k=get_settings().memory.recall_top_k)
    return "\n\n".join(doc.page_content for doc in docs)


_query_rewriter = None


def _get_query_rewriter():
    global _query_rewriter
    if _query_rewriter is None:
        _query_rewriter = create_agent(
            model=get_chat_model("recaller"),
            system_prompt=ADVISOR_PROMPT,
            response_format=ExpertAdvice,
            tools=[retrieval_experience],
        )
    return _query_rewriter


@tool
def interface_recaller(query: str) -> ExpertAdvice:
    """
    检索历史经验，生成当前任务的"经验锦囊"。

    Args:
        query: 当前任务描述
    Returns:
        ExpertAdvice: 包含背景知识、避坑列表和最佳实践
    """
    try:
        result = _get_query_rewriter().invoke(
            {"messages": [{"role": "user", "content": query}]}
        )
        return result["structured_response"]
    except Exception as exc:
        return ExpertAdvice(
            relevant_context=f"Recall unavailable for this run: {exc}",
            pitfalls=[],
            suggested_tricks=[],
            confidence_score=0,
        )
