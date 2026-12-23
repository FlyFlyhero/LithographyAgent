"""
critic.py
Critic Agent：对 SolventTeam 生成的配方进行评分，返回结构化 Reflection。

Reflection.found_solution = True 时 MCTS 搜索提前终止。
"""
from __future__ import annotations

import json
import re
from pydantic import BaseModel, Field

from ..log import get_logger
from .prompts import CRITIC_PROMPT

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# 结构化输出模型
# ---------------------------------------------------------------------------

class Reflection(BaseModel):
    reflections: str = Field(
        default="",
        description="审计结论，指导下一轮配方设计",
    )
    score: float = Field(
        default=0.1,
        description="综合评分，0~10 分",
    )
    found_solution: bool = Field(
        default=False,
        description="是否找到满意解。仍有优化空间时填 False",
    )

    def as_message(self) -> "HumanMessage":  # noqa: F821
        from langchain_core.messages import HumanMessage

        return HumanMessage(
            content=(
                f"Reasoning: {self.reflections}\n"
                f"Score: {self.score}，请基于以上评价，综合判断现有方案，然后给我新的方案"
            )
        )

    @property
    def normalized_score(self) -> float:
        return self.score / 10.0


# ---------------------------------------------------------------------------
# Critic Agent 单例（懒加载）
# ---------------------------------------------------------------------------

_critic_agent = None


def get_critic_agent():
    global _critic_agent
    if _critic_agent is None:
        from langchain.agents import create_agent
        from langchain.agents.middleware import AgentMiddleware
        from langchain.agents.structured_output import (
            StructuredOutputValidationError,
            ToolStrategy,
        )
        from langchain_core.messages import ToolMessage

        from .recaller import interface_recaller
        from ..llm import get_chat_model
        from ..physics.tools import audit_fixed_mixture, verify_mixture_performance

        class ReflectionParseMiddleware(AgentMiddleware):
            """捕获结构化输出解析失败，返回工具错误消息让模型自修复"""

            def wrap_model_call(self, request, handler):
                try:
                    return handler(request)
                except StructuredOutputValidationError as e:
                    logger.warning(f"Reflection 解析错误: {e}")
                    raise

            def wrap_tool_call(self, request, handler):
                try:
                    return handler(request)
                except Exception as e:
                    return ToolMessage(
                        content=f"解析失败，请确保 JSON 格式正确。错误: {str(e)}",
                        tool_call_id=request.tool_call.id,
                    )

        _critic_agent = create_agent(
            model=get_chat_model("critic"),
            system_prompt=CRITIC_PROMPT,
            tools=[audit_fixed_mixture, interface_recaller, verify_mixture_performance],
            response_format=ToolStrategy(Reflection, handle_errors=True),
            middleware=[ReflectionParseMiddleware()],
        )
    return _critic_agent


class _LazyCriticAgent:
    def invoke(self, *args, **kwargs):
        return get_critic_agent().invoke(*args, **kwargs)

    async def ainvoke(self, *args, **kwargs):
        return await get_critic_agent().ainvoke(*args, **kwargs)


Critic_agent = _LazyCriticAgent()


def _json_from_text(text: str) -> dict:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.S)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


def invoke_plain_critic(input_data: dict) -> dict:
    """Critic fallback without tool-calling structured output.

    Some OpenAI-compatible reasoning models reject LangChain ToolStrategy's
    forced tool_choice. This fallback asks for plain JSON and parses it locally.
    """
    from langchain_core.messages import SystemMessage, HumanMessage
    from ..llm import get_chat_model

    messages = input_data.get("messages") or []
    content = "\n".join(str(item.get("content", "")) for item in messages if isinstance(item, dict))
    llm = get_chat_model("critic_fallback")
    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    CRITIC_PROMPT
                    + "\n\nReturn only a JSON object with keys: "
                    "reflections, score, found_solution. "
                    "score must be a number from 0 to 10."
                )
            ),
            HumanMessage(content=content),
        ]
    )
    try:
        payload = _json_from_text(str(response.content))
        reflection = Reflection(
            reflections=str(payload.get("reflections", "")),
            score=float(payload.get("score", 0.1)),
            found_solution=bool(payload.get("found_solution", False)),
        )
    except Exception as exc:
        logger.warning(f"Plain critic parse failed: {exc}")
        reflection = Reflection(
            reflections=f"Plain critic parse failed: {exc}",
            score=5.0,
            found_solution=False,
        )
    return {"structured_response": reflection, "messages": []}


