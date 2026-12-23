"""SolventTeam: the generator agent that proposes candidate formulations."""
from __future__ import annotations

from typing import Any, List, Optional

from ..log import get_logger, log_execution
from ..settings import get_settings
from .prompts import GENERATOR_PROMPT

logger = get_logger(__name__)

_default_team: Optional["SolventTeam"] = None


class SolventTeam:
    """Deep agent with physics tools and the experience recaller."""

    DEFAULT_SYSTEM_PROMPT = (
        "你是一个有用的助手，每次在执行任务前都可以先利用工具回忆相关的经验，然后你需要决断返回的经验是否适用本次的任务。"
    )

    def __init__(
        self,
        model: Any = None,
        system_prompt: str | None = None,
        tools: Optional[List[Any]] = None,
    ):
        from ..db import db
        from ..llm import get_chat_model
        from ..physics.tools import audit_mixture_physics, verify_mixture_performance
        from .recaller import interface_recaller

        self.model = model or get_chat_model("generator")
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        provided_tools = tools or []
        if audit_mixture_physics not in provided_tools:
            self.tools = provided_tools + [
                audit_mixture_physics,
                verify_mixture_performance,
                interface_recaller,
            ]
        else:
            self.tools = provided_tools
        self.db = db
        self.chief_agent: Optional[Any] = None

    @log_execution("create_solvent_team")
    def build(self, subagents: Optional[List[Any]] = None) -> "SolventTeam":
        from deepagents import create_deep_agent

        try:
            self.db.ensure_ready()
            self.chief_agent = create_deep_agent(
                model=self.model,
                system_prompt=self.system_prompt,
                tools=self.tools,
                subagents=subagents,
            )
            logger.info("SolventTeam agent constructed successfully.")
        except Exception as e:
            logger.critical(f"Failed to construct SolventTeam: {e}", exc_info=True)
            raise RuntimeError("Agent construction failed") from e
        return self

    def invoke(self, content: Any, debug: bool = False) -> List[Any]:
        if not self.chief_agent:
            raise RuntimeError("Agent not built. Call .build() first.")
        logger.info(f"Invoking SolventTeam with content length: {len(content)}")
        if isinstance(content, str):
            from langchain_core.messages import HumanMessage

            payload = {"messages": [HumanMessage(content=content)]}
        else:
            payload = {"messages": content}
        try:
            response = self.chief_agent.invoke(
                payload,
                config={"recursion_limit": get_settings().search.agent_recursion_limit},
            )
        except Exception as e:
            logger.error(f"Error during agent invocation: {e}", exc_info=True)
            raise
        result_messages = response.get("messages", [])
        if debug:
            for msg in result_messages:
                msg.pretty_print()
        return result_messages


def get_default_team() -> SolventTeam:
    """Return the shared generator team, constructing it on first use."""
    global _default_team
    if _default_team is None:
        from ..physics.tools import get_dataset

        subagents = None
        if get_settings().search.use_subagents:
            from .subagents import build_team_subagents

            subagents = build_team_subagents()
        _default_team = SolventTeam(
            system_prompt=GENERATOR_PROMPT,
            tools=[get_dataset],
        ).build(subagents=subagents)
    return _default_team
