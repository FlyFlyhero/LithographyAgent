"""Optional sub-agents for the generator (``search.use_subagents = true``).

Disabled by default: the runs reported in the paper did not use them.
"""
from __future__ import annotations

from typing import List


def build_team_subagents() -> List:
    from deepagents import CompiledSubAgent
    from langchain.agents import create_agent

    from ...llm import get_chat_model
    from ...physics.tools import load_solvent_data
    from ..memory.history import search_failed_recipes, search_successful_recipes
    from .prompts import critic_assistant_prompt

    data_collector = CompiledSubAgent(
        name="data-collector",
        description="专门的化学领域的agent，能帮你获取你想要的溶剂的hsp已经回答一些化学有关的问题",
        runnable=create_agent(
            model=get_chat_model("subagent"),
            tools=[load_solvent_data],
            system_prompt=critic_assistant_prompt,
        ),
    )
    inspirer = CompiledSubAgent(
        name="inspirer",
        description="一个能给予参考的agent，它能够给你一些成功和失败的例子，你可以学习借鉴他们的思路，但是一定不能走捷径直接使用这些成功的案列。",
        runnable=create_agent(
            model=get_chat_model("subagent"),
            tools=[search_successful_recipes, search_failed_recipes],
            system_prompt=critic_assistant_prompt,
        ),
    )
    return [inspirer, data_collector]
