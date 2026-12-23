"""System prompts for the MCTS agents."""
from .critic import Judge_system_prompt_last as CRITIC_PROMPT
from .generator import system_prompt_last as GENERATOR_PROMPT
from .recaller import advisor_system_prompt as ADVISOR_PROMPT
from .recaller import reviewer_system_prompt as REVIEWER_PROMPT

__all__ = ["GENERATOR_PROMPT", "CRITIC_PROMPT", "ADVISOR_PROMPT", "REVIEWER_PROMPT"]
