"""
experience_recorder.py
经验胶囊提取 + RAG 向量存储。

每轮 MCTS 迭代结束后，Reviewer LLM 对对话轨迹进行复盘，
提取高价值的 AgentExperience 并存入 pgvector。
"""
import json
from typing import Literal, List
from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from ...db import Database
from ...llm import get_chat_model
from ...log import get_logger, log_execution
from ...settings import get_settings

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------

class AgentExperience(BaseModel):
    """
    可复用的经验胶囊。
    存储场景、行动、结果与洞察，供下次同类任务检索参考。
    """
    topic: str = Field(
        default="",
        description="经验主题，如'溶剂选择'、'合规性检查'",
    )
    type: Literal["SUCCESS_PATTERN", "FAILURE_CORRECTION", "KNOWLEDGE_DISCOVERY"] = Field(
        default="KNOWLEDGE_DISCOVERY",
        description="经验类型",
    )
    scenario: str = Field(default="", description="触发该经验的具体场景")
    action_taken: str = Field(default="", description="Agent 采取的关键行动")
    outcome: str = Field(default="", description="行动导致的结果")
    insight: str = Field(
        default="",
        description="核心洞察：下次遇到类似场景应如何处理",
    )
    score: int = Field(default=7, description="经验价值，1~10 分")


# ---------------------------------------------------------------------------
# Reviewer Prompt
# ---------------------------------------------------------------------------

_REVIEWER_SYSTEM_PROMPT = """
你是一个 AI Agent 行为分析专家。审查 Agent 执行轨迹，提取可复用的"经验胶囊"。

关注以下方面：
1. **失败分析**：工具参数错误、物理审计失败的根本原因。
2. **成功归因**：总结起效的关键策略。
3. **去重**：忽略琐碎对话，只提取有长期价值的逻辑。

你必须返回一个合法的 JSON 对象，包含以下字段：
- topic, type, scenario, action_taken, outcome, insight, score

type 必须是 "SUCCESS_PATTERN"、"FAILURE_CORRECTION" 或 "KNOWLEDGE_DISCOVERY" 之一。
score 是 1~10 的整数。
"""

_reviewer_chain = None


def _get_reviewer_chain():
    global _reviewer_chain
    if _reviewer_chain is None:
        llm = get_chat_model("reviewer")
        structured_llm = llm.with_structured_output(AgentExperience, method="json_mode")
        prompt = ChatPromptTemplate.from_messages([
            ("system", _REVIEWER_SYSTEM_PROMPT),
            ("user", "以下是任务轨迹:\n\n{trajectory}"),
        ])
        _reviewer_chain = prompt | structured_llm
    return _reviewer_chain


# ---------------------------------------------------------------------------
# 轨迹序列化
# ---------------------------------------------------------------------------

def generate_trajectory(
    messages: List[BaseMessage], max_tool_output_len: int = 500
) -> str:
    """
    将消息列表转为字符串，截断过长的 ToolMessage 以节省 Token。
    """
    parts = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            parts.append(f"👤 [User]: {msg.content}")

        elif isinstance(msg, AIMessage):
            if msg.tool_calls:
                calls = ", ".join(
                    f"{tc['name']}({json.dumps(tc['args'], ensure_ascii=False)})"
                    for tc in msg.tool_calls
                )
                parts.append(f"🤖 [Agent]: {msg.content}\n   -> 🛠️ {calls}")
            else:
                parts.append(f"🤖 [Agent]: {msg.content}")

        elif isinstance(msg, ToolMessage):
            content = str(msg.content)
            if len(content) > max_tool_output_len:
                half = max_tool_output_len // 2
                content = content[:half] + "\n...[省略]...\n" + content[-half:]
            parts.append(f"🔧 [Tool]: {content}")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# RAG 存储
# ---------------------------------------------------------------------------

def save_experience_to_rag(exp: AgentExperience, db_manager: Database) -> list:
    """将经验胶囊存入向量库"""
    page_content = (
        f"【{exp.topic}】\n"
        f"场景: {exp.scenario}\n"
        f"教训: {exp.insight}\n"
        f"操作建议: {exp.action_taken} -> {exp.outcome}"
    )
    doc = Document(
        page_content=page_content,
        metadata={
            "topic": exp.topic,
            "type": exp.type,
            "score": exp.score,
            "source": "trajectory_review",
            "raw_json": exp.model_dump_json(),
        },
    )
    vector_store = db_manager.vector_store()
    ids = vector_store.add_documents([doc])
    logger.info(f"经验已存入向量库 (score={exp.score}), id={ids}")
    return ids


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

@log_execution("interface_reviewer")
def interface_reviewer(
    conversation: List[BaseMessage], db_manager: Database
) -> AgentExperience:
    """
    对话轨迹复盘主入口。
    score >= memory.experience_min_score 时持久化到 RAG 向量库。

    Returns:
        AgentExperience（即使失败也返回默认空实例，不阻断主流程）
    """
    logger.info("开始复盘任务轨迹...")
    chain = _get_reviewer_chain()
    trajectory = generate_trajectory(conversation)

    try:
        experience: AgentExperience = chain.invoke({"trajectory": trajectory})

        if experience.score >= get_settings().memory.experience_min_score:
            save_experience_to_rag(experience, db_manager)
            logger.info(
                f"高价值经验已存储 | 主题: {experience.topic} | 洞察: {experience.insight}"
            )
        else:
            logger.info(f"经验评分偏低 ({experience.score})，不存储")

        return experience

    except Exception as e:
        logger.error(f"轨迹复盘失败: {e}")
        return AgentExperience()
