"""
strategy.py
动态生成 MCTS 搜索的初始策略提示词。

KnowledgeManager 从数据库拉取历史实验记录，
通过 LLM 分析并生成结构化的《配方设计策略书》，
作为下一轮搜索的 user_input 前缀。
"""
import json
from enum import Enum
from typing import List, Dict, Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from .llm import get_chat_model
from .log import get_logger, log_execution
from .search.memory.history import ExperimentHistoryManager

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Prompt 定义
# ---------------------------------------------------------------------------

BASE_SYSTEM_PROMPT = """
你是一名资深的电子化学品配方研发主管 (Director of Formulation R&D)。
你并不直接参与具体的配方计算，你的职责是**复盘历史实验数据**，
为下属工程师 (Generator Agent) 提供**战略性的设计指导**。

### 你的输入数据
你将获得一组历史实验记录，包含：
1. **配方指纹**: 溶剂组合
2. **实验结果**: 评分 (Score)、判定 (PASS/FAIL)
3. **物理指标**: RED 值等
4. **专家评价**: 包含 EHS 风险、物理缺陷、工艺建议等关键信息。

### 你的核心任务
请分析这些数据，输出一份结构清晰的**《下一步配方设计策略书》**。
策略书必须包含以下四个模块：

#### 1. 🏆 黄金配方 (Proven Champions)
找出 Score ≥ 9.0 且判定 PASS 的配方，提取核心骨架，总结成功共性，给出微调建议。

#### 2. ☠️ 死亡清单 (The Kill List)
找出判定 FAIL 或 Score < 6.0 的配方，列出绝对禁止使用的溶剂，建立"负面清单"。

#### 3. ⚠️ 风险预警 (Yellow Flags)
找出 Score ≈ 8.0 但评价中提到隐患的配方，识别潜在风险，提出补偿措施。

#### 4. 🔭 创新探索向量 (Exploration Vectors)
基于现有数据的空白点，提出新的尝试方向。
"""

STRATEGY_SUFFIX = """
---
**输出风格要求**:
- 严谨、简练、指令性强。
- 多用数据说话（引用具体的记录编号）。
"""


# ---------------------------------------------------------------------------
# 策略模式
# ---------------------------------------------------------------------------

class StrategyMode(Enum):
    BALANCED = "balanced"
    INNOVATION = "innovation"
    GREEN = "green"
    ENGINEERING = "engineering"


STRATEGY_INSTRUCTIONS: Dict[StrategyMode, str] = {
    StrategyMode.BALANCED: """
### 🎯 当前战略重点：【综合平衡 (Balanced)】
- 复用高分（Score > 9.0）配方的骨架，修正已知缺陷，稳步微调。
""",
    StrategyMode.INNOVATION: """
### 🎯 当前战略重点：【激进创新 (Innovation)】
- **强制禁赛**：识别历史最常用主溶剂，本轮禁止作为主溶剂。
- **挖掘冷门**：重点关注醇醚类、内酯类等冷门溶剂。
- **拒绝微调**：禁止仅修改 5% 比例的微调方案。
""",
    StrategyMode.GREEN: """
### 🎯 当前战略重点：【绿色环保 (EHS First)】
- EHS 一票否决：有瑕疵溶剂直接列入死亡清单。
- 优先推荐乳酸酯、丙二醇醚类、二元酸酯（DBE）。
""",
    StrategyMode.ENGINEERING: """
### 🎯 当前战略重点：【工程落地 (Engineering Robustness)】
- 严控沸点梯度，必须构建完整的"低-中-高"阶梯。
- 安全裕度：S_post 的 RED > 1.1，牺牲溶解力也要保良率。
- 简化体系：能用二元解决的，不用四元。
""",
}


# ---------------------------------------------------------------------------
# KnowledgeManager
# ---------------------------------------------------------------------------

class KnowledgeManager:
    """从历史数据生成配方设计策略书。"""

    def __init__(self, llm=None):
        self.llm = llm or get_chat_model("strategy")

    # --- 格式化辅助 ---

    def _parse_recipe(self, recipe_data: Any) -> str:
        if isinstance(recipe_data, dict):
            return "; ".join(f"{k}: {v}%" for k, v in recipe_data.items())
        if isinstance(recipe_data, str):
            try:
                data = json.loads(recipe_data)
                if isinstance(data, dict):
                    return "; ".join(f"{k}: {v}%" for k, v in data.items())
            except Exception:
                pass
        return str(recipe_data)

    def _parse_physics(self, physics_data: Any) -> str:
        if not isinstance(physics_data, dict):
            return "N/A"
        parts = []
        if "RED" in physics_data:
            parts.append(f"RED: {physics_data['RED']}")
        if not parts:
            for k, v in list(physics_data.items())[:3]:
                if isinstance(v, (int, float)):
                    parts.append(f"{k}: {v}")
        return " | ".join(parts) or str(physics_data)

    def _format_record(self, idx: int, rec: Dict[str, Any]) -> str:
        recipe_str = self._parse_recipe(rec.get("recipe_json"))
        physics_str = self._parse_physics(rec.get("physics_metrics"))
        score = rec.get("critic_score", 0.0)
        verdict = rec.get("critic_verdict", "N/A")
        return (
            f"[{idx}] 🧪配方: {recipe_str}\n"
            f"    📊物理: {physics_str}\n"
            f"    ⭐评分: {score} ({verdict})\n"
        )

    def _format_history(self, records: List[Dict[str, Any]]) -> str:
        if not records:
            return "暂无历史数据。"
        header = f"📦 共 {len(records)} 条实验记录：\n\n"
        body = "\n".join(
            self._format_record(i, rec) for i, rec in enumerate(records, 1)
        )
        return header + body

    # --- 核心逻辑 ---

    def _build_chain(self, mode: StrategyMode):
        instruction = STRATEGY_INSTRUCTIONS[mode]
        system = f"{BASE_SYSTEM_PROMPT}\n{instruction}\n{STRATEGY_SUFFIX}"
        prompt = ChatPromptTemplate.from_messages([
            ("system", system),
            ("user", "以下是截至目前的实验记录数据库：\n\n{history_data}"),
        ])
        return prompt | self.llm | StrOutputParser()

    @log_execution("generate_strategy_guide")
    def generate_strategy_guide(self, mode: str = "balanced") -> str:
        """
        拉取历史数据 → 分析 → 生成策略书。

        Args:
            mode: balanced / innovation / green / engineering
        Returns:
            策略书字符串，直接作为下一轮搜索的 user_input 前缀
        """
        try:
            strategy_mode = StrategyMode(mode.lower())
        except ValueError:
            logger.warning(f"未知模式 '{mode}'，回退到 balanced")
            strategy_mode = StrategyMode.BALANCED

        try:
            records = ExperimentHistoryManager.fetch_all_records()
        except Exception as e:
            logger.error(f"拉取实验记录失败: {e}")
            records = []

        history_str = self._format_history(records)
        chain = self._build_chain(strategy_mode)
        content = chain.invoke({"history_data": history_str})

        return f"{content}\n\n---\n以上为历史数据分析，仅供参考。\n"


