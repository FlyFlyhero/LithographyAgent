"""
base.py
MCTS 搜索的共享基类。
"""
import copy
from typing import Dict, Optional, Type
from langgraph.graph import END, StateGraph, START
from langchain.messages import HumanMessage

from ..log import get_logger, get_tracker
from ..settings import get_settings
from .node import TreeState, Node
from .critic import Critic_agent, Reflection, invoke_plain_critic
from .generator import get_default_team

logger = get_logger(__name__)



# ---------------------------------------------------------------------------
# 共享的图节点函数
# ---------------------------------------------------------------------------

def generate_initial_response(state: TreeState) -> Dict:
    """初始化根节点（已存在则跳过）"""
    tracker = get_tracker("generate_initial_response")
    if state.get("root"):
        return state
    try:
        tracker.start("生成初始根节点")
        root = Node(
            messages=[HumanMessage(content=state["inputs"])],
            reflection=Reflection(score=6.5),
            parent=None,
            index=state.get("index", 1),
        )
        tracker.success("根节点初始化")
        return {"root": root, "index": state.get("index", 1) + 1}
    except Exception as e:
        tracker.error("根节点生成失败", error=e)
        raise


def _agent_critic_input(content: str) -> Dict:
    return {"messages": [{"role": "user", "content": "以下是我现有的方案，请给出你的评价: \n" + content}]}


class InjectedCriticError(RuntimeError):
    """A configured critic failed; do not silently switch experiment models."""


def _fatal_provider_error(error: Exception) -> bool:
    message = str(error).lower()
    return any(token in message for token in (
        "team_model_access_denied",
        "insufficient_user_quota",
        "error code: 401",
        "error code: 403",
    ))


def perform_mcts_step(
    state: TreeState,
    generator_team=None,
    critic_agent=None,
    max_children: int = 3,
) -> Dict:
    """
    执行单次 MCTS 迭代：Select → Expand → Simulate → Backpropagate
    """
    tracker = get_tracker("perform_mcts_step")
    root = state["root"]
    current_index = state.get("index", 1)

    try:
        # 1. Selection：UCB 下潜选择待扩展节点
        node_to_expand = root
        while node_to_expand.is_fully_expanded(max_children=max_children):
            if not node_to_expand.children:
                break
            node_to_expand = max(
                node_to_expand.children, key=lambda c: c.upper_confidence_bound()
            )
        tracker.update(
            f"Select 完成，节点 ID:{node_to_expand.index}，深度:{node_to_expand.depth}"
        )

        # 2. Expansion：构造输入（含兄弟节点提示，避免重复路径）
        input_for_model = copy.deepcopy(node_to_expand.get_trajectory())
        if node_to_expand.children:
            summaries = [c.messages[-1].content for c in node_to_expand.children]
            hint = (
                f"已知失败或已尝试的方案：{'; '.join(summaries)}，"
                "请尝试完全不同的路径。然后给出最终方案给我"
            )
            last_msg = input_for_model[-1]
            if hasattr(last_msg, "content"):
                last_msg.content += f"\n\n【系统提示】{hint}"

        # 3. Simulation：调用 LLM 生成方案
        try:
            team = generator_team or get_default_team()
            new_messages = team.invoke(content=input_for_model)
            new_message = new_messages[-1]
        except Exception as e:
            if generator_team is not None and _fatal_provider_error(e):
                raise
            logger.error(f"LLM 生成失败: {e}")
            return {
                "latest_step_conversation": [],
                "last_step_error": f"LLM_GENERATION_FAILED: {e}",
                "step_count": state.get("step_count", 0) + 1,
            }

        # Critic 评分
        try:
            active_critic = critic_agent or Critic_agent
            critic_response = active_critic.invoke(_agent_critic_input(new_message.content))
        except Exception as exc:
            if critic_agent is not None:
                raise InjectedCriticError(str(exc)) from exc
            logger.warning(f"Critic agent failed, using plain critic fallback: {exc}")
            critic_response = invoke_plain_critic(_agent_critic_input(new_message.content))
        reflection: Reflection = critic_response["structured_response"]
        score = reflection.normalized_score
        logger.info(f"Critic 评分: {score:.2f}，找到解: {reflection.found_solution}")

        # 4. Backpropagation
        new_child = Node(
            messages=[new_message],
            reflection=reflection,
            parent=node_to_expand,
            index=current_index,
        )
        node_to_expand.children.append(new_child)
        if reflection.found_solution:
            new_child._mark_tree_as_solved()
        new_child.backpropagate(score)
        current_index += 1
        tracker.success(f"Backprop 完成，root.visits={root.visits}")

        memory_context = new_messages + critic_response.get("messages", [])
        return {
            "root": root,
            "index": current_index,
            "latest_step_conversation": memory_context,
            "last_step_error": None,
            "step_count": state.get("step_count", 0) + 1,
        }

    except Exception as e:
        if (generator_team is not None or critic_agent is not None) and _fatal_provider_error(e):
            raise
        logger.error(f"MCTS Step 失败: {e}", exc_info=True)
        return {
            "latest_step_conversation": [],
            "last_step_error": f"MCTS_STEP_FAILED: {e}",
            "step_count": state.get("step_count", 0) + 1,
        }


# ---------------------------------------------------------------------------
# 基类
# ---------------------------------------------------------------------------

class BaseMCTSSearch:
    """
    MCTS 搜索基类。
    子类通过重写 _get_state_schema()、_memory_node() 和 _build_extra_nodes()
    来注入差异化逻辑，无需重复实现整个图结构。
    """

    def __init__(
        self,
        max_iterations: Optional[int] = None,
        stop_on_solution: Optional[bool] = None,
        generator_team=None,
        critic_agent=None,
    ):
        cfg = get_settings().search
        self.max_iterations = cfg.max_iterations if max_iterations is None else max_iterations
        self.stop_on_solution = cfg.stop_on_solution if stop_on_solution is None else stop_on_solution
        self.max_children = cfg.max_children_per_node
        self.recursion_limit = cfg.graph_recursion_limit
        self.generator_team = generator_team
        self.critic_agent = critic_agent
        self.graph = self._build_graph()

    # --- 子类可覆写的钩子 ---

    def _get_state_schema(self) -> Type:
        """返回该搜索使用的 State TypedDict 类"""
        return TreeState

    def _get_initial_extra_state(self) -> Dict:
        """返回初始状态中额外的字段（子类扩展）"""
        return {}

    def _memory_node(self, state) -> Dict:
        """
        每步迭代后的记忆/存储钩子。
        基类默认不做任何事，子类覆写以实现记忆存储。
        """
        return state

    # --- 图构建 ---

    def _build_graph(self):
        builder = StateGraph(self._get_state_schema())
        builder.add_node("init_root", generate_initial_response)
        builder.add_node("mcts_step", self._perform_mcts_step)
        builder.add_node("store_memory", self._memory_node)

        builder.add_edge(START, "init_root")
        builder.add_edge("init_root", "mcts_step")
        builder.add_edge("mcts_step", "store_memory")
        builder.add_conditional_edges(
            "store_memory", self._should_loop, ["mcts_step", END]
        )
        return builder.compile()

    def _perform_mcts_step(self, state: TreeState) -> Dict:
        return perform_mcts_step(
            state,
            generator_team=self.generator_team,
            critic_agent=self.critic_agent,
            max_children=self.max_children,
        )

    def _should_loop(self, state) -> str:
        root = state["root"]
        step = state.get("step_count", 0)
        logger.info(f"迭代次数: {step}/{self.max_iterations}")
        if (self.stop_on_solution and root.is_solved) or step >= self.max_iterations:
            return END
        return "mcts_step"

    # --- 公共接口 ---

    def run(self, user_input: str) -> Node:
        """执行搜索，返回根节点"""
        tracker = get_tracker("BaseMCTSSearch.run")
        tracker.start(f"UCT 搜索，最大迭代: {self.max_iterations}")
        initial_state = {
            "inputs": user_input,
            "root": None,
            "index": 1,
            "step_count": 0,
            **self._get_initial_extra_state(),
        }
        try:
            final_state = self.graph.invoke(
                initial_state, config={"recursion_limit": self.recursion_limit}
            )
            tracker.success("搜索完成")
            return final_state["root"]
        except Exception as e:
            tracker.error("搜索失败", error=e)
            raise
