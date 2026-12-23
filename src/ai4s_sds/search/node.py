import math
from collections import deque
from typing import Optional
from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict
from ..log import get_logger
from .critic import Reflection

logger = get_logger(__name__)


class Node:
    def __init__(
        self,
        messages: list[BaseMessage],
        parent: Optional["Node"] = None,
        index: int = 0,
        reflection: Optional[Reflection] = None
    ):
        self.messages = messages
        self.parent = parent
        self.index = index
        self.reflection = reflection # 可以在创建后稍后赋值，或者初始化时传入
        
        self.children: list["Node"] = []
        self.value = 0.0
        self.visits = 0
        self.depth = parent.depth + 1 if parent else 1
        
        # 标记是否已解决
        self._is_solved = reflection.found_solution if reflection else False

    def __repr__(self) -> str:
        return (
            f"<Node value={self.value}, visits={self.visits},"
            f" solution={self.messages} reflection={self.reflection}/>"
        )

    def is_fully_expanded(self, max_children: int = 3) -> bool:
        """
        关键逻辑：判断该节点是否还能生出新孩子。
        标准 MCTS 中，如果生成的孩子数量少于所有可能的动作数，就是 False。
        在 LLM 中，我们可以设置一个硬上限 (max_children)。
        """
        return len(self.children) >= max_children
    @property
    def is_solved(self):
        """If any solutions exist, we can end the search."""
        return self._is_solved

    @property
    def is_terminal(self):
        return not self.children

    @property
    def best_child_score(self):
        """Return the child with the highest value."""
        if not self.children:
            return None
        return max(self.children, key=lambda child: int(child.is_solved) * child.value)

    @property
    def height(self) -> int:
        """Check for how far we've rolled out the tree."""
        if self.children:
            return 1 + max([child.height for child in self.children])
        return 1

    def upper_confidence_bound(self, exploration_weight=1.414):
        """UCB 公式：平衡探索与利用"""
        if self.visits == 0:
            # 如果没被访问过，给予最大优先级，保证它被选到 (或者设为无穷大)
            return float('inf')
        
        if self.parent is None:
            return self.value
            
        # 标准 UCT 公式
        average_reward = self.value / self.visits
        exploration_term = math.sqrt(math.log(self.parent.visits) / self.visits)
        return average_reward + exploration_weight * exploration_term

    def backpropagate(self, reward: float):
        """显式调用的回溯函数"""
        node = self
        while node:
            node.visits += 1
            # 移动平均更新 Value
            node.value += (reward - node.value) / node.visits
            node = node.parent

    def get_messages(self, include_reflections: bool = True):
        if include_reflections and self.reflection:
            return self.messages + [self.reflection.as_message()]
        return self.messages

    def get_trajectory(self, include_reflections: bool = True) -> list[BaseMessage]:
        """
        优化后的轨迹获取方法，减少列表反转次数，更直观。
        """
        messages = []
        node = self
        # 从当前节点向上回溯到根节点
        path_to_root = []
        while node:
            path_to_root.append(node)
            node = node.parent
        
        # 倒序遍历（从根节点 -> 当前节点）
        for node in reversed(path_to_root):
            messages.extend(node.get_messages(include_reflections=include_reflections))
            
        return messages

    def _get_all_children(self):
        all_nodes = []
        nodes = deque()
        nodes.append(self)
        while nodes:
            node = nodes.popleft()
            all_nodes.extend(node.children)
            for n in node.children:
                nodes.append(n)
        return all_nodes

    def get_best_solution(self):
        """
        修复：如果找不到 is_solved=True 的节点，应该降级返回当前得分最高的节点，
        而不是报错或返回 None (这取决于 max 的行为)。
        """
        all_nodes = [self] + self._get_all_children()
        
        # 1. 优先找 is_solved=True 的节点中价值最高的
        solved_nodes = [n for n in all_nodes if n.is_solved]
        if solved_nodes:
            return max(solved_nodes, key=lambda node: node.value)
        
        # 2. 如果都没解决，返回 Value 最高的（即便没解决，也是当前最优解）
        return max(all_nodes, key=lambda node: node.value)

    def _mark_tree_as_solved(self):
        parent = self.parent
        while parent:
            parent._is_solved = True
            parent = parent.parent

    def to_dict(self):
        """将节点及其所有子节点转换为可序列化的字典结构"""
        return {
            "index": self.index,
            "depth": self.depth,
            "value": round(self.value, 4),
            "visits": self.visits,
            "is_solved": self.is_solved,
            "reflection": {
                "reflections": self.reflection.reflections,
                "score": self.reflection.score,
                "found_solution": self.reflection.found_solution
            },
            # 处理 LangChain 消息对象，转换为纯文本或字典
            "messages": [
                {"type": msg.type, "content": msg.content} for msg in self.messages
            ],
            "children": [child.to_dict() for child in self.children]
        }

    def save_to_json(self, filename: str):
        """保存整棵树到 JSON 文件"""
        import json
        tree_data = self.to_dict()
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(tree_data, f, ensure_ascii=False, indent=4)
        logger.info(f"树结构已保存至: {filename}")


class TreeState(TypedDict):
    # The full tree
    root: Node
    # The original input
    inputs: str
    index: int 
    latest_step_conversation: list[BaseMessage]
    last_step_error: str
    step_count: int 

__all__ = [
    "Node",
    "TreeState",
    "Reflection",
]
