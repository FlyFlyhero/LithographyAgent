"""Run one formulation search and save its results.

Each run writes to ``<output_dir>/<YYYYMMDD_HHMMSS>/``:
    task.md          the input given to the search
    formula.md       final recommended formulation (last two messages)
    trajectory.txt   full message trajectory of the best node
    tree.json        the MCTS tree
    tree_graph.png   tree rendering (needs the Graphviz `dot` binary)
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .log import get_logger, log_execution
from .settings import get_settings

logger = get_logger("runner")


def save_trajectory(trajectory, output_dir: Path) -> None:
    path = output_dir / "trajectory.txt"
    with open(path, "w", encoding="utf-8") as f:
        for i, message in enumerate(trajectory):
            msg_type = type(message).__name__
            f.write(f"\n{'=' * 20} Message {i + 1} ({msg_type}) {'=' * 20}\n")
            if getattr(message, "content", None):
                f.write(f"Content:\n{message.content}\n")
            if getattr(message, "tool_calls", None):
                f.write("\n>>> Tool Calls (Model Request):\n")
                for tc in message.tool_calls:
                    args = tc.get("args")
                    args_str = json.dumps(args, ensure_ascii=False) if isinstance(args, dict) else str(args)
                    f.write(f"  - Tool Name: {tc.get('name')}\n")
                    f.write(f"  - Call ID:   {tc.get('id')}\n")
                    f.write(f"  - Arguments: {args_str}\n")
            if msg_type == "ToolMessage":
                if hasattr(message, "tool_call_id"):
                    f.write(f"\n[Meta] Responding to Call ID: {message.tool_call_id}\n")
                if not message.content and getattr(message, "artifact", None):
                    f.write(f"Artifact (Non-text result): {message.artifact}\n")
                if hasattr(message, "status"):
                    f.write(f"Status: {message.status}\n")


def save_formula(trajectory, output_dir: Path) -> None:
    """Write the last two messages (final answer) to formula.md."""
    if len(trajectory) < 2:
        logger.warning("轨迹消息不足 2 条，无法提取配方")
        return
    content = (trajectory[-2].content or "") + (trajectory[-1].content or "")
    if not content.strip():
        logger.warning("最后两条消息均无内容，跳过 formula.md")
        return
    (output_dir / "formula.md").write_text(content, encoding="utf-8")


def save_tree(root: Any, output_dir: Path) -> None:
    from .viz import visualize_tree_from_json

    json_path = output_dir / "tree.json"
    try:
        root.save_to_json(filename=str(json_path))
    except Exception as e:
        logger.error(f"MCTS 树保存失败: {e}")
        return
    try:
        visualize_tree_from_json(json_path=str(json_path), output_name=str(output_dir / "tree_graph"))
    except Exception as e:
        logger.warning(f"树图渲染失败（需要安装 Graphviz 的 dot 命令）: {e}")


class Client:
    """Run search -> save results -> print the best path."""

    def __init__(self, user_input: str, max_iterations: int | None = None, search_engine: Any = None):
        if search_engine is None:
            from .search import UCTSearch

            search_engine = UCTSearch(max_iterations=max_iterations)
        self.user_input = user_input
        self.search_engine = search_engine

    @log_execution("Client.run")
    def run(self, output_root: Path | None = None, print_messages: bool = True) -> Path | None:
        root = self.search_engine.run(user_input=self.user_input)
        best_node = root.get_best_solution()
        trajectory = best_node.get_trajectory()
        if not trajectory:
            logger.error("轨迹为空，无法保存结果")
            return None

        output_root = output_root or get_settings().paths.output_dir
        output_dir = output_root / datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "task.md").write_text(self.user_input, encoding="utf-8")
        save_trajectory(trajectory, output_dir)
        save_formula(trajectory, output_dir)
        save_tree(root, output_dir)
        logger.info(f"结果已保存到 {output_dir}")

        if print_messages:
            for msg in best_node.get_messages():
                msg.pretty_print()
        return output_dir
