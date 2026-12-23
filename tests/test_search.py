"""Run the real MCTS graph and result saving with fake generator/critic (no LLM, no DB)."""
import json

from langchain_core.messages import AIMessage

from ai4s_sds.runner import Client
from ai4s_sds.search import BaseMCTSSearch
from ai4s_sds.search.critic import Reflection


class FakeTeam:
    def __init__(self):
        self.calls = 0

    def invoke(self, content):
        self.calls += 1
        return [AIMessage(content=f"方案 {self.calls}: 苯甲醚 50%, 乙酸正丁酯 50%")]


class FakeCritic:
    def __init__(self, scores, solve_at=None):
        self.scores = scores
        self.solve_at = solve_at
        self.calls = 0

    def invoke(self, payload):
        self.calls += 1
        reflection = Reflection(
            reflections=f"第 {self.calls} 次评价",
            score=self.scores[(self.calls - 1) % len(self.scores)],
            found_solution=self.calls == self.solve_at,
        )
        return {"structured_response": reflection, "messages": []}


def count_nodes(node):
    return 1 + sum(count_nodes(c) for c in node.children)


def test_search_runs_all_iterations():
    team, critic = FakeTeam(), FakeCritic([6, 8, 4, 9])
    search = BaseMCTSSearch(max_iterations=6, stop_on_solution=True, generator_team=team, critic_agent=critic)
    root = search.run("任务")
    assert team.calls == critic.calls == 6
    assert count_nodes(root) == 7
    assert root.visits == 6
    assert all(len(n.children) <= 3 for n in [root, *root._get_all_children()])


def test_search_stops_on_solution():
    team, critic = FakeTeam(), FakeCritic([7], solve_at=2)
    root = BaseMCTSSearch(max_iterations=10, generator_team=team, critic_agent=critic).run("任务")
    assert team.calls == 2
    assert root.is_solved
    assert root.get_best_solution().is_solved


def test_client_saves_outputs(tmp_path):
    search = BaseMCTSSearch(max_iterations=3, generator_team=FakeTeam(), critic_agent=FakeCritic([5, 9, 7]))
    out = Client(user_input="任务书", search_engine=search).run(output_root=tmp_path, print_messages=False)
    assert out is not None and out.parent == tmp_path
    for name in ("task.md", "trajectory.txt", "formula.md", "tree.json"):
        assert (out / name).is_file(), name
    tree = json.loads((out / "tree.json").read_text(encoding="utf-8"))
    assert len(tree["children"]) == 3
    assert "方案 2" in (out / "formula.md").read_text(encoding="utf-8")
