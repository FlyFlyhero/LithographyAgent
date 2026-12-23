"""Render a saved MCTS tree (tree.json) to PNG with Graphviz."""
import json

from graphviz import Digraph

from .log import get_logger

logger = get_logger(__name__)

def visualize_tree_from_json(json_path: str, output_name: str = "mcts_tree"):
    """
    读取保存的 JSON 文件并生成树状可视化图表
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        tree_data = json.load(f)

    # 初始化 Digraph
    dot = Digraph(comment='MCTS Tree', format='png')
    dot.attr(rankdir='TB', size='10')
    
    # 递归添加节点和边
    def add_node_to_graph(node_data, parent_id=None):
        # 创建唯一的节点 ID
        # 使用索引和深度组合以防索引重复
        current_id = f"{node_data['depth']}_{node_data['index']}"
        
        # 获取评分并决定颜色
        score = node_data['value']  # 这里的 value 是 backpropagate 后的平均分
        raw_score = node_data['reflection']['score'] # 原始评分 (0-10)
        
        # 节点显示文本：展示索引、平均值和访问次数
        label = f"Idx: {node_data['index']}\nAvg Val: {score}\nVisits: {node_data['visits']}\nScore: {raw_score}"
        
        # 颜色映射逻辑：基于平均价值设定填充色 (简单线性映射)
        # 绿色 (高分) -> 红色 (低分)
        color_val = int(score * 255) if score <= 1 else 255
        fillcolor = f"#{255-color_val:02x}{color_val:02x}0055" # 带透明度的 hex
        
        # 如果是已解决节点，加粗边框
        penwidth = "3" if node_data['is_solved'] else "1"
        
        dot.node(current_id, label, 
                 style="filled", 
                 fillcolor=fillcolor, 
                 shape="box", 
                 penwidth=penwidth,
                 fontname="Arial")

        # 连接父节点
        if parent_id:
            dot.edge(parent_id, current_id)

        # 递归子节点
        for child in node_data.get('children', []):
            add_node_to_graph(child, current_id)

    # 从根节点开始
    add_node_to_graph(tree_data)
    
    # 保存并渲染
    output_path = dot.render(output_name, view=False, cleanup=True)
    logger.info(f"可视化图表已生成: {output_path}")
    return output_path

