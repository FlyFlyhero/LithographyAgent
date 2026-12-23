import json
from typing import List, Dict, Any
from langchain_core.messages import BaseMessage, ToolMessage, HumanMessage

from ...log import get_logger

logger = get_logger(__name__)

def filter_useless_messages(messages: List[BaseMessage]) -> List[BaseMessage]:
    """过滤掉无用的消息，例如反馈消息"""
    filtered_messages = []
    for msg in messages:
        if isinstance(msg, ToolMessage) and (msg.name == "Reflection" or msg.name == "verify_mixture_performance"):
            filtered_messages.append(msg)
            continue
        if isinstance(msg, HumanMessage):
            filtered_messages.append(msg)
    return filtered_messages

def extract_experiment_data(messages: List[BaseMessage]) -> Dict[str, Any]:
    """
    逻辑：倒序查找 verify_mixture_performance，直接 json.loads 解析提取
    """
   
    extracted = {
        "solvent_names": [],
        "recipe": {},
        "metrics": {},
        "verdict": "FAIL",  # 默认为 FAIL
        "raw_tool_output": {}
    }

    for msg in reversed(messages):
        if isinstance(msg, ToolMessage) and msg.name == "verify_mixture_performance":
            try:
                # 直接解析 JSON
                data = json.loads(msg.content)
                
                # 只有当非 ERROR 时才提取数据
                if data.get("verdict") != "ERROR":
                    extracted["raw_tool_output"] = data
                    extracted["verdict"] = data.get("verdict", "FAIL")
                    
                    if "optimized_recipe" in data:
                        extracted["recipe"] = data["optimized_recipe"]
                        extracted["solvent_names"] = list(data["optimized_recipe"].keys())
                    
                    if "metrics" in data:
                        extracted["metrics"] = data["metrics"]
                    
                    # 找到了有效数据，直接结束
                    break
            except Exception as e:
                logger.warning(f"提取数据解析失败: {e}")
                continue

    return extracted