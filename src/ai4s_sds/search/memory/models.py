#memory/models.py

from sqlalchemy import Column, Integer, String, Float, Text, JSON, DateTime
from sqlalchemy.orm import declarative_base

from ...settings import get_settings
from datetime import datetime

Base = declarative_base()

class ExperimentRecord(Base):
    """
    实验历史记录表：用于精确去重 (Deduplication)
    """
    # 表名由 config.toml 的 memory.history_table 决定
    __tablename__ = get_settings().memory.history_table

    id = Column(Integer, primary_key=True, index=True)
    
    # --- 核心去重字段：配方指纹 ---
    # 逻辑：将溶剂名排序后拼接，如 "cyclohexanone|toluene"
    # 必须加唯一索引或普通索引，查询极快
    fingerprint = Column(String(512), nullable=False, index=True) 
    
    # 实验详情
    recipe_json = Column(JSON, nullable=False)     # 存具体的配比结果
    physics_metrics = Column(JSON, nullable=False) # 存 RED, Safety Margin 等
    
    # Critic 的评价
    critic_verdict = Column(String(50)) # PASS / FAIL / WARN
    critic_score = Column(Float)
    critic_summary = Column(Text)
    
    created_at = Column(DateTime, default=datetime.now)

    # 联合打印
    def __repr__(self):
        return f"<Record {self.fingerprint} | {self.critic_verdict}>"
