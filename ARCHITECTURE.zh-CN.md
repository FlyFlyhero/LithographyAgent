# 项目架构

[English](ARCHITECTURE.md) | 简体中文

## 目录结构

```
.
├── README.md / README.zh-CN.md
├── config.toml                 # 全部非敏感配置
├── .env.example                # 敏感配置模板（复制为 .env）
├── docker-compose.yml          # PostgreSQL + pgvector
├── tasks/default_task.md       # 默认任务书
├── data/
│   ├── solvents/               # 运行时溶剂数据库（65 种溶剂）
│   └── raw/                    # 整理用的中间表格
├── doc/
│   ├── LithographyAgent.pdf    # 论文
│   ├── hsp_background*.md      # HSP 原理与显影液筛选思路
│   └── system_design*.md       # 早期系统设计说明
├── scripts/
│   ├── smoke_test_agents.py    # 真实调用 LLM 的冒烟测试
│   └── data_prep/              # 数据整理脚本
├── tests/                      # pytest，不依赖 LLM 和数据库
└── src/ai4s_sds/
    ├── cli.py                  # 命令行入口 ai4s-sds
    ├── settings.py             # 读取 config.toml + .env
    ├── llm.py                  # 按角色创建 Chat / Embedding 模型
    ├── db.py                   # SQLAlchemy engine、pgvector 向量库
    ├── log.py                  # 日志
    ├── runner.py               # Client：运行搜索并保存结果
    ├── strategy.py             # KnowledgeManager：由历史记录生成全局策略书
    ├── viz.py                  # 搜索树 → PNG
    ├── physics/
    │   ├── engine.py           # 物理引擎服务（FastAPI + PyTorch 配比优化、工程投影、审计）
    │   ├── client.py           # 调用物理引擎的 HTTP 客户端
    │   ├── solvent_db.py       # 溶剂表读取、名称标准化、别名解析
    │   └── tools.py            # 提供给 Agent 的 LangChain 工具
    └── search/
        ├── base.py             # BaseMCTSSearch：图结构与 Select/Expand/Simulate/Backprop
        ├── uct.py              # UCTSearch：每步迭代后写入记忆
        ├── node.py             # Node / TreeState / UCB
        ├── generator.py        # SolventTeam：生成溶剂拓扑与配方
        ├── critic.py           # Critic Agent：评分，返回 Reflection
        ├── recaller.py         # 从向量库检索历史经验
        ├── prompts/            # 各 Agent 的系统 Prompt
        ├── subagents/          # 生成器的可选子 Agent（默认关闭，论文实验未启用）
        └── memory/
            ├── models.py       # ORM：ExperimentRecord
            ├── history.py      # 实验记录去重存取、成功/失败案例采样
            ├── experience.py   # 轨迹复盘，提取经验存入向量库
            └── extractor.py    # 从消息轨迹提取配方与指标
```

## 运行时组件

```
ai4s-sds run ──► UCTSearch ──► SolventTeam (LLM) ──► physics/tools ──HTTP──► ai4s-sds engine
                    │               └─► recaller ──► pgvector
                    ├─► Critic (LLM) ──► physics/tools, recaller
                    └─► memory: 历史记录表 + 经验向量库 (PostgreSQL)
```

## 主流程

```
Client.run()
  ├─► UCTSearch.run()
  │     ├─► generate_initial_response()        # 根节点 = 用户输入或全局策略书
  │     └─► 循环 search.max_iterations 次
  │           ├─► perform_mcts_step()
  │           │     ├─ Select   ：按 UCB 下潜到子节点未满 max_children_per_node 的节点
  │           │     ├─ Expand   ：SolventTeam 生成新方案（附兄弟节点摘要，避免重复）
  │           │     ├─ Simulate ：Critic 评分；工具调用失败时退回纯 JSON 评分
  │           │     └─ Backprop ：分数 /10 沿路径回传
  │           └─► UCTSearch._memory_node()     # 复盘 → 写经验库；提取配方 → 写历史表
  └─► 保存 task.md / trajectory.txt / formula.md / tree.json / tree_graph.png
```

`search.stop_on_solution = true` 时，Critic 判定 `found_solution` 后提前结束；复现论文的固定预算实验时应设为 `false`。

## 关键类

| 类 / 函数 | 职责 |
|---|---|
| `Client` | 串联搜索与结果保存 |
| `BaseMCTSSearch` | MCTS 图结构；可注入 generator / critic，测试即用此方式 |
| `UCTSearch` | 主流程搜索，每步写记忆 |
| `Node` | 树节点：UCB、回传、轨迹、序列化 |
| `SolventTeam` | 生成器 Agent（deepagents） |
| `Critic_agent` | 评分 Agent，返回 `Reflection(score, found_solution, reflections)` |
| `KnowledgeManager` | 汇总历史记录，生成全局策略书 |
| `ExperimentHistoryManager` | 实验记录指纹去重、成功/失败案例采样 |
| `Database` (`db`) | 数据库连接；首次使用时创建 vector 扩展和历史表 |
