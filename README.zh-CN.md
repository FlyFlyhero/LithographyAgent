# LithographyAgent

[English](README.md) | 简体中文

KDD '27 论文 **LithographyAgent: Diversity-Aware Neuro-Symbolic Search Agent for Lithography Discovery with Wet-lab Validation** 的代码（[论文 PDF](doc/LithographyAgent.pdf)，[DOI](https://doi.org/10.1145/3862868.3871693)）。

> **仅限非商业用途，相关技术已申请专利。** 详见[许可与专利](#许可与专利)。

LithographyAgent 用于搜索光刻显影液配方：选出 2–5 种溶剂及其体积分数，使显影液能溶解目标层（S_pre），同时保护曝光后的保护层（S_post），并满足工艺和 EHS 约束。这是一个离散（选哪些溶剂）和连续（各占多少）混合的搜索问题，系统按下表分工：

| 步骤 | 内容 | 代码 |
|---|---|---|
| 拓扑生成 | LLM 生成器提出溶剂组合及功能角色（Anchor / Penetrator / Smoother） | `search/generator.py` |
| 体积分数优化 | 确定性的可微物理引擎在 Hansen 空间中优化配比 | `physics/engine.py` |
| 工程投影 | 将配比投影到 5 vol% 网格，并重新计算全部指标 | `physics/engine.py` |
| 投影后审计 | 无状态的 LLM Critic 依据工具给出的审计记录，对固定配方打分 | `search/critic.py` |
| 局部多样化 | MCTS 扩展时把兄弟节点的方案作为负约束提供给生成器 | `search/base.py` |
| 全局规划 | 每轮开始前，把历史记录整合成策略书，作为新一轮的根节点 | `strategy.py` |
| 记忆 | 配方、指标和 Critic 评价写入 PostgreSQL；提炼出的经验写入 pgvector | `search/memory/` |

更多文档：

- [ARCHITECTURE.zh-CN.md](ARCHITECTURE.zh-CN.md)：代码结构与主流程
- [doc/hsp_background.zh-CN.md](doc/hsp_background.zh-CN.md)：HSP 原理与显影液筛选思路
- [doc/system_design.zh-CN.md](doc/system_design.zh-CN.md)：早期系统设计说明（与论文不一致处以论文为准）

## 环境要求

- Python 3.12+ 与 [uv](https://docs.astral.sh/uv/)
- Docker（运行 PostgreSQL + pgvector）
- 一个 OpenAI 兼容的 LLM 接口，以及阿里云 DashScope Key（用于 Embedding）
- 可选：[Graphviz](https://graphviz.org/download/)，用于把搜索树渲染成 PNG

## 快速开始

```bash
# 1. 安装依赖
uv sync

# 2. 填写 API Key
cp .env.example .env        # 编辑 .env

# 3. 启动数据库
docker compose up -d

# 4. 启动物理引擎（单独一个终端，保持运行）
uv run ai4s-sds engine

# 5. 检查配置和服务是否就绪
uv run ai4s-sds check

# 6. 运行一次搜索
uv run ai4s-sds run
```

## 命令

| 命令 | 说明 |
|---|---|
| `ai4s-sds check` | 检查配置文件、溶剂数据、API Key、物理引擎、数据库 |
| `ai4s-sds engine [--host --port]` | 启动物理引擎服务，默认 `127.0.0.1:8000` |
| `ai4s-sds run [--task FILE] [--iterations N]` | 以任务书为输入运行搜索，默认 `tasks/default_task.md` |
| `ai4s-sds run --strategy MODE` | 先根据数据库中的历史记录生成策略书，再以策略书为输入运行 |
| `ai4s-sds strategy --mode MODE [--out FILE]` | 只生成并打印策略书 |

`MODE` 可选 `balanced`、`innovation`、`green`、`engineering`。所有命令都支持 `--config PATH`，默认读取当前目录的 `config.toml`（也可用环境变量 `AI4S_SDS_CONFIG` 指定）。

## 配置

配置分两处：

- **`.env`**：只放敏感信息，包括 `LLM_API_KEY`、`LLM_BASE_URL`、`DASHSCOPE_API_KEY`、`DATABASE_URL`。
- **`config.toml`**：其余所有设置，相对路径按该文件所在目录解析。

| 配置段 | 内容 |
|---|---|
| `[paths]` | 溶剂数据目录、输出目录、日志目录 |
| `[physics]` | 物理引擎地址；目标层与保护层的 Hansen 参数 |
| `[search]` | MCTS 迭代次数、每个节点的子节点上限、找到解后是否停止 |
| `[memory]` | 历史记录表名、向量库集合名、命名空间（用于隔离不同实验）、经验入库阈值 |
| `[providers.*]` | LLM 提供商：存放 Key 的环境变量、接口地址 |
| `[models.*]` | 各角色（generator、critic、recaller、reviewer、strategy 等）使用的提供商、模型和温度 |
| `[embedding]` | Embedding 模型与维度（须与已有 pgvector 索引一致） |

不同角色要用不同的服务商时，新增一个 `[providers.xxx]`，再把对应角色的 `provider` 改成它即可。

修改 `[physics.target]` / `[physics.protect]` 时，需要同步修改 `src/ai4s_sds/search/prompts/generator.py` 中对目标体系的描述。

## 复现论文的实验流程

论文第 3.5 节和第 4.2 节采用 **10 轮固定预算**的搜索。每轮先根据累积的记忆刷新一份 Balanced 模式的全局策略，再评估 **15 个配方节点**，共 150 个。主实验中生成器和 Critic 均为 GPT-5.1，Critic 温度为 0，子 Agent 关闭。

1. 在 `config.toml` 中把 `[models.generator]`、`[models.critic]` 设为所用模型，并在 `[search]` 中设 `stop_on_solution = false`，保证每轮用满预算。
2. 从空数据库开始，或者设一个新的 `[memory] namespace`。
3. 运行：

```bash
for round in $(seq 1 10); do
  uv run ai4s-sds run --strategy balanced --iterations 15
done
```

LLM 输出本身不确定，物理引擎的候选库审计也是从未设种子的随机初始化开始的，因此每次运行得到的候选配方会不同。

## 输出

每次运行生成 `outputs/<YYYYMMDD_HHMMSS>/`：

| 文件 | 内容 |
|---|---|
| `task.md` | 本次输入 |
| `formula.md` | 最终推荐配方 |
| `trajectory.txt` | 最优节点的完整消息轨迹 |
| `tree.json` | MCTS 搜索树 |
| `tree_graph.png` | 搜索树图（需要 Graphviz） |

日志写在 `logs/` 下，每次运行一个文件。

## 数据

- `data/solvents/`：运行时使用的 65 种溶剂数据库（Hansen 参数、沸点、摩尔体积、角色标记、EHS 评价）
- `data/raw/`：我们整理数据库时的中间表格（溶剂对 S_pre / S_post 的分类、补充描述符）。整理过程中参考的第三方数据库不随本仓库分发。
- `scripts/data_prep/`：数据整理脚本，需要先 `uv sync --extra data-prep`

## 测试

```bash
uv sync --extra dev
uv run pytest
```

测试不调用 LLM，也不需要数据库：物理引擎在进程内启动，搜索流程使用假的生成器和 Critic。`scripts/smoke_test_agents.py` 会真实调用 LLM 接口，可用来检查 `.env` 是否配置正确。

## 安全提示

系统中的 EHS 检查只是计算层面的筛选，不能替代所在机构的安全规程、化学品安全技术说明书（SDS）或专家审核。任何配方在配制或使用前，都应由合格的化学和工艺工程人员审核。

## 许可与专利

本仓库的代码和数据采用 [PolyForm Noncommercial License 1.0.0](LICENSE) 许可（以英文原文为准）。

- **仅限非商业用途。** 允许用于科研、教学、个人学习，以及教育机构和公共科研机构的使用。不允许商业用途，包括用于商业产品或服务、在企业内部用于生产或研发。
- **专利申请中。** 本仓库实现的方法已申请专利。许可中包含的专利许可仅限非商业用途；商业使用须另行取得作者授权，授权需同时涵盖著作权和专利。
- 再分发本代码时，须保留 `LICENSE` 文件及其中以 `Required Notice:` 开头的声明。
- 商业授权请联系论文中列出的通讯作者。
- 论文本身（`doc/LithographyAgent.pdf`）以 CC BY 4.0 发表，该许可只适用于论文。

## 引用

```bibtex
@inproceedings{chen2027lithographyagent,
  title     = {LithographyAgent: Diversity-Aware Neuro-Symbolic Search Agent for Lithography Discovery with Wet-lab Validation},
  author    = {Chen, Jiangyu and Zhou, Huawei and Zhang, Zhou and Wang, Haoyang and Li, Yuqiang and Zhang, Ruzhi and Fu, Tianfan},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27)},
  year      = {2027},
  address   = {San Jose, CA, USA},
  publisher = {ACM},
  doi       = {10.1145/3862868.3871693}
}
```
