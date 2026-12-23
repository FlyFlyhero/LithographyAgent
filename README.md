# LithographyAgent

English | [简体中文](README.zh-CN.md)

Code for the KDD '27 paper **LithographyAgent: Diversity-Aware Neuro-Symbolic Search Agent for Lithography Discovery with Wet-lab Validation** ([PDF](doc/LithographyAgent.pdf), [DOI](https://doi.org/10.1145/3862868.3871693)).

> **Non-commercial use only. Patent pending.** See [License and patent](#license-and-patent).

LithographyAgent searches for lithography developer formulations: a set of 2–5 solvents and their volume fractions that dissolve the target resist layer (S_pre) while protecting the exposed layer (S_post), under process and EHS constraints. The search space mixes discrete choices (which solvents) and continuous ones (how much of each), so the system splits the work:

| Step | What happens | Code |
|---|---|---|
| Topology generation | An LLM Generator proposes a solvent set and functional roles (Anchor / Penetrator / Smoother) | `search/generator.py` |
| Volume-fraction optimization | A deterministic, differentiable physics engine optimizes the ratios in Hansen space | `physics/engine.py` |
| Engineering projection | Ratios are projected to a 5 vol% grid and all descriptors are recomputed | `physics/engine.py` |
| Post-projection audit | A stateless LLM Critic scores the fixed recipe using the tool-produced audit record | `search/critic.py` |
| Local diversification | MCTS expansion shows the Generator its sibling proposals as negative constraints | `search/base.py` |
| Global planning | Before each round, past records are consolidated into a strategy plan used as the new root | `strategy.py` |
| Memory | Recipes, metrics and Critic feedback go to PostgreSQL; distilled experience goes to pgvector | `search/memory/` |

More documentation:

- [ARCHITECTURE.md](ARCHITECTURE.md): code structure and main loop
- [doc/hsp_background.md](doc/hsp_background.md): HSP background and how developers are screened
- [doc/system_design.md](doc/system_design.md): early system design notes (the paper is authoritative where they differ)

## Requirements

- Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- Docker (for PostgreSQL + pgvector)
- An OpenAI-compatible LLM endpoint and an Alibaba Cloud DashScope key (for embeddings)
- Optional: [Graphviz](https://graphviz.org/download/), to render the search tree as PNG

## Quick start

```bash
# 1. Install dependencies
uv sync

# 2. Add API keys
cp .env.example .env        # then edit .env

# 3. Start the database
docker compose up -d

# 4. Start the physics engine (separate terminal; keep it running)
uv run ai4s-sds engine

# 5. Check configuration and services
uv run ai4s-sds check

# 6. Run one search
uv run ai4s-sds run
```

## Commands

| Command | Description |
|---|---|
| `ai4s-sds check` | Check the config file, solvent data, API keys, physics engine and database |
| `ai4s-sds engine [--host --port]` | Start the physics engine service (default `127.0.0.1:8000`) |
| `ai4s-sds run [--task FILE] [--iterations N]` | Run a search with a task file as input (default `tasks/default_task.md`) |
| `ai4s-sds run --strategy MODE` | Build a strategy plan from past records in the database, then search from it |
| `ai4s-sds strategy --mode MODE [--out FILE]` | Only build and print the strategy plan |

`MODE` is one of `balanced`, `innovation`, `green`, `engineering`. Every command accepts `--config PATH`; by default `config.toml` is read from the current directory (or from `$AI4S_SDS_CONFIG`).

## Configuration

Settings live in two places:

- **`.env`** holds secrets only: `LLM_API_KEY`, `LLM_BASE_URL`, `DASHSCOPE_API_KEY`, `DATABASE_URL`.
- **`config.toml`** holds everything else. Relative paths are resolved against the directory of this file.

| Section | Contents |
|---|---|
| `[paths]` | Solvent data, output and log directories |
| `[physics]` | Physics engine URL; Hansen parameters of the target and protected layers |
| `[search]` | MCTS iterations, max children per node, whether to stop once a solution is found |
| `[memory]` | History table, vector collection, namespace (to isolate experiments), experience threshold |
| `[providers.*]` | LLM providers: env var holding the key, endpoint URL |
| `[models.*]` | Provider, model and temperature for each role (generator, critic, recaller, reviewer, strategy, ...) |
| `[embedding]` | Embedding model and dimension (must match an existing pgvector index) |

To use different vendors for different roles, add a `[providers.xxx]` section and point the role's `provider` at it.

If you change `[physics.target]` or `[physics.protect]`, also update the description of the target system in `src/ai4s_sds/search/prompts/generator.py`.

## Reproducing the paper protocol

The paper (Section 3.5, Section 4.2) runs **ten fixed-budget rounds**. Each round refreshes a Balanced-mode global plan from the accumulated memory and evaluates **15 formulation nodes** (150 in total). In the main experiments both the Generator and the Critic are GPT-5.1, with the Critic at temperature 0. Sub-agents are disabled.

1. In `config.toml`, set `[models.generator]` and `[models.critic]` to the model you use, and set `stop_on_solution = false` under `[search]` so every round uses its full budget.
2. Start from an empty database, or set a fresh `[memory] namespace`.
3. Run:

```bash
for round in $(seq 1 10); do
  uv run ai4s-sds run --strategy balanced --iterations 15
done
```

LLM outputs are not deterministic, and the candidate-pool audit in the physics engine starts from an unseeded random initialization. Repeated runs therefore produce different candidates.

## Outputs

Each run writes `outputs/<YYYYMMDD_HHMMSS>/`:

| File | Contents |
|---|---|
| `task.md` | Input of this run |
| `formula.md` | Final recommended formulation |
| `trajectory.txt` | Full message trajectory of the best node |
| `tree.json` | MCTS search tree |
| `tree_graph.png` | Search tree rendering (needs Graphviz) |

Logs go to `logs/`, one file per run.

## Data

- `data/solvents/`: the 65-solvent library used at runtime (Hansen parameters, boiling point, molar volume, role flags, EHS assessment)
- `data/raw/`: our curated intermediate spreadsheets (solvent classification against S_pre / S_post, extra descriptors). Third-party reference databases used during curation are not redistributed.
- `scripts/data_prep/`: data preparation scripts; install with `uv sync --extra data-prep`

## Tests

```bash
uv sync --extra dev
uv run pytest
```

The tests call no LLM and need no database. The physics engine runs in-process and the search uses a fake Generator and Critic. `scripts/smoke_test_agents.py` makes real LLM calls and is useful for checking your `.env`.

## Safety

The EHS checks in this system are computational screens. They do not replace institutional safety procedures, safety data sheets or expert review. Have qualified chemists and process engineers review candidate formulations before any mixing or use.

## License and patent

The code and data in this repository are licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE).

- **Non-commercial use only.** Research, teaching, personal study, and use by educational institutions and public research organizations are permitted. Commercial use is not, including use in commercial products or services and production or R&D work inside companies.
- **Patent pending.** The methods implemented here are the subject of a pending patent application. The license includes a patent license for non-commercial purposes only. Commercial use requires a separate license from the authors that covers both copyright and patents.
- If you redistribute this code, keep the `LICENSE` file, including its `Required Notice:` lines.
- For commercial licensing, contact the corresponding authors listed in the paper.
- The paper (`doc/LithographyAgent.pdf`) is published under CC BY 4.0. That license covers the paper only.

## Citation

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
