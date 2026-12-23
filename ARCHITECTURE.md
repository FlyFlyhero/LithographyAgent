# Architecture

English | [简体中文](ARCHITECTURE.zh-CN.md)

## Layout

```
.
├── README.md / README.zh-CN.md
├── config.toml                 # all non-secret settings
├── .env.example                # template for secrets (copy to .env)
├── docker-compose.yml          # PostgreSQL + pgvector
├── tasks/default_task.md       # default task description
├── data/
│   ├── solvents/               # runtime solvent library (65 solvents)
│   └── raw/                    # curated intermediate spreadsheets
├── doc/
│   ├── LithographyAgent.pdf    # the paper
│   ├── hsp_background*.md      # HSP background and developer screening rationale
│   └── system_design*.md       # early system design notes
├── scripts/
│   ├── smoke_test_agents.py    # live LLM smoke test
│   └── data_prep/              # data preparation scripts
├── tests/                      # pytest; no LLM or database required
└── src/ai4s_sds/
    ├── cli.py                  # command line entry point `ai4s-sds`
    ├── settings.py             # loads config.toml + .env
    ├── llm.py                  # builds chat / embedding models per role
    ├── db.py                   # SQLAlchemy engine and pgvector stores
    ├── log.py                  # logging
    ├── runner.py               # Client: run a search and save results
    ├── strategy.py             # KnowledgeManager: global strategy plan from past records
    ├── viz.py                  # search tree -> PNG
    ├── physics/
    │   ├── engine.py           # physics engine service (FastAPI + PyTorch ratio optimization, projection, audit)
    │   ├── client.py           # HTTP client for the engine
    │   ├── solvent_db.py       # solvent table loading, name normalization, alias resolution
    │   └── tools.py            # LangChain tools exposed to the agents
    └── search/
        ├── base.py             # BaseMCTSSearch: graph and Select/Expand/Simulate/Backprop
        ├── uct.py              # UCTSearch: writes memory after every step
        ├── node.py             # Node / TreeState / UCB
        ├── generator.py        # SolventTeam: proposes solvent topologies and recipes
        ├── critic.py           # Critic agent: scores a recipe, returns a Reflection
        ├── recaller.py         # retrieves past experience from the vector store
        ├── prompts/            # system prompts of the agents
        ├── subagents/          # optional generator sub-agents (off by default; not used in the paper)
        └── memory/
            ├── models.py       # ORM: ExperimentRecord
            ├── history.py      # dedup storage of records; sampling of successful / failed cases
            ├── experience.py   # trajectory review; distilled experience -> vector store
            └── extractor.py    # extracts recipe and metrics from message trajectories
```

## Runtime components

```
ai4s-sds run ──► UCTSearch ──► SolventTeam (LLM) ──► physics/tools ──HTTP──► ai4s-sds engine
                    │               └─► recaller ──► pgvector
                    ├─► Critic (LLM) ──► physics/tools, recaller
                    └─► memory: history table + experience vector store (PostgreSQL)
```

## Main loop

```
Client.run()
  ├─► UCTSearch.run()
  │     ├─► generate_initial_response()        # root = user input or global strategy plan
  │     └─► repeat search.max_iterations times
  │           ├─► perform_mcts_step()
  │           │     ├─ Select   : descend by UCB to a node with fewer than max_children_per_node children
  │           │     ├─ Expand   : SolventTeam proposes a new recipe (with a summary of sibling proposals)
  │           │     ├─ Simulate : Critic scores it; falls back to plain-JSON scoring if tool calling fails
  │           │     └─ Backprop : score / 10 propagated up the path
  │           └─► UCTSearch._memory_node()     # review -> experience store; extract recipe -> history table
  └─► save task.md / trajectory.txt / formula.md / tree.json / tree_graph.png
```

With `search.stop_on_solution = true` the search ends as soon as the Critic sets `found_solution`. Set it to `false` to reproduce the fixed-budget protocol of the paper.

## Key classes

| Class / function | Role |
|---|---|
| `Client` | Runs the search and saves the results |
| `BaseMCTSSearch` | MCTS graph; generator / critic can be injected (used by the tests) |
| `UCTSearch` | Main search; writes memory after every step |
| `Node` | Tree node: UCB, backpropagation, trajectory, serialization |
| `SolventTeam` | Generator agent (deepagents) |
| `Critic_agent` | Scoring agent; returns `Reflection(score, found_solution, reflections)` |
| `KnowledgeManager` | Summarizes past records into a global strategy plan |
| `ExperimentHistoryManager` | Fingerprint-based dedup of records; sampling of successful / failed cases |
| `Database` (`db`) | Database access; creates the vector extension and history table on first use |
