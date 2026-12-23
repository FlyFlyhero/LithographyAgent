# 🔬 System Design of the Intelligent Solvent Design System (AI4S-SDS)

English | [简体中文](system_design.zh-CN.md)

> **Note**: this is an early design document written before the paper. Some details differ from the final method; the [paper](LithographyAgent.pdf) is authoritative. For example, the sub-agents (expert agents) in Section 4.1 were not enabled in the paper's experiments; in the code this corresponds to `search.use_subagents = false` in `config.toml`.

The system combines **multi-agent collaboration** with **Monte Carlo Tree Search (MCTS)**. Its main idea is sparse state storage plus dynamic path reconstruction, which keeps long reasoning chains within the LLM context window and allows efficient closed-loop iteration in a high-dimensional chemical space.

---

## 1. Overview
The system has five core modules, chained by MCTS into a closed "plan – generate – evaluate – remember" loop.
* **Memory module**: accumulates experience and retrieves knowledge.
* **Planning module**: sets the overall strategy and aligns on risks.
* **Generator module**: property-aware generation based on a mixture-of-experts design.
* **Evaluator module**: objective scoring through stateless auditing.
* **Toolkit module**: physics engine and the underlying databases.

---

## 2. 🧠 Memory module
* **Knowledge extraction**: a chain of agents analyzes task trajectories and turns unstructured process logs into structured, storable **experience**.
* **Recipe fingerprints**: each recipe's physical properties and evaluation are stored as **key–value** records, keeping entries unique.
* **Semantic retrieval**: a dedicated RAG agent retrieves past experience for the other modules and **scores its relevance**.

---

## 3. 🗺️ Planning module
Before exploration, the system writes a **global plan** with these parts:

| Part | Content |
| :--- | :--- |
| **Exploration theme** | Direction of this round (e.g. `Balanced`, `Innovative`, `EHS First`, `Engineering Robustness`). |
| **Golden recipes** | Common features of past recipes scoring > 9.0. |
| **Kill list** | Failure cases scoring < 6.0, marking areas to avoid. |
| **Risk warnings** | Hints about borderline recipes scoring around 8.0 (emphasis depends on the theme). |
| **Innovation vectors** | Suggestions for differentiated exploration under the current theme. |
| **Lab data** | References to the underlying data: physical properties, IDs, scores. |

**Global plan**: the plan is the initial MCTS state (root node). It sets the tone of the exploration and, together with the evaluator, guides the search direction.

---

## 4. 🧪 Generator module

### 4.1 Mixture of experts
To keep a single model from losing focus under many physical constraints, the generator uses a **main agent + expert sub-agents** design:
* **Main agent**: orchestrates the process and makes the final decision.
* **Expert agents**: analyze specific dimensions (e.g. polarity, boiling point, toxicity).
* **Multi-agent setup**: led by the expert agents, with a retrieval agent and an information agent.

### 4.2 Generation logic
* **Context compression**: the long tool logs produced during generation are cleaned in real time; only the core decision logic is kept, so the context is not polluted.
* **Coupling with the physics engine**: once the LLM fixes a qualitative combination, it calls the physics engine, which uses gradient descent to determine the optimal ratios.
* **Verification**: although the generator uses the physics engine to optimize the ratios, the chief agent still adjusts the final ratios. The engine gives theoretical numbers; in practice a component below 5% may contribute little and may only be there for thermodynamic reasons. The chief agent's ratios account for practical engineering doses as well as the numbers, and any custom ratio is re-evaluated numerically, especially its RED value.
* **Sparse output**: generation involves long chains of thought and many turns, but only the "final recipe" is written to the node, which compresses the information as much as possible.

---

## 5. ⚖️ Evaluator module
### 5.1 Stateless critic
The evaluator is **stateless**, to keep scores objective and independent:
* **Independent view**: each evaluation sees only the current recipe, not the previous interaction history, which avoids carrying over earlier reasoning.
* **Tool-based audit**: the critic has its own tool access and can call the physics tools or the database to recheck a recipe.
### 5.2 Evaluation output
* **Only the final evaluation is kept**: as with the generator, tool calls and intermediate reasoning are discarded; only the final score and the critique / advice are written to the tree node.
* **Two-dimensional scoring**: a weighted score over numerical accuracy (physics engine feedback) and engineering compliance (agent audit).

---

## 6. 🛠️ Toolkit

### 6.1 Physics engine
The mixture ratios $\mathbf{w}$ form a continuous search space, solved by gradient descent in PyTorch. To avoid the "order-of-magnitude trap" of plain ratio objectives, the engine uses a **hybrid normalized loss**.

#### **Mode 1: standard optimization**
The objective minimizes both relative selectivity and absolute separation:

$$L = \omega_1 \cdot L_{\text{ratio}} + \omega_2 \cdot L_{\text{diff}} + \lambda \sum L_{\text{constraint}}$$

* **Relative selectivity ($L_{\text{ratio}}$)**:
    $$L_{\text{ratio}} = \frac{D(\text{mix}, \text{target})}{D(\text{mix}, \text{protect}) + \epsilon}$$
    *Purpose: the mixture's affinity to the target should be much larger than to the protected layer (a multiplicative relation).*

* **Normalized absolute difference ($L_{\text{diff}}$)**:
    $$L_{\text{diff}} = \frac{D(\text{mix}, \text{target}) - D(\text{mix}, \text{protect})}{R_{0}^{\text{target}}}$$
    *Purpose: using the target solubility radius $R_{0}^{\text{target}}$ as a physical scale forces the two distances apart, so the optimizer does not settle on mediocre solutions whose ratio looks fine while the absolute separation is small.*

* **Physical constraints ($L_{\text{constraint}}$)**:
    ReLU penalties force the solution into the feasible region:
    * **Dissolution**: $D(\text{mix}, \text{target}) < R_{0}^{\text{target}}$
    * **Safety**: $D(\text{mix}, \text{protect}) > R_{\text{safe}}^{\text{protect}}$

#### **Mode 2: audit mode**
Adds larger penalty weights (penalty weight $\uparrow$) to the standard loss, plus $L_1$ regularization following **Occam's razor**:

$$L_{\text{audit}} = L_{\text{standard}} + \alpha ||\mathbf{w}||_1$$

* **Purpose**: push the weights of unnecessary components to 0 and output the "simplest recipe", which is easier to deploy and cheaper.

#### **Safety levels**
Based on the HSP distance $D_p$ to the protected layer and the protection threshold $S_{\text{zone}}$:

| Level | Condition | Verdict | Meaning |
| :--- | :--- | :--- | :--- |
| **CRITICAL_DANGER** | $D(\text{mix}, \text{protect}) \leq S_{\text{zone}}$ | **FAIL** | **Physical intrusion**: the solvent is inside the solubility radius of the protected layer. |
| **BUFFER_ZONE** | $S_{\text{zone}} < D_p < (S_{\text{zone}} + \frac{R_0^t}{2})$ | **WARN** | **Buffer zone**: not dissolving, but close enough to risk swelling. |
| **ROBUST_SAFE** | $D(\text{mix}, \text{protect}) \geq \text{Threshold}$ | **PASS** | **Safe**: enough geometric safety margin. |

### 6.2 Data infrastructure
* **Vector database**: backs the memory module and stores structured experience.
* **Solvent database**: provides accurate data such as HSP and SMILES. The model only refers to solvents by name / ID, which prevents the LLM from hallucinating numbers.

---

## 7. 🎲 Improved Monte Carlo Tree Search (MCTS)
The system uses **state abstraction** and **path reconstruction** to work around the LLM context limit.

### 7.1 Selection
**UCB1** decides which recipe direction to expand next, balancing known high-scoring paths against unexplored ones:

$$UCT(s, a) = Q(s, a) + C \cdot \sqrt{\frac{\ln N(s)}{n(s, a)}}$$

* $Q(s, a)$: average score of node $(s, a)$ (from the evaluator).
* $N(s)$: total visits of the parent node.
* $n(s, a)$: visits of this child.
* $C$: exploration constant, tuning how strongly the system responds to the "Innovative" theme.

### 7.2 Node structure and sparse storage
To save memory and speed up the search, every node except the root stores only:

- **Action**: the recipe of this node (from the generator).
- **Value**: the final score and advice (from the evaluator).
- **Metadata**: statistics such as visit count $N$ and average score $Q$.

> Note: nodes store no intermediate dialogue, chain of thought or tool logs.

### 7.3 Dynamic path reconstruction
When a node is expanded, the prompt is assembled on the fly:

- **Backtracking**: walk from the node to be expanded back to the root.
- **Context assembly**: collect the [recipe + evaluation] pair of every node on the path.
- **Full prompt**: `[global plan (root)] + [node 1: recipe + evaluation] + ... + [node N: recipe + evaluation]`.

**Benefit**: the generator sees the whole trial-and-feedback history along the path and can use in-context learning to avoid repeating mistakes, while using far fewer tokens.

### 7.4 Search loop

- **Selection**: pick the most promising path with UCT.
- **Expansion**:
  - Build the prompt (path history plus a summary of sibling nodes).
  - The generator (main agent + physics sub-agents) produces a new recipe.
  - Context compression: clean up the generation process and extract the final recipe.
- **Simulation & evaluation**:
  - The physics engine optimizes the ratios.
  - The stateless critic audits independently and outputs the final score and advice.
- **Backpropagation**: update the $Q$ values of the nodes along the path with the score $V$.

---
