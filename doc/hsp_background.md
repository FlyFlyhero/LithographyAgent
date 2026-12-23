# 🧪🎯 Screening and Optimizing Photoresist Developers with Hansen Solubility Parameters (HSP)

English | [简体中文](hsp_background.zh-CN.md)

## 📘 1. Core concept: Hansen Solubility Parameters (HSP)

### ⚛️ 1.1 Definition
**Hansen Solubility Parameters (HSP)** are a theoretical tool for predicting interactions between a solute and a solvent, such as solubility and dispersibility. They split the solubility behavior of a substance into a three-dimensional vector $(\delta_d, \delta_p, \delta_h)$:

* 🧱 **$\delta_d$: dispersion force**, the van der Waals forces between non-polar molecules.
* 🧲 **$\delta_p$: polar force**, the interaction between permanent dipoles.
* 🔗 **$\delta_h$: hydrogen-bonding force**, specific intermolecular interactions such as hydrogen bonds.

![HSP 3D space](image.png)

### 🧮 1.2 Calculation and use
* **Group contribution**: the HSP of a single solvent or a mixture can be estimated from molecular structure (for example by group contribution methods), with an AI agent or computational chemistry tools.
* **Solubility criterion**: solubility is judged from the geometric distance $R_a$ between solvent and solute in HSP space:

$$R_a^2 = 4(\delta_{d1}-\delta_{d2})^2 + (\delta_{p1}-\delta_{p2})^2 + (\delta_{h1}-\delta_{h2})^2$$

> 👉 **Rule**: if $R_a < R_0$ (the interaction radius, or solubility-sphere radius, of the solute), the two are usually considered miscible; otherwise they are not.

![HSP distance formula](image-1.png)

---

## 🕵️‍♂️ 2. Screening workflow for photoresist developers

### 📝 2.1 Characterize the target materials
First compute the HSP of the photoresist before and after exposure (two points in HSP space):
* **Before exposure ($S_{pre}$)**: `50% MadMA : 30% NLM : 20% HAdMA`
* **After exposure ($S_{post}$)**: `50% MAA : 30% NLM : 20% HAdMA`

### 📊 2.2 Classify the solvents
From the HSP of each solvent, compute its distance to $S_{pre}$ and to $S_{post}$, and sort the solvents into four classes:

| Class | On $S_{pre}$ | On $S_{post}$ | Suitability | Conclusion |
| :---: | :---: | :---: | :--- | :--- |
| **A** 💥 | <font color="green">good solvent</font> | <font color="green">good solvent</font> | ❌ **Unusable** | Also dissolves the pattern; the pattern is lost. |
| **B** ⭐ | <font color="green">good solvent</font> | <font color="red">poor solvent</font> | ✅ **Ideal candidate** | **Target solvent**: removes what must be removed and keeps what must be kept. |
| **C** 🚫 | <font color="red">poor solvent</font> | <font color="green">good solvent</font> | ❌ **Unusable** | Development fails (reversed or no development). |
| **D** 🚫 | <font color="red">poor solvent</font> | <font color="red">poor solvent</font> | ❌ **Unusable** | No effect; development cannot proceed. |

---

## 🛠️ 3. Mixed-solvent optimization

**Core problem**: single class-B solvents may be few or perform poorly. How do we get a good developer?
**💡 Solution**: blend solvents.

### 🔄 3.1 Mixing rule
The HSP of a mixture follows a linear mixing rule, so adjusting the proportions produces new HSP values:
$$\delta_{mix} = \sum \phi_i \delta_i$$
*where $\phi_i$ is the volume fraction of component $i$.*

### 🧊 3.2 Geometric optimization
Treating HSP as points in 3D space, the goal is to find the best mixture point $P_{mix}$:
* 🟢👉 **Goal A (dissolve)**: $P_{mix}$ should be **as close as possible** to the pre-exposure point $P_{pre}$.
* 🔴👈 **Goal B (protect)**: $P_{mix}$ should be **as far as possible** from the post-exposure point $P_{post}$, to avoid swelling or attack.

🖼️ ![HSP distance diagram](image-2.png)
> **Legend**:
> * **Point a**: HSP of the pre-exposure material $S_{pre}$; the sphere around it has radius $R_0$ (solubility radius).
> * **Point b**: HSP of the post-exposure material $S_{post}$.
> * **Point c**: HSP of the blended developer $S_{mix}$.

---

## 🤖 4. Task definition for the AI agent

Given the above, the agent's job is a **multi-objective optimization problem**, not a simple lookup:

1.  **📍 Locate the target region**:
    The ideal developer should not merely lie inside the solubility sphere of $S_{pre}$. It should be close to the center of that sphere and far from $S_{post}$.
    * *Rule of thumb*: aim for roughly half the radius of the $S_{pre}$ sphere ($R_0/2$), on the side facing away from $S_{post}$.

2.  **🧠⚙️ Inverse design**:
    The core task is **combination and optimization**: find the solvent set and ratios in the solvent library whose mixed HSP falls in that region.

    > 👉 **In short**: the agent evaluates many combinations to hit a specific target region in 3D space, which gives highly selective development of the photoresist.
