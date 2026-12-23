"""Physics engine service (FastAPI): HSP ratio optimization and mixture audit.

Start with `ai4s-sds engine`; the agent tools call it over HTTP.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

app = FastAPI(title="Solvent HSP Optimizer & Auditor", version="3.1")


# ==========================================
# 1. 数据模型
# ==========================================

class SolventItem(BaseModel):
    name: str
    dD: float
    dP: float
    dH: float

    # 动力学 / 工程代理特征（可选）
    vm: Optional[float] = Field(default=None, description="Molar volume")
    bp: Optional[float] = Field(default=None, description="Boiling point")
    family: Optional[str] = None

    # 建议由上游整理后直接提供，便于规则代理项生效
    aromatic: int = 0
    fast_penetrant: int = 0
    heavy_slow: int = 0
    anchor_for_adamantane: int = 0


class TargetProperties(BaseModel):
    dD: float
    dP: float
    dH: float
    r0: float


class ProtectProperties(BaseModel):
    dD: float
    dP: float
    dH: float
    safe_zone: float


class OptimizationRequest(BaseModel):
    candidate_solvents: List[SolventItem]
    target_substance: TargetProperties
    protect_substance: ProtectProperties
    epochs: int = 2500


class MixtureComponent(BaseModel):
    name: str
    ratio: float


class VerifyMixtureRequest(BaseModel):
    solvent_db: List[SolventItem]
    mixture: List[MixtureComponent]
    target_substance: TargetProperties
    protect_substance: ProtectProperties


# ==========================================
# 2. 核心计算类
# ==========================================

class SolventOptimizer(nn.Module):
    def __init__(self, solvent_db_tensor: torch.Tensor):
        super().__init__()
        self.solvents = solvent_db_tensor
        self.weights_logits = nn.Parameter(torch.randn(len(solvent_db_tensor)) * 0.02)

    def get_ratios(self) -> torch.Tensor:
        return torch.softmax(self.weights_logits, dim=0)

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        ratios = self.get_ratios()
        mix_hsp = torch.matmul(ratios, self.solvents)
        return mix_hsp, ratios


# ==========================================
# 3. 通用工具函数
# ==========================================

def calculate_hsp_distance(hsp1: torch.Tensor, hsp2: torch.Tensor) -> torch.Tensor:
    diff = hsp1 - hsp2
    dist_sq = 4.0 * (diff[0] ** 2) + (diff[1] ** 2) + (diff[2] ** 2)
    return torch.sqrt(dist_sq + 1e-12)


def entropy_penalty(ratios: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return -(ratios * torch.log(ratios + eps)).sum()


def get_property_tensor(solvents: List[SolventItem], attr: str, default: float = 0.0) -> torch.Tensor:
    vals: List[float] = []
    for s in solvents:
        v = getattr(s, attr, None)
        vals.append(default if v is None else float(v))
    return torch.tensor(vals, dtype=torch.float32)


def round_recipe_percent(ratios: Dict[str, float], step: int = 5, min_keep_pct: float = 5.0) -> Dict[str, float]:
    """
    将 softmax 数学解规整到工程比例。
    - 先过滤 < min_keep_pct 的组分
    - 再按 step(默认 5%) 四舍五入
    - 最后把误差修正到总和 100%
    """
    if step <= 0:
        raise ValueError("step must be > 0")

    items = [(k, v * 100.0) for k, v in ratios.items() if (v * 100.0) >= min_keep_pct]
    if not items:
        top_name = max(ratios.items(), key=lambda x: x[1])[0]
        return {top_name: 100.0}

    rounded: Dict[str, int] = {}
    for name, pct in items:
        rounded[name] = int(step * round(pct / step))

    total = sum(rounded.values())
    if total == 0:
        top_name = max(ratios.items(), key=lambda x: x[1])[0]
        return {top_name: 100.0}

    diff = 100 - total
    if diff != 0:
        sorted_names = [k for k, _ in sorted(items, key=lambda x: x[1], reverse=True)]
        idx = 0
        while diff != 0 and sorted_names:
            name = sorted_names[idx % len(sorted_names)]
            if diff > 0:
                rounded[name] += step
                diff -= step
            else:
                if rounded[name] - step >= step:
                    rounded[name] -= step
                    diff += step
            idx += 1
            if idx > 1000:
                break

    rounded = {k: v for k, v in rounded.items() if v > 0}

    total2 = sum(rounded.values())
    if total2 != 100 and rounded:
        main = max(rounded.items(), key=lambda x: x[1])[0]
        rounded[main] += 100 - total2

    return {k: float(v) for k, v in rounded.items()}


def analyze_engineering_constraints(ratios: Dict[str, float]) -> List[str]:
    warnings: List[str] = []
    sorted_items = sorted(ratios.items(), key=lambda x: x[1], reverse=True)

    for name, val in sorted_items:
        pct = val * 100.0
        if 0.1 < pct < 5.0:
            warnings.append(
                f"⚠️ [伪混合警示] {name} 占比仅为 {pct:.2f}%。工程上通常不稳健，建议剔除或提升至最小功能添加量。"
            )

    if sorted_items and sorted_items[0][1] > 0.98:
        warnings.append(
            f"ℹ️ [单组分提示] {sorted_items[0][0]} 占比超过 98%。若非刻意微调，建议直接简化为单溶剂方案。"
        )

    return warnings


def build_fixed_mixture_result(
    mixture: List[MixtureComponent],
    solvent_db: List[SolventItem],
    target: TargetProperties,
    protect: ProtectProperties,
) -> Dict:
    db = {s.name: s for s in solvent_db}

    total = sum(comp.ratio for comp in mixture)
    if total <= 0:
        raise ValueError("Mixture ratio sum must be > 0")

    names: List[str] = []
    ratios: List[float] = []
    vectors: List[List[float]] = []
    vm_vals: List[float] = []
    bp_vals: List[float] = []
    fast_vals: List[float] = []
    heavy_vals: List[float] = []
    anchor_vals: List[float] = []
    aromatic_vals: List[float] = []

    for comp in mixture:
        if comp.name not in db:
            raise ValueError(f"Unknown solvent: {comp.name}")
        s = db[comp.name]
        r = comp.ratio / total
        names.append(comp.name)
        ratios.append(r)
        vectors.append([s.dD, s.dP, s.dH])

        _vm = 120.0 if s.vm is None else float(s.vm)
        _bp = 130.0 if s.bp is None else float(s.bp)
        vm_vals.append(_vm)
        bp_vals.append(_bp)

        # 动态智能判定补丁
        _fast = float(s.fast_penetrant) if s.fast_penetrant else (1.0 if _vm < 125.0 and _bp < 135.0 else 0.0)
        fast_vals.append(_fast)

        _heavy = float(s.heavy_slow) if s.heavy_slow else (1.0 if _vm > 140.0 or _bp > 165.0 else 0.0)
        heavy_vals.append(_heavy)

        # anchor 智能兜底
        _anchor = float(s.anchor_for_adamantane)
        if _anchor <= 0.0:
            if s.aromatic == 1:
                _anchor = 1.0
            elif _bp >= 150.0 and _vm >= 120.0:
                _anchor = 0.5
        anchor_vals.append(_anchor)

        aromatic_vals.append(float(s.aromatic))

    ratios_t = torch.tensor(ratios, dtype=torch.float32)
    vectors_t = torch.tensor(vectors, dtype=torch.float32)
    mix_hsp = torch.matmul(ratios_t, vectors_t)

    target_hsp = torch.tensor([target.dD, target.dP, target.dH], dtype=torch.float32)
    protect_hsp = torch.tensor([protect.dD, protect.dP, protect.dH], dtype=torch.float32)

    dist_t = float(calculate_hsp_distance(mix_hsp, target_hsp).item())
    dist_p = float(calculate_hsp_distance(mix_hsp, protect_hsp).item())

    red_pre = dist_t / target.r0
    red_post_norm = dist_p / protect.safe_zone
    selectivity_ratio = dist_t / (dist_p + 1e-6)

    avg_vm = float((ratios_t * torch.tensor(vm_vals, dtype=torch.float32)).sum().item())
    avg_bp = float((ratios_t * torch.tensor(bp_vals, dtype=torch.float32)).sum().item())
    fast_fraction = float((ratios_t * torch.tensor(fast_vals, dtype=torch.float32)).sum().item())
    heavy_fraction = float((ratios_t * torch.tensor(heavy_vals, dtype=torch.float32)).sum().item())
    anchor_fraction = float((ratios_t * torch.tensor(anchor_vals, dtype=torch.float32)).sum().item())
    aromatic_fraction = float((ratios_t * torch.tensor(aromatic_vals, dtype=torch.float32)).sum().item())

    is_safe = dist_p > protect.safe_zone
    is_dissolvable = red_pre < 1.0
    is_swelling_risk = red_pre < 0.55

    # 收紧动力学风险
    slow_diffusion_risk = (
        (avg_vm > 145.0)
        or (avg_bp > 175.0)
        or (heavy_fraction > 0.75)
        or (fast_fraction < 0.12)
    )
    weak_anchor_risk = anchor_fraction < 0.35
    low_fast_risk = fast_fraction < 0.15

    tags: List[str] = []
    if not is_dissolvable:
        tags.append("THERMO_FAIL")
    elif red_pre > 0.95 or red_post_norm < 1.05:
        tags.append("NARROW_WINDOW")
    if is_swelling_risk:
        tags.append("SWELLING_RISK")
    if slow_diffusion_risk:
        tags.append("SLOW_DIFFUSION")
    if weak_anchor_risk:
        tags.append("WEAK_ADAMANTANE_AFFINITY")
    if low_fast_risk:
        tags.append("LOW_FAST_PENETRANT")
    if not is_safe:
        tags.append("OVER_AGGRESSIVE_TO_POST")

    return {
        "mix_hsp": [float(x) for x in mix_hsp.tolist()],
        "dist_t": dist_t,
        "dist_p": dist_p,
        "red_pre": red_pre,
        "red_post_norm": red_post_norm,
        "selectivity_ratio": selectivity_ratio,
        "ratios": dict(zip(names, ratios)),
        "is_safe": is_safe,
        "is_dissolvable": is_dissolvable,
        "is_swelling_risk": is_swelling_risk,
        "avg_vm": avg_vm,
        "avg_bp": avg_bp,
        "fast_fraction": fast_fraction,
        "heavy_fraction": heavy_fraction,
        "anchor_fraction": anchor_fraction,
        "aromatic_fraction": aromatic_fraction,
        "slow_diffusion_risk": slow_diffusion_risk,
        "weak_anchor_risk": weak_anchor_risk,
        "low_fast_risk": low_fast_risk,
        "risk_tags": tags,
    }


def evaluate_mixture_verdict(res: Dict) -> Dict:
    """
    统一的严格判级逻辑：
    - 先看硬失败
    - 再做热力学 / 动力学 / 工程评分
    - 输出 PASS / WARN / FAIL
    """
    score = 0.0
    hard_fail_tags: List[str] = []

    red_pre = float(res["red_pre"])
    red_post_norm = float(res["red_post_norm"])

    avg_vm = float(res["avg_vm"])
    avg_bp = float(res["avg_bp"])
    fast_fraction = float(res["fast_fraction"])
    heavy_fraction = float(res["heavy_fraction"])
    anchor_fraction = float(res["anchor_fraction"])
    selectivity_ratio = float(res["selectivity_ratio"])

    # ----------------------------
    # 1. 硬失败条件
    # ----------------------------
    if not res["is_dissolvable"]:
        hard_fail_tags.append("THERMO_FAIL")

    if not res["is_safe"]:
        hard_fail_tags.append("OVER_AGGRESSIVE_TO_POST")

    severe_swelling = red_pre < 0.50
    severe_kinetics_fail = (
        (avg_bp > 205.0)
        or (avg_vm > 170.0)
        or (fast_fraction <= 0.02 and heavy_fraction >= 0.85)
    )

    if severe_kinetics_fail:
        hard_fail_tags.append("SEVERE_SLOW_KINETICS")

    if hard_fail_tags:
        return {
            "verdict": "FAIL",
            "score": 0,
            "hard_fail_tags": hard_fail_tags,
        }

    # ----------------------------
    # 2. 热力学评分（4分）
    # ----------------------------
    thermo_score = 0
    if 0.55 <= red_pre <= 0.80 and red_post_norm >= 1.20:
        thermo_score = 4
    elif 0.55 <= red_pre <= 0.90 and red_post_norm >= 1.10:
        thermo_score = 3
    elif red_pre <= 0.95 and red_post_norm >= 1.05:
        thermo_score = 2
    elif red_pre < 1.0:
        thermo_score = 1

    if severe_swelling:
        thermo_score = max(0, thermo_score - 2)

    score += thermo_score

    # ----------------------------
    # 3. 动力学评分（4分）
    # ----------------------------
    kinetics_score = 4

    if avg_vm > 145.0:
        kinetics_score -= 1
    if avg_vm > 160.0:
        kinetics_score -= 1

    if avg_bp > 175.0:
        kinetics_score -= 1
    if avg_bp > 195.0:
        kinetics_score -= 1

    if fast_fraction < 0.15:
        kinetics_score -= 1
    if fast_fraction < 0.08:
        kinetics_score -= 1

    if heavy_fraction > 0.75:
        kinetics_score -= 1
    if heavy_fraction > 0.88:
        kinetics_score -= 1

    if anchor_fraction < 0.35:
        kinetics_score -= 1

    kinetics_score = max(0, kinetics_score)
    score += kinetics_score

    # ----------------------------
    # 4. 选择性 / 工程评分（2分）
    # ----------------------------
    engineering_score = 0.0

    if selectivity_ratio <= 0.36:
        engineering_score += 1
    elif selectivity_ratio <= 0.40:
        engineering_score += 0.5

    if fast_fraction >= 0.18 and heavy_fraction <= 0.75 and avg_bp <= 175.0:
        engineering_score += 1

    score += engineering_score

    # ----------------------------
    # 5. 最终 verdict
    # ----------------------------
    if kinetics_score <= 1:
        verdict = "FAIL"
    elif score >= 7.5:
        verdict = "PASS"
    elif score >= 5.0:
        verdict = "WARN"
    else:
        verdict = "FAIL"

    return {
        "verdict": verdict,
        "score": round(float(score), 2),
        "hard_fail_tags": [],
    }


# ==========================================
# 4. 核心优化引擎
# ==========================================

def run_physics_engine(request: OptimizationRequest, is_audit: bool = False) -> Dict:
    if not request.candidate_solvents:
        raise ValueError("candidate_solvents cannot be empty")

    t_props = request.target_substance
    p_props = request.protect_substance

    target_hsp = torch.tensor([t_props.dD, t_props.dP, t_props.dH], dtype=torch.float32)
    protect_hsp = torch.tensor([p_props.dD, p_props.dP, p_props.dH], dtype=torch.float32)

    target_r0 = t_props.r0
    protect_r0 = p_props.safe_zone

    names = [s.name for s in request.candidate_solvents]
    solvents_data = [[s.dD, s.dP, s.dH] for s in request.candidate_solvents]
    candidate_tensor = torch.tensor(solvents_data, dtype=torch.float32)

    vm_tensor = get_property_tensor(request.candidate_solvents, "vm", default=120.0)
    bp_tensor = get_property_tensor(request.candidate_solvents, "bp", default=130.0)
    fast_tensor = get_property_tensor(request.candidate_solvents, "fast_penetrant", default=0.0)
    heavy_tensor = get_property_tensor(request.candidate_solvents, "heavy_slow", default=0.0)
    anchor_tensor = get_property_tensor(request.candidate_solvents, "anchor_for_adamantane", default=0.0)
    aromatic_tensor = get_property_tensor(request.candidate_solvents, "aromatic", default=0.0)

    model = SolventOptimizer(candidate_tensor)
    optimizer = optim.Adam(model.parameters(), lr=0.02)

    penalty_weight = 120.0 if is_audit else 60.0

    best_state = None
    best_loss = float("inf")
    patience = 250
    wait = 0

    for _ in range(request.epochs):
        optimizer.zero_grad()
        mix_hsp, ratios = model()

        dist_target = calculate_hsp_distance(mix_hsp, target_hsp)
        dist_protect = calculate_hsp_distance(mix_hsp, protect_hsp)
        red_target = dist_target / (target_r0 + 1e-6)

        loss_ratio = dist_target / (dist_protect + 1e-6)
        loss_diff = (dist_target - dist_protect) / (target_r0 + 1e-6)

        loss_dissolve_penalty = torch.relu(red_target - 1.0) * penalty_weight
        loss_protect_penalty = torch.relu(protect_r0 - dist_protect) * penalty_weight

        loss_red_low = 1.2 * torch.relu(0.55 - red_target)
        loss_red_high_soft = 0.4 * torch.relu(red_target - 0.80)

        avg_vm = torch.sum(ratios * vm_tensor)
        avg_bp = torch.sum(ratios * bp_tensor)
        fast_fraction = torch.sum(ratios * fast_tensor)
        heavy_fraction = torch.sum(ratios * heavy_tensor)
        anchor_fraction = torch.sum(ratios * anchor_tensor)
        aromatic_fraction = torch.sum(ratios * aromatic_tensor)

        loss_vm = 0.02 * torch.relu(avg_vm - 135.0)
        loss_bp = 0.01 * torch.relu(avg_bp - 150.0)
        loss_fast = 0.8 * torch.relu(0.20 - fast_fraction)
        loss_heavy = 0.8 * torch.relu(heavy_fraction - 0.50)
        loss_anchor = 0.8 * torch.relu(0.35 - anchor_fraction)
        loss_aromatic = 0.3 * torch.relu(0.20 - aromatic_fraction)

        loss_entropy = (0.08 if is_audit else 0.05) * entropy_penalty(ratios)

        loss = (
            1.0 * loss_ratio
            + 0.3 * loss_diff
            + loss_dissolve_penalty
            + loss_protect_penalty
            + loss_red_low
            + loss_red_high_soft
            + loss_vm
            + loss_bp
            + loss_fast
            + loss_heavy
            + loss_anchor
            + loss_aromatic
            + loss_entropy
        )

        loss.backward()
        optimizer.step()

        current_loss = float(loss.item())
        if current_loss < best_loss - 1e-6:
            best_loss = current_loss
            best_state = {"weights_logits": model.weights_logits.detach().clone()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        with torch.no_grad():
            model.weights_logits.copy_(best_state["weights_logits"])

    final_hsp, final_ratios = model()
    mix_vec = final_hsp.detach().numpy()
    final_dist_t = float(calculate_hsp_distance(final_hsp, target_hsp).item())
    final_dist_p = float(calculate_hsp_distance(final_hsp, protect_hsp).item())
    ratios_list = final_ratios.detach().tolist()
    ratio_dict = dict(zip(names, ratios_list))

    rounded_pct = round_recipe_percent(ratio_dict, step=5, min_keep_pct=5.0)
    rounded_mixture = [MixtureComponent(name=k, ratio=v) for k, v in rounded_pct.items()]
    rounded_eval = build_fixed_mixture_result(
        mixture=rounded_mixture,
        solvent_db=request.candidate_solvents,
        target=t_props,
        protect=p_props,
    )

    avg_vm = float(torch.sum(final_ratios * vm_tensor).item())
    avg_bp = float(torch.sum(final_ratios * bp_tensor).item())
    fast_fraction = float(torch.sum(final_ratios * fast_tensor).item())
    heavy_fraction = float(torch.sum(final_ratios * heavy_tensor).item())
    anchor_fraction = float(torch.sum(final_ratios * anchor_tensor).item())
    aromatic_fraction = float(torch.sum(final_ratios * aromatic_tensor).item())

    red_pre = final_dist_t / target_r0
    selectivity_ratio = final_dist_t / (final_dist_p + 1e-6)

    return {
        "mix_hsp": mix_vec.tolist(),
        "red": red_pre,
        "dist_t": final_dist_t,
        "dist_p": final_dist_p,
        "selectivity_ratio": selectivity_ratio,
        "ratios": ratio_dict,
        "is_safe": final_dist_p > protect_r0,
        "is_dissolvable": red_pre < 1.0,
        "is_swelling_risk": red_pre < 0.55,
        "avg_vm": avg_vm,
        "avg_bp": avg_bp,
        "fast_fraction": fast_fraction,
        "heavy_fraction": heavy_fraction,
        "anchor_fraction": anchor_fraction,
        "aromatic_fraction": aromatic_fraction,
        "slow_diffusion_risk": (avg_vm > 135.0) or (avg_bp > 150.0) or (heavy_fraction > 0.50),
        "weak_anchor_risk": anchor_fraction < 0.35,
        "rounded_recipe_pct": rounded_pct,
        "rounded_recipe_eval": rounded_eval,
    }


# ==========================================
# 5. API 路由
# ==========================================

@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok", "version": "3.1"}


@app.post("/optimize_solvent", response_class=PlainTextResponse)
async def optimize_solvent(request: OptimizationRequest):
    try:
        res = run_physics_engine(request, is_audit=False)
        red = res["red"]
        safe_zone = request.protect_substance.safe_zone
        selectivity = res.get("selectivity_ratio", 0.0)

        lines: List[str] = ["=== 溶剂优化分析报告 (V3.1 发现型引擎) ==="]
        lines.append(
            f"混合HSP(数学解): [{res['mix_hsp'][0]:.2f}, {res['mix_hsp'][1]:.2f}, {res['mix_hsp'][2]:.2f}]"
        )
        lines.append("")
        lines.append("[性能指标 - 数学解]")
        if res["is_swelling_risk"]:
            lines.append(f"1. 溶解能力 (RED_Pre): {red:.3f} (⚠️ 过深进入溶解球，存在过度溶胀风险)")
        elif res["is_dissolvable"]:
            lines.append(f"1. 溶解能力 (RED_Pre): {red:.3f} (✅ 满足目标层溶解)")
        else:
            lines.append(f"1. 溶解能力 (RED_Pre): {red:.3f} (❌ 溶解力不足)")

        lines.append(
            f"2. 保护安全度: Dist_post={res['dist_p']:.2f} (阈值>{safe_zone}) -> {'安全' if res['is_safe'] else '危险'}"
        )
        lines.append(f"3. 选择性比率: {selectivity:.3f} (越小越好)")
        lines.append(f"4. 动力学代理: avg_vm={res['avg_vm']:.1f}, avg_bp={res['avg_bp']:.1f}")
        lines.append(
            f"5. 角色覆盖: fast={res['fast_fraction']:.2f}, anchor={res['anchor_fraction']:.2f}, heavy={res['heavy_fraction']:.2f}"
        )

        lines.append("")
        lines.append("[建议配方比例 - 数学解]")
        for name, pct in sorted(res["ratios"].items(), key=lambda x: x[1], reverse=True):
            if pct > 0.001:
                lines.append(f"- {name}: {pct * 100:.2f}%")

        lines.append("")
        lines.append("[工程规整配方 - 推荐测试版]")
        for name, pct in sorted(res["rounded_recipe_pct"].items(), key=lambda x: x[1], reverse=True):
            lines.append(f"- {name}: {pct:.0f}%")

        rounded_eval = res["rounded_recipe_eval"]
        lines.append(
            f"规整后复验: RED_Pre={rounded_eval['red_pre']:.3f}, Dist_post={rounded_eval['dist_p']:.2f}, "
            f"Post归一化={rounded_eval['red_post_norm']:.3f}"
        )

        verdict_info = evaluate_mixture_verdict(rounded_eval)
        lines.append(f"规整后严格评级: {verdict_info['verdict']} (score={verdict_info['score']})")

        lines.append("")
        lines.append("[🛠️ 工程落地修正建议]")
        eng_warnings = analyze_engineering_constraints(res["ratios"])
        if eng_warnings:
            for w in eng_warnings:
                lines.append(w)
        else:
            lines.append("✅ 数学解未出现明显伪混合。")

        lines.append("")
        lines.append("[Agent 决策建议]")
        if verdict_info["verdict"] == "FAIL":
            lines.append("❌ 严格审计不通过，不建议优先测试。")
        elif verdict_info["verdict"] == "WARN":
            lines.append("⚠️ 热力学可行，但动力学/工程窗口一般，建议谨慎测试。")
        else:
            lines.append("✅ 规整后仍满足基本窗口，可作为实验候选。")

        return "\n".join(lines)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/optimize_solvent_json")
async def optimize_solvent_json(request: OptimizationRequest):
    try:
        return run_physics_engine(request, is_audit=False)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/audit_solvent")
async def audit_solvent(request: OptimizationRequest):
    """
    对候选溶剂库做严格模式优化审计。
    注意：这是“审计候选库可产生的最优解”，不是“审给定配方”。
    若要审核 Generator 的具体配方，请使用 /verify_mixture 或 /audit_mixture。
    """
    try:
        res = run_physics_engine(request, is_audit=True)
        rounded_eval = res["rounded_recipe_eval"]

        verdict_info = evaluate_mixture_verdict(rounded_eval)
        risk_tags: List[str] = list(rounded_eval["risk_tags"])
        if verdict_info["hard_fail_tags"]:
            risk_tags = verdict_info["hard_fail_tags"] + risk_tags
        if not risk_tags and verdict_info["verdict"] == "PASS":
            risk_tags = ["PASSABLE"]

        engineering_suggestions = analyze_engineering_constraints(res["ratios"])

        return {
            "audit_verdict": verdict_info["verdict"],
            "score": verdict_info["score"],
            "hard_fail_tags": verdict_info["hard_fail_tags"],
            "metrics": {
                "RED_Pre": round(rounded_eval["red_pre"], 3),
                "post_distance": round(rounded_eval["dist_p"], 2),
                "post_margin": round(rounded_eval["dist_p"] - request.protect_substance.safe_zone, 2),
                "red_post_norm": round(rounded_eval["red_post_norm"], 3),
                "selectivity_ratio": round(rounded_eval["selectivity_ratio"], 3),
                "mix_hsp": [round(float(x), 2) for x in rounded_eval["mix_hsp"]],
                "avg_vm": round(rounded_eval["avg_vm"], 1),
                "avg_bp": round(rounded_eval["avg_bp"], 1),
                "fast_fraction": round(rounded_eval["fast_fraction"], 2),
                "anchor_fraction": round(rounded_eval["anchor_fraction"], 2),
                "heavy_fraction": round(rounded_eval["heavy_fraction"], 2),
            },
            "risk_tags": risk_tags,
            "engineering_suggestions": engineering_suggestions,
            "optimized_recipe": res["rounded_recipe_pct"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/verify_mixture")
async def verify_mixture(request: VerifyMixtureRequest):
    try:
        if not request.mixture:
            raise HTTPException(status_code=422, detail="Mixture must contain at least one component")
        res = build_fixed_mixture_result(
            mixture=request.mixture,
            solvent_db=request.solvent_db,
            target=request.target_substance,
            protect=request.protect_substance,
        )

        verdict_info = evaluate_mixture_verdict(res)

        return {
            "verdict": verdict_info["verdict"],
            "score": verdict_info["score"],
            "hard_fail_tags": verdict_info["hard_fail_tags"],
            "metrics": {
                "RED_target": round(res["red_pre"], 3),
                "RED_protect": round(res["red_post_norm"], 3),
                "mix_hsp": [round(float(x), 2) for x in res["mix_hsp"]],
                "dist_target": round(res["dist_t"], 3),
                "dist_protect": round(res["dist_p"], 3),
                "selectivity_ratio": round(res["selectivity_ratio"], 3),
                "avg_vm": round(res["avg_vm"], 1),
                "avg_bp": round(res["avg_bp"], 1),
                "fast_fraction": round(res["fast_fraction"], 2),
                "anchor_fraction": round(res["anchor_fraction"], 2),
                "heavy_fraction": round(res["heavy_fraction"], 2),
                "dissolve_status": "OK" if res["is_dissolvable"] else "FAIL",
                "protect_status": "OK" if res["is_safe"] else "FAIL",
                "swelling_risk": res["is_swelling_risk"],
                "slow_diffusion_risk": res["slow_diffusion_risk"],
                "weak_anchor_risk": res["weak_anchor_risk"],
                "low_fast_risk": res["low_fast_risk"],
            },
            "risk_tags": res["risk_tags"],
            "normalized_recipe": {k: round(v * 100, 2) for k, v in res["ratios"].items()},
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/audit_mixture")
async def audit_mixture(request: VerifyMixtureRequest):
    """
    严格审核一个“给定配方”。
    """
    try:
        if not request.mixture:
            raise HTTPException(status_code=422, detail="Mixture must contain at least one component")
        res = build_fixed_mixture_result(
            mixture=request.mixture,
            solvent_db=request.solvent_db,
            target=request.target_substance,
            protect=request.protect_substance,
        )

        verdict_info = evaluate_mixture_verdict(res)

        return {
            "audit_verdict": verdict_info["verdict"],
            "score": verdict_info["score"],
            "hard_fail_tags": verdict_info["hard_fail_tags"],
            "metrics": {
                "RED_Pre": round(res["red_pre"], 3),
                "post_distance": round(res["dist_p"], 2),
                "red_post_norm": round(res["red_post_norm"], 3),
                "selectivity_ratio": round(res["selectivity_ratio"], 3),
                "mix_hsp": [round(float(x), 2) for x in res["mix_hsp"]],
                "avg_vm": round(res["avg_vm"], 1),
                "avg_bp": round(res["avg_bp"], 1),
                "fast_fraction": round(res["fast_fraction"], 2),
                "anchor_fraction": round(res["anchor_fraction"], 2),
                "heavy_fraction": round(res["heavy_fraction"], 2),
            },
            "risk_tags": res["risk_tags"],
            "normalized_recipe": {k: round(v * 100, 2) for k, v in res["ratios"].items()},
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


