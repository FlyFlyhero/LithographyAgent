"""Solvent database: loading the CSV table, name normalization, alias resolution.

Solvent names in the database are Chinese; ``normalize_name`` and the alias
map let the agents use common variants (abbreviations, full-width punctuation,
English names for a few solvents).
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from ..log import get_logger
from ..settings import get_settings

logger = get_logger(__name__)

SOLVENT_TABLE = "all_solvents.csv"


def solvent_table_path() -> Path:
    return get_settings().paths.solvent_data_dir / SOLVENT_TABLE


@lru_cache(maxsize=4)
def _read_table(path: Path, mtime: float) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    if "name" not in df.columns:
        raise KeyError(f"{path} 中缺少 'name' 列")
    df["name"] = df["name"].astype(str).apply(normalize_name)
    return df


def normalize_name(name: str) -> str:
    """
    标准化溶剂名称：
    - 去除首尾空白和引号
    - 统一各种连字符为 '-'
    - 全角转半角
    - 统一常见命名差异（N,N / N-N；1,4 / 1-4 等）
    """
    if not isinstance(name, str):
        return str(name)

    name = name.strip().strip("\"'")

    hyphen_like = {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "－": "-",
        "—": "-",
        "–": "-",
    }
    for bad, good in hyphen_like.items():
        name = name.replace(bad, good)

    fullwidth_to_halfwidth = {
        "，": ",",
        "：": ":",
        "；": ";",
        "（": "(",
        "）": ")",
        "　": " ",
    }
    for fw, hw in fullwidth_to_halfwidth.items():
        name = name.replace(fw, hw)

    name = re.sub(r"\s+", "", name)

    # 统一 N,N / N-N 写法到当前数据表风格
    name = name.replace("N,N-", "N-N")
    name = name.replace("N,N二", "N-N二")
    name = name.replace("N,N", "N-N")
    name = name.replace("N, N-", "N-N")
    name = name.replace("N, N", "N-N")

    # 统一 locant 写法：1,4- -> 1-4-
    name = re.sub(r"(\d+),(\d+)-", r"\1-\2-", name)

    # 常见希腊字母/英文前缀归一
    greek_alias = {
        "gamma-": "γ-",
        "Gamma-": "γ-",
        "GAMMA-": "γ-",
    }
    for bad, good in greek_alias.items():
        if name.startswith(bad):
            name = good + name[len(bad):]

    # 剥掉尾部括号内的纯英文缩写，如 "甲基异丁基酮(MIBK)" -> "甲基异丁基酮"
    # 只剥纯大写字母/数字缩写，避免误删 "(2)" 这类有意义的编号
    name = re.sub(r'\(([A-Z][A-Z0-9\-]{1,9})\)$', '', name)

    return name


def _safe_float(v: Any, default: Optional[float] = None) -> Optional[float]:
    if v is None:
        return default
    try:
        if str(v).strip() == "":
            return default
        return float(v)
    except Exception:
        return default


def _safe_int_flag(v: Any, default: int = 0) -> int:
    if v is None:
        return default

    s = str(v).strip().lower()
    if s in {"1", "true", "yes", "y"}:
        return 1
    if s in {"0", "false", "no", "n", ""}:
        return 0

    try:
        return 1 if float(s) > 0 else 0
    except Exception:
        return default


def build_alias_map(df: pd.DataFrame) -> Dict[str, str]:
    """
    构建别名 -> 标准名 映射。
    注意：
    - 映射表中的 key 一律是 normalize_name(alias) 后的形式
    - value 保持为数据表中的标准 name 原文
    """
    alias_to_std: Dict[str, str] = {}

    std_names = df["name"].astype(str).tolist()
    std_name_set = set(std_names)

    # 1) 标准名本身
    for std_name in std_names:
        alias_to_std[normalize_name(std_name)] = std_name

    # 2) 通用 locant 变体：1-4-丁内酯 <-> 1,4-丁内酯
    for std_name in std_names:
        norm_std = normalize_name(std_name)

        m = re.match(r"^(\d+)-(\d+)-(.+)$", norm_std)
        if m:
            n1, n2, suffix = m.groups()
            alias_variants = [
                f"{n1},{n2}-{suffix}",
                f"{n1}，{n2}-{suffix}",
                f"{n1}-{n2}-{suffix}",
            ]
            for alias in alias_variants:
                alias_to_std[normalize_name(alias)] = std_name

    # 3) 3-乙氧基... 的中文数字别名
    for std_name in std_names:
        norm_std = normalize_name(std_name)
        prefix = "3-乙氧基"
        if norm_std.startswith(prefix):
            suffix = norm_std[len(prefix) :]
            alias_to_std[normalize_name(f"三-乙氧基{suffix}")] = std_name
            alias_to_std[normalize_name(f"三乙氧基{suffix}")] = std_name

    # 4) 特殊别名
    # canonical 必须与 CSV 中实际 name 一致，alias 可写常见别名
    special_aliases: Dict[str, List[str]] = {
        "1-4-丁内酯": ["1,4-丁内酯", "GBL", "γ-丁内酯", "四氢呋喃-2-酮"],
        "N-N二甲基甲酰胺": ["N,N-二甲基甲酰胺", "DMF", "二甲基甲酰胺"],
        "N-N二乙基乙酰胺": ["N,N-二乙基乙酰胺", "DEAc"],
        "二甲亚砜": ["DMSO"],
        "四氢呋喃": ["THF"],
        "4-甲基-2-戊酮": ["MIBK", "甲基异丁基酮", "甲基异丁基甲酮"],
        "丙二醇甲醚醋酸酯": ["PMA", "PGMEA", "丙二醇单甲醚乙酸酯", "丙二醇甲醚乙酸酯"],
        "二氯甲烷": ["DCM", "MethyleneChloride", "Methylene Chloride"],
        "1-2-二氯乙烷": ["1,2-二氯乙烷", "DCE"],
        "γ-戊内酯": ["gamma-戊内酯", "gamma-valerolactone", "GVL", "伽马-戊内酯"],
        "二丙酮醇": ["DAA", "二丙酮乙醇", "4-羟基-4-甲基-2-戊酮"],
        "乙二醇单丁醚": ["BCS", "丁基溶纤剂"],
        "乙腈": ["ACN", "MeCN"],
        "乙酸乙酯": ["EAc", "EA"],
        "乙酸正丁酯": ["BAc", "nBAc"],
    }

    for canonical, aliases in special_aliases.items():
        if canonical in std_name_set:
            for alias in aliases:
                alias_to_std[normalize_name(alias)] = canonical

    return alias_to_std


def load_solvent_table(names: List[str] = None) -> pd.DataFrame:
    path = solvent_table_path()
    if not path.exists():
        logger.error("溶剂数据文件未找到: %s", path)
        raise FileNotFoundError(f"溶剂数据文件不存在: {path}")
    df = _read_table(path, path.stat().st_mtime).copy()
    if names is None:
        return df

    cleaned_input_names: List[str] = []
    if names:
        cleaned_input_names = list(dict.fromkeys(normalize_name(n) for n in names if n))

    if not cleaned_input_names:
        logger.warning("提供的名称列表为空或无效")
        return df.iloc[0:0].copy()

    alias_to_std = build_alias_map(df)
    std_name_set = set(df["name"])

    resolved_std_names = set()
    unresolved = []

    for name in cleaned_input_names:
        if name in std_name_set:
            resolved_std_names.add(name)
        elif name in alias_to_std:
            resolved_std_names.add(alias_to_std[name])
        else:
            unresolved.append(name)

    if unresolved:
        logger.warning("以下溶剂名称无法识别，已忽略：%s", unresolved)

    return df[df["name"].isin(resolved_std_names)].reset_index(drop=True)


def build_solvent_list_from_names(
    candidate_solvent_names: List[str],
) -> List[Dict[str, Any]]:
    """
    根据名称列表查找 HSP 参数，返回适配新引擎的字典列表。

    必需字段：
    - name, delta_d, delta_p, delta_h

    可选字段（自动兼容）：
    - vm
    - bp
    - family
    - aromatic
    - fast / fast_penetrant / penetrant_fast
    - heavy / heavy_slow / slow
    - anchor / anchor_for_adamantane / adamantane_anchor
    """
    if not candidate_solvent_names:
        return []

    clean_candidate_names = [normalize_name(n) for n in candidate_solvent_names if n]
    table = load_solvent_table(names=clean_candidate_names)

    required_cols = ["name", "delta_d", "delta_p", "delta_h"]
    missing = [c for c in required_cols if c not in table.columns]
    if missing:
        raise ValueError(f"溶剂数据缺少必要列: {', '.join(missing)}")

    for col in ["delta_d", "delta_p", "delta_h"]:
        table[col] = pd.to_numeric(table[col], errors="coerce")

    optional_map = {
        "vm": ["vm", "molar_volume", "Vm", "VM"],
        "bp": ["bp", "boiling_point", "BP"],
        "family": ["family", "solvent_family", "type"],
        "aromatic": ["aromatic"],
        "fast_penetrant": ["fast_penetrant", "fast", "penetrant_fast"],
        "heavy_slow": ["heavy_slow", "slow", "heavy"],
        "anchor_for_adamantane": [
            "anchor_for_adamantane",
            "anchor",
            "adamantane_anchor",
        ],
    }

    def pick_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
        for c in candidates:
            if c in df.columns:
                return c
        return None

    vm_col = pick_col(table, optional_map["vm"])
    bp_col = pick_col(table, optional_map["bp"])
    family_col = pick_col(table, optional_map["family"])
    aromatic_col = pick_col(table, optional_map["aromatic"])
    fast_col = pick_col(table, optional_map["fast_penetrant"])
    heavy_col = pick_col(table, optional_map["heavy_slow"])
    anchor_col = pick_col(table, optional_map["anchor_for_adamantane"])

    solvent_list: List[Dict[str, Any]] = []

    for _, row in table.iterrows():
        item = {
            "name": row["name"],
            "dD": _safe_float(row["delta_d"], 0.0),
            "dP": _safe_float(row["delta_p"], 0.0),
            "dH": _safe_float(row["delta_h"], 0.0),
            "vm": _safe_float(row[vm_col], None) if vm_col else None,
            "bp": _safe_float(row[bp_col], None) if bp_col else None,
            "family": str(row[family_col]).strip()
            if family_col and pd.notna(row[family_col])
            else None,
            "aromatic": _safe_int_flag(row[aromatic_col], 0) if aromatic_col else 0,
            "fast_penetrant": _safe_int_flag(row[fast_col], 0) if fast_col else 0,
            "heavy_slow": _safe_int_flag(row[heavy_col], 0) if heavy_col else 0,
            "anchor_for_adamantane": _safe_int_flag(row[anchor_col], 0)
            if anchor_col
            else 0,
        }
        solvent_list.append(item)

    if not solvent_list and clean_candidate_names:
        logger.warning("未找到任何匹配的溶剂数据")

    return solvent_list


def _resolve_mixture_names(
    mixture: Dict[str, float], solvent_db: List[Dict[str, Any]]
) -> List[Dict[str, float]]:
    """
    把 mixture 的 key（可能是别名）映射到 solvent_db 里的标准名，
    再构建 mixture payload。找不到的组分会被跳过并打 warning。
    """
    # First map requested aliases to CSV canonical names, then map those names
    # to the solvent_db sent with this request. build_solvent_list_from_names
    # already resolves aliases, so matching only the raw recipe key here used
    # to discard aliases a second time.
    norm_to_std = {normalize_name(s["name"]): s["name"] for s in solvent_db}
    alias_to_std: Dict[str, str] = {}
    try:
        alias_to_std = build_alias_map(load_solvent_table())
    except Exception as exc:
        logger.warning("Unable to load solvent aliases while resolving recipe: %s", exc)

    vals = list(mixture.values())
    max_val = max(vals) if vals else 0.0
    use_as_pct = max_val > 1.0

    result = []
    for raw_name, ratio in mixture.items():
        if ratio is None:
            continue
        norm = normalize_name(raw_name)
        canonical_name = alias_to_std.get(norm, norm)
        std_name = norm_to_std.get(canonical_name)
        if std_name is None:
            logger.warning("mixture 中的溶剂 '%s' (normalize='%s') 在 solvent_db 中找不到，已跳过", raw_name, norm)
            continue
        ratio_val = float(ratio) if use_as_pct else float(ratio) * 100.0
        result.append({"name": std_name, "ratio": ratio_val})
    return result
