"""Estimate HSP from SMILES (Hoftyzer-Van Krevelen group contribution).

Requires the `data-prep` extra (rdkit, openpyxl). Run from the project root.
"""
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors
import os

# ---------------------------------------------------------
# 1. 核心算法：Hansen Solubility Parameters (Hoftyzer-Van Krevelen Method)
# ---------------------------------------------------------
class HSPCalculator:
    """
    基于 Hoftyzer-Van Krevelen 基团贡献法估算 HSP。
    注意：这是一个简化的实现，主要涵盖光刻胶常见的基团（烷基、苯环、酯基、羟基、羧基等）。
    """
    def __init__(self):
        # 定义基团贡献值: [Fd, Fp, Eh, V]
        # Fd: Dispersion component force
        # Fp: Polar component force
        # Eh: Hydrogen bonding energy
        # V: Molar volume
        self.groups = {
            # 基础碳骨架
            "CH3": [420, 0, 0, 33.5],
            "CH2": [270, 0, 0, 16.1],
            "CH":  [80, 0, 0, -1.0],      # V 根据支链调整，此处简化
            "C":   [-70, 0, 0, -19.2],    # 季碳
            "C=":  [400, 0, 0, 13.5],     # 双键碳 (approx for CH2=)
            
            # 环状结构 (芳香环)
            "Phenyl": [1430, 110, 0, 71.4], # 苯环整体
            "Ring_CH": [200, 0, 0, 13.0],   # 脂环 CH (如金刚烷)
            "Ring_CH2": [270, 0, 0, 16.1],  # 脂环 CH2

            # 含氧官能团
            "-COO-": [390, 490, 7000, 18.0],  # 酯基
            "-COOH": [530, 420, 10000, 28.5], # 羧基
            "-OH":   [210, 500, 20000, 10.0], # 羟基 (醇)
            "-O-":   [70, 500, 3000, 3.8],    # 醚键
            "C=O":   [290, 770, 2000, 10.8],  # 酮
        }

    def _match_groups(self, mol):
        """利用 RDKit SMARTS 匹配基团并计数"""
        counts = {k: 0 for k in self.groups}
        
        # 1. 优先匹配复杂官能团 (避免重复计数)
        # 羧基
        matches = mol.GetSubstructMatches(Chem.MolFromSmarts('[CX3](=O)[OX2H1]'))
        counts["-COOH"] = len(matches)
        
        # 酯基 (排除羧基中的 C=O)
        # 简单的策略：先找所有酯，减去羧基
        total_ester_like = len(mol.GetSubstructMatches(Chem.MolFromSmarts('[CX3](=O)[OX2H0]')))
        counts["-COO-"] = total_ester_like # 假设纯酯，实际可能需要更复杂的排除逻辑
        
        # 羟基 (排除羧基中的 OH)
        total_oh = len(mol.GetSubstructMatches(Chem.MolFromSmarts('[OX2H]')))
        counts["-OH"] = max(0, total_oh - counts["-COOH"])
        
        # 苯环
        counts["Phenyl"] = len(mol.GetSubstructMatches(Chem.MolFromSmarts('c1ccccc1')))
        
        # 醚键 (排除酯基中的 O)
        total_ether = len(mol.GetSubstructMatches(Chem.MolFromSmarts('[#6][OX2H0][#6]')))
        counts["-O-"] = max(0, total_ether - counts["-COO-"])

        # 2. 骨架估算 (简化版：通过原子数倒推)
        # RDKit 可以计算 CH3, CH2 等的数量
        # 这里为了脚本简洁，使用 RDKit 的 Fragment 描述符或手动 SMARTS
        counts["CH3"] = len(mol.GetSubstructMatches(Chem.MolFromSmarts('[CH3]')))
        counts["CH2"] = len(mol.GetSubstructMatches(Chem.MolFromSmarts('[CH2]')))
        # 简单的 CH/C 估算可能不准，但在光刻胶聚合物估算中，CH2/CH3 是主要贡献者
        
        return counts

    def calculate(self, smiles):
        mol = Chem.MolFromSmiles(smiles)
        if not mol:
            return None
            
        counts = self._match_groups(mol)
        
        sum_Fd = 0
        sum_Fp2 = 0
        sum_Eh = 0
        sum_V = 0
        
        # 基础骨架修正值 (防止 V 为 0)
        base_V = 0 

        for group, count in counts.items():
            if count > 0:
                params = self.groups[group]
                sum_Fd += count * params[0]
                sum_Fp2 += count * (params[1] ** 2)
                sum_Eh += count * params[2]
                sum_V += count * params[3]

        # 如果没有识别出有效基团，使用 RDKit 的 LabuteASA 估算体积作为兜底
        if sum_V < 5: 
            sum_V = Chem.Descriptors.LabuteASA(mol) # 粗略近似
            
        if sum_V <= 0: return None

        # 计算 Delta
        delta_d = sum_Fd / sum_V
        delta_p = (sum_Fp2 ** 0.5) / sum_V
        delta_h = (sum_Eh / sum_V) ** 0.5
        delta_tot = (delta_d**2 + delta_p**2 + delta_h**2) ** 0.5

        return {
            "HSP_d": round(delta_d, 2),
            "HSP_p": round(delta_p, 2),
            "HSP_h": round(delta_h, 2),
            "HSP_tot": round(delta_tot, 2),
            "Molar_Vol": round(sum_V, 2)
        }

# ---------------------------------------------------------
# 2. 辅助功能：从原代码复用的逻辑 (Tg, 官能团)
# ---------------------------------------------------------
def get_physicochemical_props(mol):
    """计算基础物性和原代码中的 Tg 估算"""
    if not mol: return {}
    
    mw = Descriptors.ExactMolWt(mol)
    logp = Crippen.MolLogP(mol)
    
    # 你的原代码中的 Tg 估算逻辑
    heavy_atom_count = mol.GetNumHeavyAtoms()
    ring_count = rdMolDescriptors.CalcNumRings(mol)
    ring_density = round(ring_count / heavy_atom_count, 3) if heavy_atom_count else 0.0
    tg_est = round(50 + 2.5 * logp + 10 * ring_density, 1)
    
    return {
        "Mw": round(mw, 2),
        "LogP": round(logp, 2),
        "Ring_Density": ring_density,
        "Tg_Est": tg_est
    }

def extract_functional_groups_simple(mol):
    """复用你原代码中的官能团识别逻辑 (简化版)"""
    if not mol: return {}
    
    patterns = {
        "Group_COOH": '[CX3](=O)[OX2H]',
        "Group_Ester": '[CX3](=O)[OX2][#6]',
        "Group_Methacrylate": '[CH2:1]=[C:2]([CH3:3])[CX3:4](=[OX1:5])[OX2H:6]',
        "Group_Benzene": 'c1ccccc1',
        "Group_Adamantyl": 'C1(C2CC3CC(C2)CC(C3)C1)', # 金刚烷
        "Group_OH": '[OX2H]',
    }
    
    results = {}
    for name, smarts in patterns.items():
        pat = Chem.MolFromSmarts(smarts)
        if pat:
            results[name] = len(mol.GetSubstructMatches(pat))
    return results

# ---------------------------------------------------------
# 3. 主程序
# ---------------------------------------------------------
def process_excel(input_path, output_path):
    print(f"📂 正在读取文件: {input_path}")
    
    # 读取无表头的 Excel，假设第一列是 SMILES
    try:
        df = pd.read_excel(input_path, header=None)
        # 如果是 CSV，请改用: df = pd.read_csv(input_path, header=None)
    except Exception as e:
        print(f"❌ 读取失败: {e}")
        return

    smiles_col_idx = 0  # 假设在第1列
    total_rows = len(df)
    print(f"📊 发现 {total_rows} 条数据，开始计算...")

    hsp_calc = HSPCalculator()
    results = []

    for idx, row in df.iterrows():
        smiles = str(row[smiles_col_idx]).strip()
        
        # 进度打印
        if idx % 100 == 0:
            print(f"  Processing {idx}/{total_rows}...")

        mol = Chem.MolFromSmiles(smiles)
        
        if not mol:
            results.append({"SMILES": smiles, "Error": "Invalid SMILES"})
            continue

        # 1. 基础物性 + Tg (来自原代码逻辑)
        props = get_physicochemical_props(mol)
        
        # 2. 官能团统计 (来自原代码逻辑)
        groups = extract_functional_groups_simple(mol)
        
        # 3. HSP 计算 (新增功能)
        hsp = hsp_calc.calculate(smiles)
        
        # 合并结果
        row_data = {"SMILES": smiles}
        row_data.update(props)
        if hsp:
            row_data.update(hsp)
        else:
            row_data.update({"HSP_d": None, "HSP_tot": None}) # 填充空值
            
        row_data.update(groups)
        results.append(row_data)

    # 导出
    result_df = pd.DataFrame(results)
    
    # 整理列顺序
    cols = ['SMILES', 'Mw', 'LogP', 'Tg_Est', 
            'HSP_d', 'HSP_p', 'HSP_h', 'HSP_tot', 'Molar_Vol']
    # 自动添加剩余列
    remaining = [c for c in result_df.columns if c not in cols and c != 'Error']
    final_cols = cols + remaining
    if 'Error' in result_df.columns:
        final_cols.append('Error')
        
    result_df = result_df[final_cols]
    
    result_df.to_excel(output_path, index=False)
    print(f"✅ 处理完成！结果已保存至: {output_path}")

# ---------------------------------------------------------
# 配置区
# ---------------------------------------------------------
if __name__ == "__main__":
    # 请修改这里的输入文件名
    INPUT_FILE = "data/raw/smiles.xlsx"   # 你的原始文件名
    OUTPUT_FILE = "data/raw/hsp_all_results.xlsx" 
    
    # 如果没有这个文件，创建一个模拟文件测试
    if not os.path.exists(INPUT_FILE):
        print("⚠️ 未找到输入文件，正在创建测试文件...")
        test_data = pd.DataFrame(["CC(=O)OC", "c1ccccc1", "CC(=C)C(=O)O"], columns=None)
        test_data.to_excel(INPUT_FILE, index=False, header=False)
        
    process_excel(INPUT_FILE, OUTPUT_FILE)