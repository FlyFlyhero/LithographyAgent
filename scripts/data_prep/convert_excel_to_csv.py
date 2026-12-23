"""Convert the curated Excel sheets in data/raw/typing/ to CSV.

The runtime tables in data/solvents/ were later enriched by hand with
vm/bp/family/anchor/fast/heavy columns, so this output is not a drop-in
replacement for them. Run from the project root.
"""
import os

import pandas as pd

# 定义文件路径配置
DATA_CONFIG = {
    True: {  # 溶
        True: "data/raw/typing/post_in.xlsm",   # 曝光后
        False: "data/raw/typing/pre_in.xlsm",  # 曝光前
    },
    False: {  # 不容
        True: "data/raw/typing/post_out.xlsm", # 曝光后
        False: "data/raw/typing/pre_out.xlsm", # 曝光前
    },
}

# 确保输出目录存在
output_dir = "data/raw/typing/csv_output"
os.makedirs(output_dir, exist_ok=True)

# 遍历所有文件并转换
for solubility_key in DATA_CONFIG:
    for exposure_key in DATA_CONFIG[solubility_key]:
        input_file = DATA_CONFIG[solubility_key][exposure_key]
        output_file = os.path.join(output_dir, os.path.basename(input_file).replace('.xlsm', '.csv'))

        try:
            # 读取 Excel 文件的 Sheet2
            # 假设您期望的数据从第 1 行开始（0-indexed），且包含标题行
            # 如果您的数据实际从第 2 行开始，请将 skiprows=0 改为 skiprows=1
            df = pd.read_excel(
                input_file,
                sheet_name='Sheet2',
                engine='openpyxl',
                skiprows=0,      # 👈 跳过前面的行数，根据实际情况调整
                usecols="A:J"    # 👈 明确指定读取 A 到 J 列（共 10 列）
            )

            # 检查是否读取到了正确的列名
            expected_columns = [
                'name', 'smiles', 'delta_d', 'delta_p', 'delta_h',
                '蒸气危害 (VHI)', '生物蓄积 (logKow)', '反应活性 (MIR)',
                '挥发稳定性 (Evap)', '综合评价总结'
            ]

            # 如果列名不匹配，可能是读到了下面的数值表，尝试调整 skiprows
            if not set(expected_columns).issubset(set(df.columns)):
                print(f"⚠️  {input_file} 列名不匹配，尝试调整 skiprows...")
                # 尝试跳过 1 行再读
                df = pd.read_excel(
                    input_file,
                    sheet_name='Sheet2',
                    engine='openpyxl',
                    skiprows=1,      # 👈 尝试跳过 1 行
                    usecols="A:J"
                )
                if not set(expected_columns).issubset(set(df.columns)):
                    print(f"❌ 无法自动识别数据区域，请手动检查 {input_file} 的 Sheet2")
                    continue

            # 保存为 CSV 文件
            df.to_csv(output_file, index=False, encoding='utf-8')
            print(f"✅ 成功转换: {input_file} -> {output_file}")

        except Exception as e:
            print(f"❌ 转换失败 {input_file}: {e}")

print("\n🎉 所有文件转换完成！")