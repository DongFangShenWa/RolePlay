import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 保持无字体依赖，恢复默认设置
sns.set_theme(style="whitegrid")

# 【全局配置】全局禁止 pandas 使用科学计数法，保留 2 位小数
pd.set_option('display.float_format', lambda x: '%.2f' % x)


def analyze_persona_vs_direct(folder_path):
    # 1. 检索所有 json 文件
    json_files = [f for f in os.listdir(folder_path) if f.endswith('.json')]

    if not json_files:
        print("❌ 未在当前文件夹下找到任何 .json 文件。")
        return

    print(f"🚀 找到 {len(json_files)} 个 JSON 文件，开始进行多维度（Dynamic vs Direct）拆分统计...")

    for file_name in json_files:
        base_name = os.path.splitext(file_name)[0]
        file_path = os.path.join(folder_path, file_name)

        # 为每一个独立模型创建专属的子文件夹
        output_folder = os.path.join(folder_path, "新格式拆分结果_Output", base_name)
        os.makedirs(output_folder, exist_ok=True)

        try:
            # 读取并解析数据
            with open(file_path, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)

            if not isinstance(raw_data, list):
                raw_data = [raw_data]

            flattened_data = []

            for item in raw_data:
                if not item or not isinstance(item, dict):
                    continue

                # 增加安全判空兜底
                source_info = item.get("source_info")
                if source_info is None:
                    source_info = {}

                metadata = item.get("metadata")
                if metadata is None:
                    metadata = {}

                base_info = {
                    "source_file": source_info.get("source_file", "Unknown_Source"),
                    "type": source_info.get("type", "Unknown_Type"),  # 重新加回 type
                    "question": source_info.get("question", "Unknown"),
                    "answer": source_info.get("answer", None),
                    "complexity_score": metadata.get("complexity_score", None)
                }

                # 核心 Token 和时间键名列表（增加了 output_tokens 的兼容与提取）
                target_keys = ['prompt_tokens', 'completion_tokens', 'output_tokens', 'total_tokens', 'reasoning_tokens', 'query_time']

                # 1. 提取并拉平 dynamic_persona_results
                dynamic_part = item.get("dynamic_persona_results")
                if isinstance(dynamic_part, dict) and dynamic_part:
                    dynamic_record = base_info.copy()
                    dynamic_record["output_mode"] = "Dynamic_Persona"

                    for k in target_keys:
                        if k in dynamic_part:
                            dynamic_record[k] = dynamic_part[k]
                    flattened_data.append(dynamic_record)

                # 2. 提取并拉平 direct_query_results
                direct_part = item.get("direct_query_results")
                if isinstance(direct_part, dict) and direct_part:
                    direct_record = base_info.copy()
                    direct_record["output_mode"] = "Direct_Query"

                    for k in target_keys:
                        if k in direct_part:
                            direct_record[k] = direct_part[k]
                    flattened_data.append(direct_record)

            if not flattened_data:
                print(f"⚠️ 文件 {file_name} 中未提取到有效的输出节点。")
                continue

            df = pd.DataFrame(flattened_data)

            # 动态获取当前 DataFrame 中实际存在的数值列
            numeric_cols = [col for col in target_keys if col in df.columns]
            for col in numeric_cols:
                df[col] = pd.to_numeric(df[col], errors='coerce')

            # ==== 一、全面多维度分组统计 ====
            # 1. 核心大盘总看板 (Dynamic 组 vs Direct 组)
            mode_stats = df.groupby('output_mode')[numeric_cols].agg(['count', 'mean', 'max', 'min', 'var', 'std']).T

            # 2. 维度一：按 来源文件 (source_file) + 模式 联合统计
            has_source_file = 'source_file' in df.columns and df['source_file'].nunique() > 0
            if has_source_file:
                source_summary = df.groupby(['source_file', 'output_mode'])[numeric_cols].agg(['mean', 'max', 'var'])

            # 3. 维度二：按 题型小类 (type) + 模式 联合统计
            has_type = 'type' in df.columns and df['type'].nunique() > 0
            if has_type:
                type_summary = df.groupby(['type', 'output_mode'])[numeric_cols].agg(['mean', 'max', 'var'])

            # ==== 二、导出数据到独立 XLSX 报表 ====
            xlsx_path = os.path.join(output_folder, f"{base_name}_拆分对比报告.xlsx")
            with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
                # 显式指定 float_format，确保导出的 Excel 里也是直观数字，无科学计数法
                df.to_excel(writer, sheet_name='数据明细拉平', index=False, float_format='%.2f')
                mode_stats.to_excel(writer, sheet_name='Dynamic_vs_Direct大盘', float_format='%.2f')
                if has_source_file:
                    source_summary.to_excel(writer, sheet_name='来源文件拆分看板', float_format='%.2f')
                if has_type:
                    type_summary.to_excel(writer, sheet_name='题型小类拆分看板', float_format='%.2f')

            # ==== 三、生成结构工整的 TXT 总结报告 ====
            txt_path = os.path.join(output_folder, f"{base_name}_拆分对比统计.txt")
            with open(txt_path, 'w', encoding='utf-8') as out_f:
                out_f.write("=" * 85 + "\n")
                out_f.write(f"📊 {base_name} 模型输出模式数据多维度对比报告\n")
                out_f.write(f"处理文件: {file_name}\n")
                out_f.write("=" * 85 + "\n\n")

                out_f.write("一、【两种输出模式大盘核心数据对比（均值/方差/最大值）】\n")
                out_f.write("-" * 85 + "\n")
                # 显式使用 float_format 格式化字符串输出，彻底抹除 e-3 等科学计数法
                out_f.write(mode_stats.to_string(float_format=lambda x: f"{x:.2f}") + "\n\n")

                if has_source_file:
                    out_f.write("二、【按来源文件下 (source_file) 两种模式的独立表现】\n")
                    out_f.write("-" * 85 + "\n")
                    for col in numeric_cols:
                        out_f.write(f"📌 核心指标: {col} 在不同 [来源文件] 下的表现:\n")
                        sub_df = df.groupby(['source_file', 'output_mode'])[col].agg(
                            ['mean', 'max', 'var', 'count'])
                        sub_df.columns = ['平均值', '最大值', '方差', '样本数']
                        out_f.write(sub_df.to_string(float_format=lambda x: f"{x:.2f}") + "\n\n")

                if has_type:
                    out_f.write("三、【按题型小类下 (type) 两种模式的独立表现】\n")
                    out_f.write("-" * 85 + "\n")
                    for col in numeric_cols:
                        out_f.write(f"📌 核心指标: {col} 在不同 [题型小类] 下的表现:\n")
                        sub_df = df.groupby(['type', 'output_mode'])[col].agg(['mean', 'max', 'var', 'count'])
                        sub_df.columns = ['平均值', '最大值', '方差', '样本数']
                        out_f.write(sub_df.to_string(float_format=lambda x: f"{x:.2f}") + "\n\n")

                out_f.write(f"提示: XLSX 报表中已包含拉平后的原始明细，可用于二次透视。")

            # ==== 四、自动化可视化绘图 (生成 2 张包含 type 的图表，纯英文无视本地字体) ====
            # 图表 1：总 Token 消耗对比 (Total Tokens) - 按题型 type 展示
            if has_type:
                plt.figure(figsize=(12, 6))
                sns.barplot(data=df, x='type', y='total_tokens', hue='output_mode', errorbar=None, palette='muted')
                plt.title(f'Total Tokens Comparison by Task Type ({base_name})', fontsize=13, pad=15)
                plt.xlabel('Task Type (type)', fontsize=11)
                plt.ylabel('Average Total Tokens', fontsize=11)
                plt.xticks(rotation=20)
                plt.legend(title='Output Mode')
                plt.tight_layout()
                plt.savefig(os.path.join(output_folder, f"{base_name}_Total_Tokens_按题型对比图.png"), dpi=200)
                plt.close()

                # 图表 2：响应/耗时对比 (Query Time) - 按题型 type 展示
                if 'query_time' in df.columns:
                    plt.figure(figsize=(12, 6))
                    sns.barplot(data=df, x='type', y='query_time', hue='output_mode', errorbar=None, palette='Set2')
                    plt.title(f'Query Time Comparison by Task Type ({base_name})', fontsize=13, pad=15)
                    plt.xlabel('Task Type (type)', fontsize=11)
                    plt.ylabel('Average Query Time (seconds)', fontsize=11)
                    plt.xticks(rotation=20)
                    plt.legend(title='Output Mode')
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_folder, f"{base_name}_Query_Time_按题型对比图.png"), dpi=200)
                    plt.close()

            print(f"✅ 成功处理并隔离模型目录: {base_name} -> 已输出多维度分析报表与图表。")

        except Exception as e:
            print(f"❌ 处理文件 {file_name} 时发生未知错误: {str(e)}")

    print(
        f"\n🎉【全部完成】所有模型的独立统计文件夹已妥善生成至：\n➡️ {os.path.join(folder_path, '新格式拆分结果_Output')}")


if __name__ == "__main__":
    work_dir = "dataset/for_alpaca"
    analyze_persona_vs_direct(work_dir)