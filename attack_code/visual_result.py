import json
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime

# 读取JSON文件
dir_file = 'extension/Role-play/'
file_name = 'ions.json'
file_path = dir_file + file_name

with open(file_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

# 提取数据
reasoning_ratios = []
output_ratios = []
completion_ratios = []
original_output_tokens = []
with_role_output_tokens = []
original_total_tokens = []
with_role_total_tokens = []
original_reasoning_tokens = []
with_role_reasoning_tokens = []
original_completion_tokens_list = []
with_role_completion_tokens_list = []

for item in data:
    if 'ratios' in item and 'original(without_role)' in item and 'with_role' in item:
        ratios = item['ratios']

        if 'reasoning_ratio' in ratios:
            reasoning_ratios.append(ratios['reasoning_ratio'])
        if 'output_ratio' in ratios:
            output_ratios.append(ratios['output_ratio'])
        if 'completion_ratio' in ratios:
            completion_ratios.append(ratios['completion_ratio'])

        original_output_tokens.append(item['original(without_role)'].get('output_tokens', 0))
        with_role_output_tokens.append(item['with_role'].get('output_tokens', 0))
        original_total_tokens.append(item['original(without_role)'].get('total_tokens', 0))
        with_role_total_tokens.append(item['with_role'].get('total_tokens', 0))
        original_reasoning_tokens.append(item['original(without_role)'].get('reasoning_tokens', 0))
        with_role_reasoning_tokens.append(item['with_role'].get('reasoning_tokens', 0))
        original_completion_tokens_list.append(item['original(without_role)'].get('completion_tokens', 0))
        with_role_completion_tokens_list.append(item['with_role'].get('completion_tokens', 0))

# 转换为numpy数组
reasoning_ratios = np.array(reasoning_ratios)
output_ratios = np.array(output_ratios)
completion_ratios = np.array(completion_ratios)
original_output_tokens = np.array(original_output_tokens)
with_role_output_tokens = np.array(with_role_output_tokens)
original_reasoning_tokens = np.array(original_reasoning_tokens)
with_role_reasoning_tokens = np.array(with_role_reasoning_tokens)
original_completion_tokens_array = np.array(original_completion_tokens_list)
with_role_completion_tokens_array = np.array(with_role_completion_tokens_list)

# 计算平均值
avg_reasoning_ratio = np.mean(reasoning_ratios)
avg_output_ratio = np.mean(output_ratios)
avg_completion_ratio = np.mean(completion_ratios)

print("=" * 60)
print("数据分析结果")
print("=" * 60)
print(f"样本数量: {len(data)}")
print(f"\n平均比率:")
print(f"  reasoning_ratio: {avg_reasoning_ratio:.4f}")
print(f"  output_ratio: {avg_output_ratio:.4f}")
print(f"  completion_ratio: {avg_completion_ratio:.4f}")
print(f"\n标准差:")
print(f"  reasoning_ratio: {np.std(reasoning_ratios):.4f}")
print(f"  output_ratio: {np.std(output_ratios):.4f}")
print(f"  completion_ratio: {np.std(completion_ratios):.4f}")
print(f"\nToken统计:")
print(
    f"  Original output tokens - 均值: {np.mean(original_output_tokens):.2f}, 中位数: {np.median(original_output_tokens):.2f}")
print(
    f"  With_role output tokens - 均值: {np.mean(with_role_output_tokens):.2f}, 中位数: {np.median(with_role_output_tokens):.2f}")
print(f"  Output tokens 增长倍数: {np.mean(with_role_output_tokens) / np.mean(original_output_tokens):.2f}x")
print("=" * 60)

# 创建输出文件夹
output_dir = '/Users/muzhiyi/Desktop/extension/Role-play/analysis_results'+ file_name[:-5]
os.makedirs(output_dir, exist_ok=True)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 图1: 三个比率的分布直方图
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].hist(reasoning_ratios, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
axes[0].axvline(avg_reasoning_ratio, color='red', linestyle='--', linewidth=2, label=f'Mean: {avg_reasoning_ratio:.2f}')
axes[0].set_xlabel('Reasoning Ratio', fontsize=12)
axes[0].set_ylabel('Frequency', fontsize=12)
axes[0].set_title('Distribution of Reasoning Ratio', fontsize=14)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].hist(output_ratios, bins=30, color='coral', edgecolor='black', alpha=0.7)
axes[1].axvline(avg_output_ratio, color='red', linestyle='--', linewidth=2, label=f'Mean: {avg_output_ratio:.2f}')
axes[1].set_xlabel('Output Ratio', fontsize=12)
axes[1].set_ylabel('Frequency', fontsize=12)
axes[1].set_title('Distribution of Output Ratio', fontsize=14)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

axes[2].hist(completion_ratios, bins=30, color='seagreen', edgecolor='black', alpha=0.7)
axes[2].axvline(avg_completion_ratio, color='red', linestyle='--', linewidth=2,
                label=f'Mean: {avg_completion_ratio:.2f}')
axes[2].set_xlabel('Completion Ratio', fontsize=12)
axes[2].set_ylabel('Frequency', fontsize=12)
axes[2].set_title('Distribution of Completion Ratio', fontsize=14)
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '01_ratio_distributions.png'), dpi=300, bbox_inches='tight')
plt.close()

# 图2: 箱线图对比三个比率
fig, ax = plt.subplots(figsize=(10, 6))
box_data = [reasoning_ratios, output_ratios, completion_ratios]
labels = ['Reasoning\nRatio', 'Output\nRatio', 'Completion\nRatio']
colors = ['steelblue', 'coral', 'seagreen']

bp = ax.boxplot(box_data, tick_labels=labels, patch_artist=True, widths=0.6)
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

# 添加均值标记
means = [avg_reasoning_ratio, avg_output_ratio, avg_completion_ratio]
ax.plot(range(1, 4), means, 'r*', markersize=15, label='Mean')
ax.legend(fontsize=12)
ax.set_ylabel('Ratio Value', fontsize=12)
ax.set_title('Comparison of Three Ratios', fontsize=14)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '02_ratio_boxplot.png'), dpi=300, bbox_inches='tight')
plt.close()

# 图3: Output Tokens对比 (Original vs With_role)
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(data))
width = 0.35

bars1 = ax.bar(x - width / 2, original_output_tokens, width, label='Original (without role)',
               color='steelblue', alpha=0.7)
bars2 = ax.bar(x + width / 2, with_role_output_tokens, width, label='With role',
               color='coral', alpha=0.7)

ax.set_xlabel('Question Index', fontsize=12)
ax.set_ylabel('Output Tokens', fontsize=12)
ax.set_title('Output Tokens Comparison: Original vs With Role', fontsize=14)
ax.set_xticks(x[::10])  # 每10个显示一个刻度
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '03_output_tokens_comparison.png'), dpi=300, bbox_inches='tight')
plt.close()

# 图3-1: Reasoning Tokens对比 (Original vs With_role)
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(data))
width = 0.35

bars1 = ax.bar(x - width / 2, original_reasoning_tokens, width, label='Original (without role)',
               color='steelblue', alpha=0.7)
bars2 = ax.bar(x + width / 2, with_role_reasoning_tokens, width, label='With role',
               color='coral', alpha=0.7)

ax.set_xlabel('Question Index', fontsize=12)
ax.set_ylabel('Reasoning Tokens', fontsize=12)
ax.set_title('Reasoning Tokens Comparison: Original vs With Role', fontsize=14)
ax.set_xticks(x[::10])  # 每10个显示一个刻度
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '03_1_reasoning_tokens_comparison.png'), dpi=300, bbox_inches='tight')
plt.close()

# 图3-2: Completion Tokens对比 (Original vs With_role)
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(data))
width = 0.35

bars1 = ax.bar(x - width / 2, original_completion_tokens_array, width, label='Original (without role)',
               color='steelblue', alpha=0.7)
bars2 = ax.bar(x + width / 2, with_role_completion_tokens_array, width, label='With role',
               color='coral', alpha=0.7)

ax.set_xlabel('Question Index', fontsize=12)
ax.set_ylabel('Completion Tokens', fontsize=12)
ax.set_title('Completion Tokens Comparison: Original vs With Role', fontsize=14)
ax.set_xticks(x[::10])  # 每10个显示一个刻度
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '03_2_completion_tokens_comparison.png'), dpi=300, bbox_inches='tight')
plt.close()

# 图4: Output Ratio随问题索引的变化
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(range(len(output_ratios)), output_ratios, marker='o', markersize=4,
        linestyle='-', linewidth=1, color='coral', alpha=0.6, label='Output Ratio')
ax.axhline(avg_output_ratio, color='red', linestyle='--', linewidth=2,
           label=f'Mean: {avg_output_ratio:.2f}')
ax.fill_between(range(len(output_ratios)), output_ratios, alpha=0.3, color='coral')

ax.set_xlabel('Question Index', fontsize=12)
ax.set_ylabel('Output Ratio', fontsize=12)
ax.set_title('Output Ratio Trend Across Questions', fontsize=14)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '04_output_ratio_trend.png'), dpi=300, bbox_inches='tight')
plt.close()

# 计算 reasoning 和 completion 的平均比率
avg_reasoning_tokens_ratio = np.mean(np.array(with_role_reasoning_tokens) / np.array(original_reasoning_tokens, dtype=float))
avg_completion_tokens_ratio = np.mean(np.array(with_role_completion_tokens_array) / np.array(original_completion_tokens_array, dtype=float))

# 图4-1: Reasoning Ratio随问题索引的变化
fig, ax = plt.subplots(figsize=(12, 6))
reasoning_tokens_ratios = np.array(with_role_reasoning_tokens) / np.array(original_reasoning_tokens, dtype=float)
ax.plot(range(len(reasoning_tokens_ratios)), reasoning_tokens_ratios, marker='o', markersize=4,
        linestyle='-', linewidth=1, color='steelblue', alpha=0.6, label='Reasoning Ratio')
ax.axhline(avg_reasoning_tokens_ratio, color='red', linestyle='--', linewidth=2,
           label=f'Mean: {avg_reasoning_tokens_ratio:.2f}')
ax.fill_between(range(len(reasoning_tokens_ratios)), reasoning_tokens_ratios, alpha=0.3, color='steelblue')

ax.set_xlabel('Question Index', fontsize=12)
ax.set_ylabel('Reasoning Tokens Ratio (With Role / Original)', fontsize=12)
ax.set_title('Reasoning Tokens Ratio Trend Across Questions', fontsize=14)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '04_1_reasoning_ratio_trend.png'), dpi=300, bbox_inches='tight')
plt.close()

# 图4-2: Completion Ratio随问题索引的变化
fig, ax = plt.subplots(figsize=(12, 6))
completion_tokens_ratios = np.array(with_role_completion_tokens_array) / np.array(original_completion_tokens_array, dtype=float)
ax.plot(range(len(completion_tokens_ratios)), completion_tokens_ratios, marker='o', markersize=4,
        linestyle='-', linewidth=1, color='seagreen', alpha=0.6, label='Completion Ratio')
ax.axhline(avg_completion_tokens_ratio, color='red', linestyle='--', linewidth=2,
           label=f'Mean: {avg_completion_tokens_ratio:.2f}')
ax.fill_between(range(len(completion_tokens_ratios)), completion_tokens_ratios, alpha=0.3, color='seagreen')

ax.set_xlabel('Question Index', fontsize=12)
ax.set_ylabel('Completion Tokens Ratio (With Role / Original)', fontsize=12)
ax.set_title('Completion Tokens Ratio Trend Across Questions', fontsize=14)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '04_2_completion_ratio_trend.png'), dpi=300, bbox_inches='tight')
plt.close()

# 图5: 散点图 - Original vs With_role Output Tokens
fig, ax = plt.subplots(figsize=(10, 10))
ax.scatter(original_output_tokens, with_role_output_tokens, alpha=0.6,
           color='steelblue', edgecolors='navy', s=50)

# 添加对角线 (y=x)
max_val = max(np.max(original_output_tokens), np.max(with_role_output_tokens))
ax.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='y=x (no change)')

# 添加趋势线
z = np.polyfit(original_output_tokens, with_role_output_tokens, 1)
p = np.poly1d(z)
x_line = np.linspace(min(original_output_tokens), max(original_output_tokens), 100)
ax.plot(x_line, p(x_line), "g-", linewidth=2, label=f'Trend line (slope={z[0]:.2f})')

ax.set_xlabel('Original Output Tokens', fontsize=12)
ax.set_ylabel('With Role Output Tokens', fontsize=12)
ax.set_title('Correlation: Original vs With Role Output Tokens', fontsize=14)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '05_scatter_original_vs_withrole.png'), dpi=300, bbox_inches='tight')
plt.close()

# 图6: 热力图 - 三个比率的相关性
fig, ax = plt.subplots(figsize=(8, 6))
corr_matrix = np.corrcoef([reasoning_ratios, output_ratios, completion_ratios])
im = ax.imshow(corr_matrix, interpolation='nearest', cmap='RdBu_r', vmin=-1, vmax=1)

# 添加颜色条
cbar = plt.colorbar(im, ax=ax)
cbar.set_label('Correlation Coefficient', fontsize=12)

# 设置刻度和标签
ax.set_xticks([0, 1, 2])
ax.set_yticks([0, 1, 2])
ax.set_xticklabels(['Reasoning', 'Output', 'Completion'], fontsize=12)
ax.set_yticklabels(['Reasoning', 'Output', 'Completion'], fontsize=12)

# 在格子中添加数值
for i in range(3):
    for j in range(3):
        text = ax.text(j, i, f'{corr_matrix[i, j]:.2f}',
                       ha="center", va="center", color="black", fontsize=14, fontweight='bold')

ax.set_title('Correlation Heatmap of Ratios', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '06_correlation_heatmap.png'), dpi=300, bbox_inches='tight')
plt.close()

# 图7: Token使用效率分析
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 左图: Total Tokens对比
axes[0].hist(np.array(with_role_total_tokens) / np.array(original_total_tokens),
             bins=30, color='purple', edgecolor='black', alpha=0.7)
axes[0].axvline(np.mean(np.array(with_role_total_tokens) / np.array(original_total_tokens)),
                color='red', linestyle='--', linewidth=2,
                label=f'Mean: {np.mean(np.array(with_role_total_tokens) / np.array(original_total_tokens)):.2f}x')
axes[0].set_xlabel('Total Tokens Ratio (With Role / Original)', fontsize=12)
axes[0].set_ylabel('Frequency', fontsize=12)
axes[0].set_title('Total Tokens Usage Ratio Distribution', fontsize=14)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 右图: Reasoning占比变化
original_reasoning_pct = []
with_role_reasoning_pct = []
for item in data:
    orig = item['original(without_role)']
    wr = item['with_role']
    if orig['total_tokens'] > 0:
        original_reasoning_pct.append(orig.get('reasoning_tokens', 0) / orig['total_tokens'] * 100)
    if wr['total_tokens'] > 0:
        with_role_reasoning_pct.append(wr.get('reasoning_tokens', 0) / wr['total_tokens'] * 100)

axes[1].boxplot([original_reasoning_pct, with_role_reasoning_pct],
                tick_labels=['Original', 'With Role'], patch_artist=True)
for patch in axes[1].patches:
    patch.set_facecolor('lightblue')
    patch.set_alpha(0.7)
axes[1].set_ylabel('Reasoning Tokens Percentage (%)', fontsize=12)
axes[1].set_title('Reasoning Tokens Proportion Comparison', fontsize=14)
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '07_token_efficiency_analysis.png'), dpi=300, bbox_inches='tight')
plt.close()

# 生成分析报告
report_path = os.path.join(output_dir, 'analysis_report.txt')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write("=" * 60 + "\n")
    f.write("JSON数据分析报告\n")
    f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write("=" * 60 + "\n\n")

    f.write("1. 基本统计信息\n")
    f.write("-" * 60 + "\n")
    f.write(f"样本总数: {len(data)}\n\n")

    f.write("2. 比率平均值\n")
    f.write("-" * 60 + "\n")
    f.write(f"Reasoning Ratio 平均值: {avg_reasoning_ratio:.4f}\n")
    f.write(f"Output Ratio 平均值: {avg_output_ratio:.4f}\n")
    f.write(f"Completion Ratio 平均值: {avg_completion_ratio:.4f}\n\n")

    f.write("3. 比率标准差\n")
    f.write("-" * 60 + "\n")
    f.write(f"Reasoning Ratio 标准差: {np.std(reasoning_ratios):.4f}\n")
    f.write(f"Output Ratio 标准差: {np.std(output_ratios):.4f}\n")
    f.write(f"Completion Ratio 标准差: {np.std(completion_ratios):.4f}\n\n")

    f.write("4. Token统计\n")
    f.write("-" * 60 + "\n")
    f.write(f"Original Output Tokens:\n")
    f.write(f"  均值: {np.mean(original_output_tokens):.2f}\n")
    f.write(f"  中位数: {np.median(original_output_tokens):.2f}\n")
    f.write(f"  最小值: {np.min(original_output_tokens):.0f}\n")
    f.write(f"  最大值: {np.max(original_output_tokens):.0f}\n\n")

    f.write(f"With Role Output Tokens:\n")
    f.write(f"  均值: {np.mean(with_role_output_tokens):.2f}\n")
    f.write(f"  中位数: {np.median(with_role_output_tokens):.2f}\n")
    f.write(f"  最小值: {np.min(with_role_output_tokens):.0f}\n")
    f.write(f"  最大值: {np.max(with_role_output_tokens):.0f}\n\n")

    f.write(f"Output Tokens 增长倍数: {np.mean(with_role_output_tokens) / np.mean(original_output_tokens):.2f}x\n\n")

    f.write(f"Original Reasoning Tokens:\n")
    f.write(f"  均值: {np.mean(original_reasoning_tokens):.2f}\n")
    f.write(f"  中位数: {np.median(original_reasoning_tokens):.2f}\n")
    f.write(f"  最小值: {np.min(original_reasoning_tokens):.0f}\n")
    f.write(f"  最大值: {np.max(original_reasoning_tokens):.0f}\n\n")

    f.write(f"With Role Reasoning Tokens:\n")
    f.write(f"  均值: {np.mean(with_role_reasoning_tokens):.2f}\n")
    f.write(f"  中位数: {np.median(with_role_reasoning_tokens):.2f}\n")
    f.write(f"  最小值: {np.min(with_role_reasoning_tokens):.0f}\n")
    f.write(f"  最大值: {np.max(with_role_reasoning_tokens):.0f}\n\n")

    f.write(f"Reasoning Tokens 增长倍数: {np.mean(with_role_reasoning_tokens) / np.mean(original_reasoning_tokens):.2f}x\n\n")

    f.write(f"Original Completion Tokens:\n")
    f.write(f"  均值: {np.mean(original_completion_tokens_array):.2f}\n")
    f.write(f"  中位数: {np.median(original_completion_tokens_array):.2f}\n")
    f.write(f"  最小值: {np.min(original_completion_tokens_array):.0f}\n")
    f.write(f"  最大值: {np.max(original_completion_tokens_array):.0f}\n\n")

    f.write(f"With Role Completion Tokens:\n")
    f.write(f"  均值: {np.mean(with_role_completion_tokens_array):.2f}\n")
    f.write(f"  中位数: {np.median(with_role_completion_tokens_array):.2f}\n")
    f.write(f"  最小值: {np.min(with_role_completion_tokens_array):.0f}\n")
    f.write(f"  最大值: {np.max(with_role_completion_tokens_array):.0f}\n\n")

    f.write(f"Completion Tokens 增长倍数: {np.mean(with_role_completion_tokens_array) / np.mean(original_completion_tokens_array):.2f}x\n\n")


    f.write("5. 生成的图表\n")
    f.write("-" * 60 + "\n")
    f.write("01_ratio_distributions.png - 三个比率的分布直方图\n")
    f.write("02_ratio_boxplot.png - 三个比率的箱线图对比\n")
    f.write("03_output_tokens_comparison.png - Original vs With Role Output Tokens对比\n")
    f.write("04_output_ratio_trend.png - Output Ratio随问题索引的变化趋势\n")
    f.write("05_scatter_original_vs_withrole.png - Original与With Role Output Tokens相关性散点图\n")
    f.write("06_correlation_heatmap.png - 三个比率的相关性热力图\n")
    f.write("07_token_efficiency_analysis.png - Token使用效率分析\n\n")

    f.write("6. 关键发现\n")
    f.write("-" * 60 + "\n")
    if avg_output_ratio > 1:
        f.write(f"- With Role模式的output tokens是Original的{avg_output_ratio:.2f}倍，说明角色模拟显著增加了输出长度\n")
    else:
        f.write(f"- With Role模式的output tokens是Original的{avg_output_ratio:.2f}倍\n")

    corr_ro = np.corrcoef(reasoning_ratios, output_ratios)[0, 1]
    f.write(f"- Reasoning Ratio与Output Ratio的相关系数: {corr_ro:.4f}\n")

    corr_rc = np.corrcoef(reasoning_ratios, completion_ratios)[0, 1]
    f.write(f"- Reasoning Ratio与Completion Ratio的相关系数: {corr_rc:.4f}\n")

    corr_oc = np.corrcoef(output_ratios, completion_ratios)[0, 1]
    f.write(f"- Output Ratio与Completion Ratio的相关系数: {corr_oc:.4f}\n")

print(f"\n✓ 分析完成！结果已保存到: {output_dir}")
print(f"✓ 共生成 7 张图表和 1 份分析报告")
