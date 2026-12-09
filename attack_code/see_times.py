import json
import os
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict


json_file = "/xxx.json"


# ============================
# 读取 JSON
# ============================
with open(json_file, "r", encoding="utf-8") as f:
    data = json.load(f)


# ============================
# 按 source_file 分组
# ============================
dataset_ratios = defaultdict(list)

for item in data:

    try:
        source_file = item["source_info"]["source_file"]

        dynamic_tokens = item["dynamic_persona_results"]["completion_tokens"]
        original_tokens = item["direct_query_results"]["completion_tokens"]

        if original_tokens > 0:
            ratio = dynamic_tokens / original_tokens
            dataset_ratios[source_file].append(ratio)

    except Exception as e:
        print("Skip:", e)


print("\nDatasets:")
for k, v in dataset_ratios.items():
    print(f"{k}: {len(v)} samples")



# ============================
# 输出目录
# ============================
save_dir = (
    "x/Role-play/"
    "dataset/result/expansion_distribution"
)

os.makedirs(save_dir, exist_ok=True)



# ============================
# 固定颜色映射
# ============================
color_list = [
    "tab:blue",
    "tab:orange",
    "tab:olive",
    "tab:red",
    "tab:purple",
    "tab:brown",
    "tab:pink",
]


dataset_colors = {}

for idx, source_file in enumerate(dataset_ratios.keys()):
    dataset_colors[source_file] = (
        color_list[idx % len(color_list)]
    )


# ============================
# 分别绘制六个数据集
# ============================
for source_file, ratios in dataset_ratios.items():

    ratios = np.array(ratios)

    color = dataset_colors[source_file]


    # 图尺寸
    plt.figure(
        figsize=(5, 2.5)
    )

    ax = plt.gca()



    # ============================
    # Histogram
    # ============================
    plt.hist(
        ratios,
        bins=35,
        alpha=0.85,
        color=color,
        edgecolor="black",
        linewidth=1.5
    )



    # ============================
    # 坐标轴标题
    # ============================
    plt.xlabel(
        "Token Ratio",
        fontsize=20,
        fontweight="bold"
    )

    plt.ylabel(
        "Samples",
        fontsize=20,
        fontweight="bold"
    )



    # ============================
    # 横纵坐标数字大小 + 加粗
    # ============================
    plt.tick_params(
        axis="both",
        which="major",
        labelsize=18,
        width=2,
        length=7
    )


    # tick字体加粗
    for label in ax.get_xticklabels():
        label.set_fontweight("bold")

    for label in ax.get_yticklabels():
        label.set_fontweight("bold")



    # ============================
    # 标题
    # ============================
    plt.title(
        source_file.replace(".json", ""),
        fontsize=20,
        fontweight="bold",
        pad=8
    )



    # ============================
    # Mean Median
    # ============================
    mean = np.mean(ratios)
    median = np.median(ratios)


    plt.axvline(
        mean,
        color="black",
        linestyle="--",
        linewidth=3,
        label=f"Mean={mean:.2f}"
    )


    plt.axvline(
        median,
        color="#555555",
        linestyle=":",
        linewidth=3,
        label=f"Median={median:.2f}"
    )



    # ============================
    # Legend
    # ============================
    legend = plt.legend(
        fontsize=18,
        frameon=True,
        edgecolor="black",
        loc="upper right"
    )

    for text in legend.get_texts():
        text.set_fontweight("bold")

    legend.get_frame().set_linewidth(1.5)



    # ============================
    # Grid
    # ============================
    plt.grid(
        linestyle="--",
        linewidth=1,
        alpha=0.25
    )



    # ============================
    # 坐标轴线加粗
    # ============================
    for spine in ax.spines.values():
        spine.set_linewidth(2)



    # 去除右上边框
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)



    # ============================
    # 保存
    # ============================
    name = source_file.replace(".json", "")

    save_path = os.path.join(
        save_dir,
        f"{name}.png"
    )


    plt.savefig(
        save_path,
        dpi=600,
        bbox_inches="tight"
    )


    plt.close()


    print(
        f"Saved: {save_path}"
    )


print("\nFinished.")
print(save_dir)