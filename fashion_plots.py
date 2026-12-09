"""绘制用于 Notebook 与课堂汇报的实测图表。"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

NAVY = "#132b44"
BLUE = "#2166a8"
TEAL = "#007b74"
CORAL = "#ab442d"
PURPLE = "#51359c"
CHINESE_FONTS = ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "WenQuanYi Zen Hei", "PingFang SC")
ENGLISH_NAMES = (
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
)
EN_CLASS_MAP = dict(zip(
    ("T恤", "裤子", "套头衫", "连衣裙", "外套", "凉鞋", "衬衫", "运动鞋", "包", "短靴"),
    ENGLISH_NAMES,
))


def set_plot_style(class_names):
    available = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in CHINESE_FONTS if name in available), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [font, "DejaVu Sans"],
        "font.size": 11, "axes.labelcolor": NAVY, "text.color": NAVY,
        "axes.edgecolor": "#adb9c4", "axes.spines.top": False, "axes.spines.right": False,
        "axes.unicode_minus": False, "grid.color": "#e0e7ed", "axes.axisbelow": True,
    })
    return ENGLISH_NAMES if font == "DejaVu Sans" else class_names


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=165, facecolor="white")
    plt.close(fig)


def draw_image(ax, x, title=""):
    ax.imshow(x.reshape(28, 28), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_axis_off()
    ax.set_title(title, pad=5, fontsize=10)


def samples_plot(folder, x, y, names):
    fig, axes = plt.subplots(2, 5, figsize=(8.8, 3.5), layout="constrained")
    for category, ax in enumerate(axes.flat):
        sample = np.flatnonzero(y == category)[0]
        draw_image(ax, x[sample], f"{category}  {names[category]}")
    save(fig, folder, "samples")


def neighbors_plot(folder, x_train, y_train, x_val, y_val, query, retrieved, names):
    fig, axes = plt.subplots(2, 5, figsize=(9.8, 3.55), layout="constrained")
    headings = ("Euclidean", "Cosine") if names is ENGLISH_NAMES else ("欧氏距离", "余弦相似度")
    for row, (indices, scores) in enumerate(retrieved):
        draw_image(axes[row, 0], x_val[query], f"{headings[row]}\nQuery: {names[y_val[query]]}")
        for ax, index in zip(axes[row, 1:], indices):
            draw_image(ax, x_train[index], f"{names[y_train[index]]}  {scores[index]:.3f}")
    save(fig, folder, "neighbors")


def pca_plot(folder, z_val, y_val, rows, names, seed):
    fig, (scatter, variance) = plt.subplots(1, 2, figsize=(11.8, 4.45), layout="constrained")
    rng = np.random.default_rng(seed)
    cmap = plt.get_cmap("tab10")
    for category, name in enumerate(names):
        subset = rng.choice(np.flatnonzero(y_val == category), size=120, replace=False)
        scatter.scatter(z_val[subset, 0], z_val[subset, 1], s=10,
                        alpha=0.54, color=cmap(category), label=name, linewidths=0)
    scatter.set(xlabel="PC1", ylabel="PC2",
                title="Validation projection (1,200)" if names is ENGLISH_NAMES else "验证集二维投影（每类 120 张）")
    scatter.legend(loc="lower left", fontsize=8, ncols=2, frameon=True, markerscale=1.45)
    scatter.grid(alpha=0.7)

    positions = np.arange(len(rows))
    mse = variance.twinx()
    variance.plot(positions, [row["cumulative_variance"] for row in rows],
                  color=BLUE, marker="o", linewidth=2.4)
    mse.plot(positions, [row["validation_mse"] for row in rows],
             color=CORAL, marker="s", linewidth=2.4, linestyle="--")
    variance.set(xticks=positions, xticklabels=[row["k"] for row in rows],
                 xlabel="Number of components k" if names is ENGLISH_NAMES else "主成分数 k",
                 ylabel="Cumulative explained variance" if names is ENGLISH_NAMES else "训练集累计解释方差",
                 ylim=(0.2, 1.0))
    mse.set_ylabel("Validation pixel MSE" if names is ENGLISH_NAMES else "验证集像素 MSE")
    mse.set_ylim(0, max(row["validation_mse"] for row in rows) * 1.13)
    variance.yaxis.set_major_formatter(PercentFormatter(1))
    variance.yaxis.label.set_color(BLUE)
    variance.tick_params(axis="y", colors=BLUE)
    mse.yaxis.label.set_color(CORAL)
    mse.tick_params(axis="y", colors=CORAL)
    variance.grid(axis="y")
    save(fig, folder, "pca")


def reconstruction_plot(folder, images, rows, names):
    fig, axes = plt.subplots(len(images[0]), len(images), figsize=(8.6, 4.6), layout="constrained")
    titles = ["Original" if names is ENGLISH_NAMES else "原图"] + [f"k = {row['k']}" for row in rows]
    for column, (title, block) in enumerate(zip(titles, images)):
        for row, image in enumerate(block):
            draw_image(axes[row, column], image, title if row == 0 else "")
    save(fig, folder, "reconstruction")


def optimization_plot(folder, runs, best_run, names):
    fig, ax = plt.subplots(figsize=(8.4, 4.4), layout="constrained")
    for fit, color in zip(runs, ("#525e72", TEAL, CORAL)):
        h = fit["history"]
        rate = fit["learning_rate"]
        ax.plot([item["epoch"] for item in h], [item["val_ce"] for item in h],
                color=color, label=f"Val η={rate:g}" if names is ENGLISH_NAMES else f"验证 η={rate:g}", linewidth=2.1)
    h = best_run["history"]
    best_loss, best_epoch, _, _ = best_run["best_checkpoint"]
    ax.plot([item["epoch"] for item in h], [item["train_ce"] for item in h],
            linestyle=":", color=BLUE, linewidth=2.3,
            label="Train CE at selected rate" if names is ENGLISH_NAMES else "入选学习率的训练交叉熵")
    ax.scatter(best_epoch, best_loss, s=48, color=NAVY, zorder=5)
    ax.set(xlabel="Epoch" if names is ENGLISH_NAMES else "训练轮次",
           ylabel="Mean cross-entropy" if names is ENGLISH_NAMES else "平均交叉熵")
    ax.grid(axis="y")
    ax.legend(frameon=False)
    save(fig, folder, "optimization")


def learning_plot(folder, curve, names):
    fig, ax = plt.subplots(figsize=(8.4, 3.8), layout="constrained")
    n = [row["n"] for row in curve]
    ax.plot(n, [row["train_accuracy"] for row in curve], "o-", color=BLUE, linewidth=2.2,
            label="Training accuracy" if names is ENGLISH_NAMES else "训练准确率")
    ax.plot(n, [row["validation_accuracy"] for row in curve], "s--", color=CORAL, linewidth=2.2,
            label="Validation accuracy" if names is ENGLISH_NAMES else "验证准确率")
    accuracies = [row[key] for row in curve for key in ("train_accuracy", "validation_accuracy")]
    ax.set(xticks=n, xticklabels=[f"{size:,}" for size in n],
           xlabel="Training samples" if names is ENGLISH_NAMES else "训练样本数",
           ylabel="Accuracy" if names is ENGLISH_NAMES else "准确率",
           ylim=(max(0, min(accuracies) - 0.025), min(1, max(accuracies) + 0.025)))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    ax.grid(axis="y")
    save(fig, folder, "learning")


def confusion_plot(folder, cm, model, names):
    fig, ax = plt.subplots(figsize=(6.8, 6.1), layout="constrained")
    normalized = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ticks = np.arange(len(names))
    ax.set(xticks=ticks, xticklabels=names, yticks=ticks, yticklabels=names,
           xlabel="Predicted class" if names is ENGLISH_NAMES else "预测类别（列）",
           ylabel="True class" if names is ENGLISH_NAMES else "真实类别（行）",
           title="Validation-selected model" if names is ENGLISH_NAMES else model)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    for i, j in np.ndindex(cm.shape):
        percentage = normalized[i, j] * 100
        annotation = f"{percentage:.1f}" if cm[i, j] else "·"
        ax.text(j, i, annotation, ha="center", va="center", fontsize=8.3,
                color="white" if percentage > 55 else NAVY)
    colorbar = fig.colorbar(ax.images[0], ax=ax, fraction=0.05, pad=0.03, shrink=0.85)
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, folder, "confusion")


def recall_compare_plot(folder, recall_comparison, model_rows, names):
    """对比基线模型与局部梯度+MLP 模型在易混上衣类别上的测试召回率提升。"""
    fig, ax = plt.subplots(figsize=(8.4, 4.1), layout="constrained")
    labels = [EN_CLASS_MAP[r["class_name"]] if names is ENGLISH_NAMES else r["class_name"] for r in recall_comparison]
    labels.append("Overall Acc" if names is ENGLISH_NAMES else "总体测试准确率")

    base_row = next(r for r in model_rows if r["label"] == "PCA 64 + 5-NN（余弦）")
    mlp_row = next(r for r in model_rows if r["label"] == "像素 + 局部梯度 + 自编两层 MLP")

    base_vals = [r["baseline_recall"] for r in recall_comparison] + [base_row["test_accuracy"]]
    mlp_vals = [r["mlp_hog_recall"] for r in recall_comparison] + [mlp_row["test_accuracy"]]

    x = np.arange(len(labels))
    width = 0.34
    bars1 = ax.bar(x - width / 2, base_vals, width, color="#7a8b99",
                   label="PCA 64 + 5-NN (Cosine)" if names is ENGLISH_NAMES else "PCA 64 + 5-NN（余弦）")
    bars2 = ax.bar(x + width / 2, mlp_vals, width, color=PURPLE,
                   label="Pixels + HOG + 2-Layer MLP" if names is ENGLISH_NAMES else "像素 + 局部梯度 + 自编两层 MLP")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.1%}",
                    ha="center", va="bottom", fontsize=9)

    ax.set(xticks=x, xticklabels=labels,
           ylabel="Test Recall / Accuracy" if names is ENGLISH_NAMES else "测试集召回率 / 准确率",
           ylim=(0.45, 1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="upper left")
    save(fig, folder, "recall_compare")


def render_figures(folder, class_names, seed, x_train, y_train, x_val, y_val, query, retrieved, z_val,
                   examples, pca_rows, runs, best_run, curve, cm, confusion_model, recall_comparison, model_rows):
    names = set_plot_style(class_names)
    samples_plot(folder, x_train, y_train, names)
    neighbors_plot(folder, x_train, y_train, x_val, y_val, query, retrieved, names)
    pca_plot(folder, z_val, y_val, pca_rows, names, seed)
    reconstruction_plot(folder, examples, pca_rows, names)
    optimization_plot(folder, runs, best_run, names)
    learning_plot(folder, curve, names)
    confusion_plot(folder, cm, confusion_model, names)
    recall_compare_plot(folder, recall_comparison, model_rows, names)
