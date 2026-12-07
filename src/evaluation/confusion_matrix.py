"""
混淆矩阵绘制

用法:
    from src.evaluation.confusion_matrix import plot_confusion_matrix
    plot_confusion_matrix(y_true, y_pred, model_name="SVM", save_path="confusion.png")
"""

import os
from typing import List, Optional, Union

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


# 设置中文字体
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_confusion_matrix(
    y_true: Union[List, np.ndarray],
    y_pred: Union[List, np.ndarray],
    model_name: str = "",
    save_path: Optional[str] = None,
    normalize: bool = True,
    figsize: tuple = (5, 4),
) -> np.ndarray:
    """
    绘制混淆矩阵热力图

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        model_name: 模型名称（用于标题）
        save_path: 图片保存路径，None 则不保存
        normalize: 是否归一化（显示百分比）
        figsize: 图片尺寸

    Returns:
        confusion matrix 数组
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    if normalize:
        cm_display = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm_display = np.nan_to_num(cm_display)
        fmt = ".2%"
    else:
        cm_display = cm
        fmt = "d"

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=["负面(0)", "正面(1)"],
        yticklabels=["负面(0)", "正面(1)"],
        ax=ax,
        cbar=normalize,
    )
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    title = f"混淆矩阵: {model_name}" if model_name else "混淆矩阵"
    ax.set_title(title)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Confusion Matrix] 已保存: {save_path}")

    plt.close()
    return cm


def plot_all_confusion_matrices(
    all_preds: dict,
    fig_dir: str,
) -> None:
    """
    批量绘制所有模型的混淆矩阵并拼成一张大图

    Args:
        all_preds: {model_name: {"true": [...], "pred": [...]}}
        fig_dir: 图片保存目录
    """
    os.makedirs(fig_dir, exist_ok=True)

    # 1. 分别保存每个模型
    for name, data in all_preds.items():
        plot_confusion_matrix(
            data["true"], data["pred"],
            model_name=name,
            save_path=os.path.join(fig_dir, f"confusion_matrix_{name}.png"),
        )

    # 2. 拼成对比图
    n = len(all_preds)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (name, data) in zip(axes, all_preds.items()):
        cm = confusion_matrix(data["true"], data["pred"], labels=[0, 1])
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm)

        sns.heatmap(
            cm_norm,
            annot=True, fmt=".2%", cmap="Blues",
            xticklabels=["负面", "正面"], yticklabels=["负面", "正面"],
            ax=ax, cbar=False,
        )
        ax.set_title(name)
        ax.set_xlabel("预测")
        ax.set_ylabel("真实")

    fig.suptitle("四种模型混淆矩阵对比", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "confusion_matrix_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Confusion Matrix] 对比图已保存")


if __name__ == "__main__":
    y_true = [1, 1, 0, 0, 1, 0, 1, 1, 0, 0]
    y_pred = [1, 0, 0, 0, 1, 0, 1, 1, 0, 1]
    plot_confusion_matrix(y_true, y_pred, model_name="Test")
