"""
评价指标计算 —— Accuracy, Precision, Recall, F1, Macro-F1

用法:
    from src.evaluation.metrics import compute_metrics
    result = compute_metrics(y_true, y_pred)
    print(result)
"""

from typing import Dict, List, Union

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)


def compute_metrics(
    y_true: Union[List, np.ndarray],
    y_pred: Union[List, np.ndarray],
    verbose: bool = True,
) -> Dict[str, float]:
    """
    计算完整的分类评价指标

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        verbose: 是否打印分类报告

    Returns:
        dict: 包含所有指标
            {
                "accuracy": ...,
                "precision": {"negative": ..., "positive": ...},
                "recall": {"negative": ..., "positive": ...},
                "f1": {"negative": ..., "positive": ...},
                "macro_f1": ...,
                "macro_precision": ...,
                "macro_recall": ...,
            }
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": dict(zip(["negative", "positive"], precision_score(y_true, y_pred, average=None).tolist())),
        "recall": dict(zip(["negative", "positive"], recall_score(y_true, y_pred, average=None).tolist())),
        "f1": dict(zip(["negative", "positive"], f1_score(y_true, y_pred, average=None).tolist())),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro")),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro")),
    }

    if verbose:
        print(classification_report(y_true, y_pred, target_names=["负面", "正面"], digits=4))

    return result


def compute_inference_time(model_fn, texts: List[str], warmup: int = 10, repeats: int = 3) -> float:
    """
    测量模型推理延迟（每条样本的平均毫秒数）

    为降低系统负载抖动的影响，完整推理重复 repeats 次后取中位数。

    Args:
        model_fn: 模型预测函数，接收 List[str] 返回预测
        texts: 测试文本列表
        warmup: 预热次数
        repeats: 重复测量次数（取中位数）

    Returns:
        每条样本平均推理时间（ms）
    """
    import statistics
    import time

    # 预热
    for _ in range(warmup):
        model_fn(texts[:1])

    # 正式计时：重复多次取中位数
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        model_fn(texts)
        samples.append((time.perf_counter() - start) * 1000 / len(texts))

    return float(statistics.median(samples))


# ================================================================
# 快速测试
# ================================================================
if __name__ == "__main__":
    y_true = [1, 1, 0, 0, 1, 0, 1, 1, 0, 0]
    y_pred = [1, 0, 0, 0, 1, 0, 1, 1, 0, 1]

    result = compute_metrics(y_true, y_pred, verbose=True)
    print(f"\nAccuracy:   {result['accuracy']:.4f}")
    print(f"Macro-F1:   {result['macro_f1']:.4f}")
