"""
错误案例分析 —— 按错误类型自动分类

PDF 要求分析三类典型错误:
  1. 否定词 (negation) ："不是不好用"、"不失望"
  2. 转折句 (conjunctive)："画面不错，但是音质一般"
  3. 隐含情感 (implicit)："这个价格对得起这个性能"、"还要啥自行车"

用法:
    from src.evaluation.error_analysis import analyze_errors, save_error_report
    report = analyze_errors(texts, true_labels, pred_labels)
    save_error_report(report, "error_report.csv")
"""

import os
import re
from typing import Dict, List

import pandas as pd
from collections import defaultdict

from src.utils.logger import get_logger

logger = get_logger(__name__)


# 错误类型关键词
NEGATION_PATTERNS = ["不", "没", "没有", "不是", "未", "并非", "不太"]
CONJUNCTIVE_PATTERNS = ["但是", "但", "可是", "不过", "然而", "只是", "却", "虽然", "尽管", "反而"]
IMPLICIT_PATTERNS = [
    "对得起", "对得起", "要啥自行车", "没让我失望", "超出预期",
    "一如既往", "还行", "勉强", "凑合", "一般般",
    "性价比", "值不值", "物超所值", "不贵", "划算",
    "坑", "坑爹", "上当", "被坑",
]


def classify_error_type(text: str, true_label: int, pred_label: int) -> str:
    """
    判断一条错误样本属于哪种错误类型

    Returns:
        "negation" / "conjunctive" / "implicit" / "other"
    """
    if true_label == pred_label:
        return "correct"

    # 1. 先检查转折词
    for p in CONJUNCTIVE_PATTERNS:
        if p in text:
            return "conjunctive"

    # 2. 再检查否定词（检查是否存在双重否定等复杂情况）
    neg_count = sum(text.count(p) for p in NEGATION_PATTERNS)
    if neg_count >= 2:
        return "negation"
    elif neg_count == 1:
        # 检查这个否定词附近是否有情感词
        for p in NEGATION_PATTERNS:
            idx = text.find(p)
            if idx >= 0 and idx + len(p) < len(text):
                after = text[idx:idx+8]  # 看否定词后面几个字
                if any(w in after for w in ["好", "差", "满意", "喜欢", "失望", "推荐"]):
                    return "negation"

    # 3. 检查隐含情感关键词
    for p in IMPLICIT_PATTERNS:
        if p in text:
            return "implicit"

    # 4. 根据文本长度判断：短文本更可能是隐含情感
    if len(text) <= 20:
        return "implicit"

    return "other"


def analyze_errors(
    texts: List[str],
    true_labels: List[int],
    pred_labels: List[int],
) -> Dict:
    """
    分析所有错误样本

    Args:
        texts: 测试集文本
        true_labels: 真实标签
        pred_labels: 模型预测标签

    Returns:
        {
            "error_count": int,
            "error_rate": float,
            "by_type": {type: [样本列表]},
            "error_df": DataFrame (text, true, pred, error_type),
        }
    """
    assert len(texts) == len(true_labels) == len(pred_labels)

    errors = []
    by_type = defaultdict(list)

    for text, true, pred in zip(texts, true_labels, pred_labels):
        if true != pred:
            err_type = classify_error_type(text, true, pred)
            errors.append({
                "text": text,
                "true_label": true,
                "pred_label": pred,
                "error_type": err_type,
            })
            by_type[err_type].append({
                "text": text,
                "true_label": true,
                "pred_label": pred,
            })

    n_total = len(texts)
    n_error = len(errors)

    error_df = pd.DataFrame(errors)

    # 统计每种类型的数量和占比
    type_stats = {}
    for etype in ["negation", "conjunctive", "implicit", "other"]:
        count = len(by_type[etype])
        type_stats[etype] = {
            "count": count,
            "ratio_in_errors": count / n_error if n_error > 0 else 0,
            "ratio_in_all": count / n_total if n_total > 0 else 0,
            "examples": by_type[etype][:5],  # 每种保留前 5 个示例
        }

    return {
        "total": n_total,
        "error_count": n_error,
        "error_rate": n_error / n_total if n_total > 0 else 0,
        "by_type": type_stats,
        "error_df": error_df,
    }


def print_error_report(report: Dict, model_name: str = "") -> None:
    """打印可读的错误分析报告"""
    name = f"[{model_name}] " if model_name else ""
    print(f"\n{name}错误分析报告")
    print("=" * 50)
    print(f"总样本数: {report['total']}, 错误数: {report['error_count']}, 错误率: {report['error_rate']:.2%}")
    print()

    type_names = {
        "negation": "否定词相关",
        "conjunctive": "转折句相关",
        "implicit": "隐含情感",
        "other": "其他",
    }

    for etype, stats in report["by_type"].items():
        if stats["count"] > 0:
            print(f"\n▶ {type_names.get(etype, etype)}: {stats['count']} 个 (占错误样本 {stats['ratio_in_errors']:.1%})")
            for ex in stats["examples"][:3]:
                sentiment_true = "正" if ex["true_label"] == 1 else "负"
                sentiment_pred = "正" if ex["pred_label"] == 1 else "负"
                print(f"   真实={sentiment_true}  预测={sentiment_pred}  文本: {ex['text'][:60]}")


def save_error_report(report: Dict, save_dir: str, model_name: str) -> None:
    """保存错误分析结果"""
    os.makedirs(save_dir, exist_ok=True)

    # 保存错误样本 CSV
    if not report["error_df"].empty:
        csv_path = os.path.join(save_dir, f"errors_{model_name}.csv")
        report["error_df"].to_csv(csv_path, index=False, encoding="utf-8-sig")
        logger.info(f"[Error Analysis] 错误样本已保存: {csv_path}")

    # 保存统计 JSON
    stats_path = os.path.join(save_dir, f"error_stats_{model_name}.json")
    import json
    # 转换 numpy 类型，只保留可序列化的数据
    serializable = {
        "total": report["total"],
        "error_count": report["error_count"],
        "error_rate": report["error_rate"],
        "by_type": {
            etype: {
                "count": stats["count"],
                "ratio_in_errors": stats["ratio_in_errors"],
                "ratio_in_all": stats["ratio_in_all"],
            }
            for etype, stats in report["by_type"].items()
        },
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)


# ================================================================
# 快速测试
# ================================================================
if __name__ == "__main__":
    texts = [
        "这个手机不是不能用，但也不好用",
        "画面还行，但是音质一般，性价比不高",
        "这个价格对得起这个性能",
        "非常好，很满意",
        "电池太差了，续航不行",
    ]
    true_labels = [0, 0, 1, 1, 0]
    pred_labels = [1, 1, 0, 1, 0]

    report = analyze_errors(texts, true_labels, pred_labels)
    print_error_report(report, "Test")
