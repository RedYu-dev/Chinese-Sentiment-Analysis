"""
统一评测入口 —— 对四种方法运行完整评测

功能:
  1. 加载数据
  2. 加载/训练四种模型
  3. 统一在测试集上预测
  4. 计算所有指标
  5. 绘制混淆矩阵、对比图
  6. 错误案例分析
  7. 汇总保存

运行:
    python -m src.evaluation.evaluate
"""

import os
import sys
import json
import time
from typing import Dict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 中文字体
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from src.utils.config import load_config, get_project_root
from src.utils.seed import set_seed
from src.utils.logger import get_logger
from src.data.preprocess import load_processed
from src.models.lexicon import LexiconClassifier
from src.models.svm import SVMMulticlass
from src.evaluation.metrics import compute_metrics, compute_inference_time
from src.evaluation.confusion_matrix import plot_all_confusion_matrices
from src.evaluation.error_analysis import analyze_errors, print_error_report, save_error_report

logger = get_logger(__name__)


# ----------------------------------------------------------------
# 深度学习模型加载器（用于测量推理延迟，统一在 CPU 上评测）
# ----------------------------------------------------------------

def _build_textcnn_predictor(project_root: str, cfg: Dict):
    """加载 TextCNN 最佳模型，返回批量预测函数（CPU 推理）"""
    import torch
    from src.models.textcnn import TextCNN
    from src.data.dataset import TextDataset, PAD_TOKEN

    ckpt_path = os.path.join(project_root, cfg["model"]["save_dir"], "textcnn", "best_model.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tcfg = ckpt["config"]

    model = TextCNN(
        vocab_size=len(ckpt["vocab"]),
        num_classes=2,
        embedding_dim=tcfg["embedding_dim"],
        filter_sizes=tcfg["filter_sizes"],
        num_filters=tcfg["num_filters"],
        dropout=tcfg["dropout"],
        padding_idx=ckpt["vocab"][PAD_TOKEN],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    def predict(texts):
        ds = TextDataset(texts, [0] * len(texts), ckpt["vocab"], max_length=tcfg["max_length"])
        with torch.no_grad():
            logits = model(ds.input_ids)
        return logits.argmax(dim=-1).tolist()

    return predict


def _build_bert_predictor(project_root: str, cfg: Dict):
    """加载微调后的 BERT 模型，返回批量预测函数（CPU 推理）"""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    model_dir = os.path.join(project_root, cfg["model"]["save_dir"], "bert")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    max_len = cfg["bert"]["max_length"]

    def predict(texts):
        enc = tokenizer(texts, max_length=max_len, truncation=True,
                        padding=True, return_tensors="pt")
        with torch.no_grad():
            logits = model(**enc).logits
        return logits.argmax(dim=-1).tolist()

    return predict


def evaluate_all() -> Dict:
    """
    对所有已实现的方法运行评测

    Returns:
        {"metrics": DataFrame, "errors": dict}
    """
    cfg = load_config()
    set_seed(cfg["seed"])
    project_root = get_project_root()

    exp_cfg = cfg["experiment"]
    pred_dir = os.path.join(project_root, exp_cfg["predictions_dir"])
    fig_dir = os.path.join(project_root, exp_cfg["figures_dir"])
    result_dir = os.path.join(project_root, exp_cfg["results_dir"])
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    # ---------- 加载数据 ----------
    logger.info("=" * 60)
    logger.info("统一评测开始")
    logger.info("=" * 60)

    data = load_processed()
    train_texts = data["train"]["text"].tolist()
    train_labels = data["train"]["label"].tolist()
    dev_texts = data["dev"]["text"].tolist()
    dev_labels = data["dev"]["label"].tolist()
    test_texts = data["test"]["text"].tolist()
    test_labels = data["test"]["label"].tolist()

    all_predictions = {}  # {model_name: {"true": ..., "pred": ...}}
    all_metrics = {}      # {model_name: metrics_dict}
    all_times = {}        # {model_name: ms_per_sample}

    # ---------- 方法 1: 情感词典 ----------
    logger.info("\n" + "-" * 40)
    logger.info("方法 1: 情感词典 + 规则")
    logger.info("-" * 40)

    clf = LexiconClassifier()
    # 在验证集上调整阈值
    clf.tune_threshold(dev_texts, dev_labels)

    preds_lexicon = clf.predict_batch(test_texts).tolist()
    metrics_lexicon = compute_metrics(test_labels, preds_lexicon, verbose=True)
    time_lexicon = compute_inference_time(lambda t: clf.predict_batch(t), test_texts)

    all_predictions["情感词典"] = {"true": test_labels, "pred": preds_lexicon}
    all_metrics["情感词典"] = metrics_lexicon
    all_times["情感词典"] = time_lexicon

    # 保存预测
    pd.DataFrame({
        "text": test_texts,
        "true_label": test_labels,
        "pred_label": preds_lexicon,
    }).to_csv(os.path.join(pred_dir, "lexicon_predictions.csv"), index=False, encoding="utf-8-sig")

    # ---------- 方法 2: TF-IDF + SVM ----------
    logger.info("\n" + "-" * 40)
    logger.info("方法 2: TF-IDF + SVM")
    logger.info("-" * 40)

    svm_model_path = os.path.join(project_root, cfg["model"]["save_dir"], "svm", "model.pkl")
    svm = SVMMulticlass(random_state=cfg["seed"])
    if os.path.exists(svm_model_path):
        logger.info(f"[SVM] 加载已保存模型: {svm_model_path}")
        svm.load(svm_model_path)
    else:
        svm.fit(train_texts, train_labels, dev_texts, dev_labels)
        svm.save(svm_model_path)
    preds_svm = svm.predict(test_texts).tolist()
    metrics_svm = compute_metrics(test_labels, preds_svm, verbose=True)
    time_svm = compute_inference_time(lambda t: svm.predict(t), test_texts)

    all_predictions["TF-IDF+SVM"] = {"true": test_labels, "pred": preds_svm}
    all_metrics["TF-IDF+SVM"] = metrics_svm
    all_times["TF-IDF+SVM"] = time_svm

    pd.DataFrame({
        "text": test_texts,
        "true_label": test_labels,
        "pred_label": preds_svm,
    }).to_csv(os.path.join(pred_dir, "svm_predictions.csv"), index=False, encoding="utf-8-sig")

    # ---------- 方法 3: TextCNN ----------
    logger.info("\n" + "-" * 40)
    logger.info("方法 3: TextCNN")
    logger.info("-" * 40)

    try:
        # 尝试读取训练好的预测结果
        textcnn_pred_path = os.path.join(pred_dir, "textcnn_predictions.csv")
        if os.path.exists(textcnn_pred_path):
            df = pd.read_csv(textcnn_pred_path)
            preds_textcnn = df["pred_label"].tolist()
            metrics_textcnn = compute_metrics(test_labels, preds_textcnn, verbose=True)
            all_predictions["TextCNN"] = {"true": test_labels, "pred": preds_textcnn}
            all_metrics["TextCNN"] = metrics_textcnn
            try:
                textcnn_predictor = _build_textcnn_predictor(project_root, cfg)
                all_times["TextCNN"] = compute_inference_time(textcnn_predictor, test_texts)
                logger.info(f"[TextCNN] 推理延迟: {all_times['TextCNN']:.3f} ms/条")
            except Exception as e:
                logger.warning(f"TextCNN 推理延迟测量失败: {e}")
        else:
            logger.warning("TextCNN 预测文件不存在，请先运行 train_textcnn.py")
    except Exception as e:
        logger.warning(f"TextCNN 加载失败: {e}")

    # ---------- 方法 4: BERT ----------
    logger.info("\n" + "-" * 40)
    logger.info("方法 4: BERT 微调")
    logger.info("-" * 40)

    try:
        bert_pred_path = os.path.join(pred_dir, "bert_predictions.csv")
        if os.path.exists(bert_pred_path):
            df = pd.read_csv(bert_pred_path)
            preds_bert = df["pred_label"].tolist()
            metrics_bert = compute_metrics(test_labels, preds_bert, verbose=True)
            all_predictions["BERT"] = {"true": test_labels, "pred": preds_bert}
            all_metrics["BERT"] = metrics_bert
            try:
                bert_predictor = _build_bert_predictor(project_root, cfg)
                all_times["BERT"] = compute_inference_time(bert_predictor, test_texts)
                logger.info(f"[BERT] 推理延迟: {all_times['BERT']:.3f} ms/条")
            except Exception as e:
                logger.warning(f"BERT 推理延迟测量失败: {e}")
        else:
            logger.warning("BERT 预测文件不存在，请先运行 train_bert.py")
    except Exception as e:
        logger.warning(f"BERT 加载失败: {e}")

    # ---------- 汇总结果 ----------
    logger.info("\n" + "=" * 60)
    logger.info("汇总对比")
    logger.info("=" * 60)

    rows = []
    for name, m in all_metrics.items():
        rows.append({
            "方法": name,
            "Accuracy": m["accuracy"],
            "Macro-F1": m["macro_f1"],
            "Precision(正)": m["precision"]["positive"],
            "Recall(正)": m["recall"]["positive"],
            "F1(正)": m["f1"]["positive"],
            "F1(负)": m["f1"]["negative"],
            "推理延迟(ms/条)": all_times.get(name, None),
        })

    metrics_df = pd.DataFrame(rows)
    metrics_df = metrics_df.sort_values("Macro-F1", ascending=False).reset_index(drop=True)

    print("\n" + metrics_df.to_string(index=False))

    # 保存 CSV
    metrics_csv_path = os.path.join(result_dir, "metrics_summary.csv")
    metrics_df.to_csv(metrics_csv_path, index=False, encoding="utf-8-sig")
    logger.info(f"\n指标汇总已保存: {metrics_csv_path}")

    # ---------- 绘制对比图 ----------
    logger.info("\n绘制对比图...")

    # Accuracy / Macro-F1 柱状图
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(metrics_df))
    width = 0.35
    ax.bar(x - width/2, metrics_df["Accuracy"], width, label="Accuracy", color="steelblue")
    ax.bar(x + width/2, metrics_df["Macro-F1"], width, label="Macro-F1", color="coral")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df["方法"], fontsize=11)
    ax.set_ylabel("分数")
    ax.set_title("四种方法 Accuracy / Macro-F1 对比")
    ax.legend()
    ax.set_ylim(0.5, 1.0)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "accuracy_macro_f1_comparison.png"), dpi=150)
    plt.close()

    # 混淆矩阵
    if len(all_predictions) >= 2:
        plot_all_confusion_matrices(all_predictions, fig_dir)

    # ---------- 错误分析 ----------
    logger.info("\n错误分析...")
    error_reports = {}
    for name, data in all_predictions.items():
        report = analyze_errors(test_texts, data["true"], data["pred"])
        error_reports[name] = report
        print_error_report(report, name)
        save_error_report(report, pred_dir, name)

    # ---------- 保存完整 JSON ----------
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "ChnSentiCorp (processed)",
        "test_size": len(test_texts),
        "metrics": {name: {
            k: v for k, v in m.items() if k not in ("precision", "recall", "f1")
        } for name, m in all_metrics.items()},
        "inference_time_ms_per_sample": all_times,
        "error_summary": {
            name: {
                "error_count": r["error_count"],
                "error_rate": r["error_rate"],
                "by_type_counts": {t: s["count"] for t, s in r["by_type"].items()},
            }
            for name, r in error_reports.items()
        },
    }
    with open(os.path.join(result_dir, "all_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("\n" + "=" * 60)
    logger.info("统一评测完成！所有结果已保存。")
    logger.info(f"  指标汇总: {metrics_csv_path}")
    logger.info(f"  完整结果: {os.path.join(result_dir, 'all_results.json')}")
    logger.info(f"  对比图表: {fig_dir}/")
    logger.info(f"  预测结果: {pred_dir}/")
    logger.info("=" * 60)

    return {
        "metrics_df": metrics_df,
        "all_predictions": all_predictions,
        "all_metrics": all_metrics,
        "error_reports": error_reports,
    }


if __name__ == "__main__":
    evaluate_all()
