"""
TextCNN 训练脚本

完整训练流程:
  1. 加载数据 → jieba 分词 → 构建词表 → 封装 Dataset/DataLoader
  2. 初始化 TextCNN 模型
  3. 训练循环: 前向 → 损失 → 反向传播 → 优化器更新 → 验证集评估
  4. 早停 (patience=3) + 最佳模型保存
  5. 测试集预测 + 训练曲线绘制

运行:
    python -m src.training.train_textcnn
"""

import os
import json
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score

from src.models.textcnn import TextCNN
from src.data.dataset import TextDataset, build_vocab, PAD_TOKEN, UNK_TOKEN
from src.data.preprocess import load_processed
from src.utils.config import load_config, get_project_root
from src.utils.seed import set_seed
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 中文字体（用于 matplotlib 绘图）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def train_textcnn() -> Dict:
    """
    完整训练流程

    Returns:
        {"best_acc": float, "best_f1": float, "model_path": str}
    """
    # ---------- 配置 ----------
    cfg = load_config()
    set_seed(cfg["seed"])

    tcfg = cfg["textcnn"]
    device = torch.device(cfg["device"] or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info(f"[TextCNN] 使用设备: {device}")

    project_root = get_project_root()

    # ---------- 1. 加载数据 ----------
    logger.info("[TextCNN] 加载数据...")
    data = load_processed()
    train_texts = data["train"]["text"].tolist()
    train_labels = data["train"]["label"].tolist()
    dev_texts = data["dev"]["text"].tolist()
    dev_labels = data["dev"]["label"].tolist()
    test_texts = data["test"]["text"].tolist()
    test_labels = data["test"]["label"].tolist()

    logger.info(f"  train: {len(train_texts)}, dev: {len(dev_texts)}, test: {len(test_texts)}")

    # ---------- 2. 构建词表 ----------
    logger.info("[TextCNN] 构建词表...")
    import jieba
    # 用训练集构建词表（避免数据泄漏！）
    train_tokenized = [list(jieba.cut(t)) for t in train_texts]
    vocab = build_vocab(
        train_tokenized,
        max_vocab_size=tcfg.get("vocab_size", 50000),
        min_freq=2,
    )

    # ---------- 3. 创建 Dataset ----------
    train_ds = TextDataset(train_texts, train_labels, vocab, max_length=tcfg["max_length"])
    dev_ds = TextDataset(dev_texts, dev_labels, vocab, max_length=tcfg["max_length"])
    test_ds = TextDataset(test_texts, test_labels, vocab, max_length=tcfg["max_length"])

    train_loader = DataLoader(train_ds, batch_size=tcfg["batch_size"], shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=tcfg["batch_size"], shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=tcfg["batch_size"], shuffle=False)

    # ---------- 4. 初始化模型 ----------
    model = TextCNN(
        vocab_size=len(vocab),
        num_classes=2,
        embedding_dim=tcfg["embedding_dim"],
        filter_sizes=tcfg["filter_sizes"],
        num_filters=tcfg["num_filters"],
        dropout=tcfg["dropout"],
        padding_idx=vocab[PAD_TOKEN],
    ).to(device)

    logger.info(f"[TextCNN] 模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 损失函数 + 优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=tcfg["learning_rate"])

    # ---------- 5. 训练循环 ----------
    num_epochs = tcfg["num_epochs"]
    patience = 3  # 早停耐心
    best_f1 = 0.0
    best_epoch = 0
    epochs_without_improve = 0

    # 训练历史（用于绘图）
    history = {
        "train_loss": [],
        "train_acc": [],
        "dev_loss": [],
        "dev_acc": [],
        "dev_f1": [],
    }

    model_save_dir = os.path.join(project_root, cfg["model"]["save_dir"], "textcnn")
    os.makedirs(model_save_dir, exist_ok=True)

    logger.info(f"[TextCNN] 开始训练, max_epochs={num_epochs}")

    for epoch in range(1, num_epochs + 1):
        # ---- 训练 ----
        model.train()
        train_losses = []
        train_preds = []
        train_true = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}", leave=False)
        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())
            train_preds.extend(logits.argmax(dim=-1).cpu().numpy())
            train_true.extend(labels.cpu().numpy())

            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        train_acc = accuracy_score(train_true, train_preds)
        train_loss = np.mean(train_losses)

        # ---- 验证 ----
        model.eval()
        dev_losses = []
        dev_preds = []
        dev_true = []

        with torch.no_grad():
            for batch in dev_loader:
                input_ids = batch["input_ids"].to(device)
                labels = batch["label"].to(device)
                logits = model(input_ids)
                loss = criterion(logits, labels)
                dev_losses.append(loss.item())
                dev_preds.extend(logits.argmax(dim=-1).cpu().numpy())
                dev_true.extend(labels.cpu().numpy())

        dev_acc = accuracy_score(dev_true, dev_preds)
        dev_loss = np.mean(dev_losses)
        dev_f1 = f1_score(dev_true, dev_preds, average="macro")

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["dev_loss"].append(dev_loss)
        history["dev_acc"].append(dev_acc)
        history["dev_f1"].append(dev_f1)

        logger.info(
            f"  Epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"dev_loss={dev_loss:.4f} dev_acc={dev_acc:.4f} dev_f1={dev_f1:.4f}"
        )

        # ---- 早停 + 最佳模型保存 ----
        if dev_f1 > best_f1:
            best_f1 = dev_f1
            best_epoch = epoch
            epochs_without_improve = 0

            # 保存最佳模型 + 词表
            torch.save({
                "model_state_dict": model.state_dict(),
                "vocab": vocab,
                "config": tcfg,
                "best_dev_f1": best_f1,
                "epoch": epoch,
            }, os.path.join(model_save_dir, "best_model.pt"))
            logger.info(f"  ★ 保存最佳模型 (dev_f1={best_f1:.4f})")
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                logger.info(f"  早停触发 ({patience} epochs 无提升)")
                break

    logger.info(f"[TextCNN] 训练完成，最佳 epoch={best_epoch}, best_dev_f1={best_f1:.4f}")

    # ---------- 6. 测试集评估 ----------
    logger.info("[TextCNN] 测试集评估...")
    # 加载最佳模型
    checkpoint = torch.load(os.path.join(model_save_dir, "best_model.pt"), map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_preds = []
    test_true = []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["label"].to(device)
            logits = model(input_ids)
            test_preds.extend(logits.argmax(dim=-1).cpu().numpy())
            test_true.extend(labels.cpu().numpy())

    test_acc = accuracy_score(test_true, test_preds)
    test_f1 = f1_score(test_true, test_preds, average="macro")

    logger.info(f"[TextCNN] 测试集: Accuracy={test_acc:.4f}, Macro-F1={test_f1:.4f}")

    # 保存预测结果
    pred_dir = os.path.join(project_root, cfg["experiment"]["predictions_dir"])
    os.makedirs(pred_dir, exist_ok=True)
    import pandas as pd
    pred_df = pd.DataFrame({
        "text": test_texts,
        "true_label": test_true,
        "pred_label": test_preds,
    })
    pred_df.to_csv(os.path.join(pred_dir, "textcnn_predictions.csv"), index=False, encoding="utf-8-sig")

    # ---------- 7. 绘制训练曲线 ----------
    fig_dir = os.path.join(project_root, cfg["experiment"]["figures_dir"])
    os.makedirs(fig_dir, exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss 曲线
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["dev_loss"], label="dev")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("TextCNN Loss 曲线")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy / F1 曲线
    axes[1].plot(epochs, history["train_acc"], label="train_acc")
    axes[1].plot(epochs, history["dev_acc"], label="dev_acc")
    axes[1].plot(epochs, history["dev_f1"], label="dev_f1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("TextCNN Accuracy / F1 曲线")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "textcnn_training_curves.png"), dpi=150)
    plt.close()
    logger.info(f"[TextCNN] 训练曲线已保存: textcnn_training_curves.png")

    # 保存 history
    with open(os.path.join(model_save_dir, "training_history.json"), "w") as f:
        json.dump(history, f)

    return {
        "best_dev_f1": best_f1,
        "best_epoch": best_epoch,
        "test_acc": test_acc,
        "test_f1": test_f1,
        "model_path": os.path.join(model_save_dir, "best_model.pt"),
    }


if __name__ == "__main__":
    result = train_textcnn()
    print(f"\n结果: test_acc={result['test_acc']:.4f}, test_f1={result['test_f1']:.4f}")
