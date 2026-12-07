"""
BERT 微调情感分类

基于 transformers 库的 bert-base-chinese，在 ChnSentiCorp 上微调。

核心步骤:
  1. BertTokenizer 编码
  2. BertForSequenceClassification (num_labels=2)
  3. CrossEntropyLoss + AdamW 优化器
  4. 训练循环 + 验证 + 早停
  5. 测试集评估

注意:
  - 没有 GPU 时，BERT 训练会慢。可选轻量方案: DistilBERT
  - max_length 从 256 降到 128 可以加速

运行:
    python -m src.training.train_bert
"""

import os
import json
import time
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score

from src.data.dataset import BertDataset
from src.data.preprocess import load_processed
from src.utils.config import load_config, get_project_root
from src.utils.seed import set_seed
from src.utils.logger import get_logger

logger = get_logger(__name__)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def train_bert() -> Dict:
    """
    完整 BERT 微调流程
    """
    # ---------- 配置 ----------
    cfg = load_config()
    set_seed(cfg["seed"])

    bcfg = cfg["bert"]
    device = torch.device(cfg["device"] or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info(f"[BERT] 使用设备: {device}")
    logger.info(f"[BERT] 模型: {bcfg['model_name']}")

    project_root = get_project_root()

    # ---------- 1. 加载数据 ----------
    logger.info("[BERT] 加载数据...")
    data = load_processed()
    train_texts = data["train"]["text"].tolist()
    train_labels = data["train"]["label"].tolist()
    dev_texts = data["dev"]["text"].tolist()
    dev_labels = data["dev"]["label"].tolist()
    test_texts = data["test"]["text"].tolist()
    test_labels = data["test"]["label"].tolist()

    logger.info(f"  train: {len(train_texts)}, dev: {len(dev_texts)}, test: {len(test_texts)}")

    # ---------- 2. 加载 Tokenizer + 模型 ----------
    logger.info(f"[BERT] 加载 {bcfg['model_name']} ...")
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
    except ImportError:
        raise ImportError("transformers 未安装，请运行 pip install transformers")

    # 设置 HuggingFace 镜像（如果下载慢）
    # os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    model_name = bcfg["model_name"]

    # 如果没有 GPU，且想加速，可以用 DistilBERT 代替
    if device.type == "cpu" and "distilbert" not in model_name.lower():
        logger.warning("[BERT] CPU 环境，建议使用 distilbert-base-chinese 加速")
        logger.warning("       如果你同意，把 config.yaml 的 bert.model_name 改为 'distilbert-base-chinese'")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"[BERT] 模型参数量: {n_params:,} ({n_params / 1e6:.1f}M)")

    # ---------- 3. 创建 Dataset + DataLoader ----------
    max_len = bcfg["max_length"]
    logger.info(f"[BERT] max_length={max_len}, batch_size={bcfg['batch_size']}")

    train_ds = BertDataset(train_texts, train_labels, tokenizer, max_length=max_len)
    dev_ds = BertDataset(dev_texts, dev_labels, tokenizer, max_length=max_len)
    test_ds = BertDataset(test_texts, test_labels, tokenizer, max_length=max_len)

    train_loader = DataLoader(train_ds, batch_size=bcfg["batch_size"], shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=bcfg["batch_size"], shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=bcfg["batch_size"], shuffle=False)

    # ---------- 4. 优化器 + 损失 ----------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=bcfg["learning_rate"],
        weight_decay=bcfg["weight_decay"],
    )
    criterion = nn.CrossEntropyLoss()

    # ---------- 5. 训练 ----------
    num_epochs = bcfg["num_epochs"]
    grad_accum = bcfg.get("gradient_accumulation_steps", 1)
    patience = 2
    best_f1 = 0.0
    best_epoch = 0
    epochs_without_improve = 0

    history = {
        "train_loss": [],
        "train_acc": [],
        "dev_loss": [],
        "dev_acc": [],
        "dev_f1": [],
    }

    model_save_dir = os.path.join(project_root, cfg["model"]["save_dir"], "bert")
    os.makedirs(model_save_dir, exist_ok=True)

    logger.info(f"[BERT] 开始训练, max_epochs={num_epochs}, grad_accum={grad_accum}")

    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        # ---- 训练 ----
        model.train()
        train_losses = []
        train_preds = []
        train_true = []

        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}", leave=False)
        for step, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss / grad_accum
            loss.backward()

            if (step + 1) % grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad()

            # 收集
            train_losses.append(loss.item() * grad_accum)
            train_preds.extend(outputs.logits.argmax(dim=-1).detach().cpu().numpy())
            train_true.extend(labels.detach().cpu().numpy())

            pbar.set_postfix({"loss": f"{loss.item() * grad_accum:.4f}"})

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
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["label"].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                dev_losses.append(outputs.loss.item())
                dev_preds.extend(outputs.logits.argmax(dim=-1).cpu().numpy())
                dev_true.extend(labels.cpu().numpy())

        dev_acc = accuracy_score(dev_true, dev_preds)
        dev_loss = np.mean(dev_losses)
        dev_f1 = f1_score(dev_true, dev_preds, average="macro")

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["dev_loss"].append(dev_loss)
        history["dev_acc"].append(dev_acc)
        history["dev_f1"].append(dev_f1)

        elapsed = time.time() - start_time
        logger.info(
            f"  Epoch {epoch} ({elapsed/60:.1f}min): "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"dev_loss={dev_loss:.4f} dev_acc={dev_acc:.4f} dev_f1={dev_f1:.4f}"
        )

        # ---- 早停 + 保存 ----
        if dev_f1 > best_f1:
            best_f1 = dev_f1
            best_epoch = epoch
            epochs_without_improve = 0

            model.save_pretrained(model_save_dir)
            tokenizer.save_pretrained(model_save_dir)
            logger.info(f"  ★ 保存最佳模型 (dev_f1={best_f1:.4f})")
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                logger.info(f"  早停触发 ({patience} epochs 无提升)")
                break

    total_time = time.time() - start_time
    logger.info(f"[BERT] 训练完成！总耗时 {total_time/60:.1f}min, best_epoch={best_epoch}, best_dev_f1={best_f1:.4f}")

    # ---------- 6. 测试集评估 ----------
    logger.info("[BERT] 测试集评估...")
    model = type(model).from_pretrained(model_save_dir, num_labels=2).to(device)
    model.eval()

    test_preds = []
    test_true = []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            test_preds.extend(outputs.logits.argmax(dim=-1).cpu().numpy())
            test_true.extend(batch["label"].numpy())

    test_acc = accuracy_score(test_true, test_preds)
    test_f1 = f1_score(test_true, test_preds, average="macro")

    logger.info(f"[BERT] 测试集: Accuracy={test_acc:.4f}, Macro-F1={test_f1:.4f}")

    # 保存预测
    import pandas as pd
    pred_dir = os.path.join(project_root, cfg["experiment"]["predictions_dir"])
    os.makedirs(pred_dir, exist_ok=True)
    pred_df = pd.DataFrame({
        "text": test_texts,
        "true_label": test_true,
        "pred_label": test_preds,
    })
    pred_df.to_csv(os.path.join(pred_dir, "bert_predictions.csv"), index=False, encoding="utf-8-sig")

    # ---------- 7. 绘制训练曲线 ----------
    fig_dir = os.path.join(project_root, cfg["experiment"]["figures_dir"])
    os.makedirs(fig_dir, exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["dev_loss"], label="dev")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("BERT Loss 曲线")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="train_acc")
    axes[1].plot(epochs, history["dev_acc"], label="dev_acc")
    axes[1].plot(epochs, history["dev_f1"], label="dev_f1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("BERT Accuracy / F1 曲线")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "bert_training_curves.png"), dpi=150)
    plt.close()
    logger.info(f"[BERT] 训练曲线已保存: bert_training_curves.png")

    # 保存 history
    with open(os.path.join(model_save_dir, "training_history.json"), "w") as f:
        json.dump(history, f)

    return {
        "best_dev_f1": best_f1,
        "best_epoch": best_epoch,
        "test_acc": test_acc,
        "test_f1": test_f1,
        "model_path": model_save_dir,
        "total_time_min": total_time / 60,
    }


if __name__ == "__main__":
    result = train_bert()
    print(f"\n结果: test_acc={result['test_acc']:.4f}, test_f1={result['test_f1']:.4f}")
