"""
数据预处理模块 —— 清洗、去重、划分

用法:
    from src.data.preprocess import clean_and_save
    clean_and_save()
"""

import os
import re
from typing import Optional

import joblib
import pandas as pd

from src.data.download import download_chnsenticorp
from src.utils.config import load_config, get_project_root
from src.utils.logger import get_logger

logger = get_logger(__name__)


def clean_text(text: str) -> str:
    """
    文本清洗

    处理规则:
      1. 去除首尾空白
      2. 去除全角/半角空格
      3. 去除控制字符
      4. 保留中文、英文、数字、常见标点
      5. 合并连续多个标点
    """
    if not isinstance(text, str):
        return ""

    text = text.strip()
    # 去除全角空格
    text = text.replace("\u3000", " ")
    # 去除控制字符 (保留换行可能有意义, 但评论里基本没有)
    text = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", text)
    # 合并连续空格
    text = re.sub(r" +", " ", text)
    # 合并连续标点: 比如 "太好了！！！" -> "太好了！"
    text = re.sub(r"([^\w])\1{2,}", r"\1", text)

    return text.strip()


def filter_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    对一个 DataFrame 执行清洗 + 去重 + 空值过滤

    Args:
        df: 包含 text 和 label 列的 DataFrame

    Returns:
        清洗后的 DataFrame
    """
    logger.info(f"清洗前: {len(df)} 条")

    # 去除空值
    df = df.dropna(subset=["text", "label"])
    logger.info(f"  去除空值后: {len(df)} 条")

    # 清洗文本
    df["text"] = df["text"].apply(clean_text)

    # 过滤清洗后为空的
    df = df[df["text"].str.len() > 0]
    logger.info(f"  去除空文本后: {len(df)} 条")

    # 文本太短 (少于2字) 也过滤
    df = df[df["text"].str.len() >= 2]
    logger.info(f"  去除短文本后: {len(df)} 条")

    # 去重（同一个文本的多条评论，只保留一条，标签用多数投票）
    dup_mask = df.duplicated(subset=["text"], keep=False)
    if dup_mask.any():
        dup_df = df[dup_mask]
        logger.info(f"  发现重复文本 {len(dup_df)} 条 → 多数投票去重")

        def _majority_label(group):
            return group["label"].mode().iloc[0]

        deduped = dup_df.groupby("text", include_groups=False).apply(
            lambda g: pd.Series({"label": g["label"].mode().iloc[0]})
        ).reset_index()
        df = pd.concat([df[~dup_mask], deduped], ignore_index=True)
        logger.info(f"  去重后: {len(df)} 条")

    return df.reset_index(drop=True)


def check_data_leakage(train_df: pd.DataFrame, dev_df: pd.DataFrame, test_df: pd.DataFrame) -> bool:
    """
    检查数据泄漏：各 split 之间是否有重复文本

    Returns:
        True 表示无泄漏, False 表示存在泄漏
    """
    train_texts = set(train_df["text"].tolist())
    dev_texts = set(dev_df["text"].tolist())
    test_texts = set(test_df["text"].tolist())

    dev_overlap = train_texts & dev_texts
    test_overlap = train_texts & test_texts
    dev_test_overlap = dev_texts & test_texts

    has_leakage = False
    if dev_overlap:
        logger.warning(f"⚠️  训练/验证集重叠 {len(dev_overlap)} 条")
        has_leakage = True
    if test_overlap:
        logger.warning(f"⚠️  训练/测试集重叠 {len(test_overlap)} 条")
        has_leakage = True
    if dev_test_overlap:
        logger.warning(f"⚠️  验证/测试集重叠 {len(dev_test_overlap)} 条")
        has_leakage = True

    if has_leakage:
        # 清除泄漏
        dev_df = dev_df[~dev_df["text"].isin(train_texts)].reset_index(drop=True)
        test_df = test_df[~test_df["text"].isin(train_texts | dev_texts)].reset_index(drop=True)
        logger.info("  已自动清除泄漏样本")
        return False

    logger.info("✅ 数据泄漏检查通过")
    return True


def clean_and_save(processed_dir: Optional[str] = None) -> dict:
    """
    完整的清洗流程：下载 → 清洗 → 检查泄漏 → 保存为 CSV

    Args:
        processed_dir: 保存目录，None 则用 config.yaml 中 data.processed_dir

    Returns:
        {"train": DataFrame, "dev": DataFrame, "test": DataFrame}
    """
    cfg = load_config()
    project_root = get_project_root()

    if processed_dir is None:
        processed_dir = os.path.join(project_root, cfg["data"]["processed_dir"])
    os.makedirs(processed_dir, exist_ok=True)

    # 1. 下载数据
    logger.info("=" * 50)
    logger.info("Step 1: 下载原始数据")
    logger.info("=" * 50)
    raw_data = download_chnsenticorp()

    # 2. 清洗
    logger.info("\n" + "=" * 50)
    logger.info("Step 2: 数据清洗")
    logger.info("=" * 50)
    cleaned_data = {}
    for split, df in raw_data.items():
        logger.info(f"\n--- 处理 {split} ---")
        cleaned_data[split] = filter_and_clean(df)

    # 3. 泄漏检查
    logger.info("\n" + "=" * 50)
    logger.info("Step 3: 数据泄漏检查")
    logger.info("=" * 50)
    check_data_leakage(cleaned_data["train"], cleaned_data["dev"], cleaned_data["test"])

    # 4. 保存为 CSV
    logger.info("\n" + "=" * 50)
    logger.info("Step 4: 保存 CSV")
    logger.info("=" * 50)
    for split, fname in [("train", "train.csv"), ("dev", "dev.csv"), ("test", "test.csv")]:
        save_path = os.path.join(processed_dir, fname)
        cleaned_data[split].to_csv(save_path, index=False, encoding="utf-8-sig")
        logger.info(f"  已保存: {save_path} ({len(cleaned_data[split])} 条)")

    # 5. 保存数据统计
    stats = {}
    for split, df in cleaned_data.items():
        label_counts = df["label"].value_counts().to_dict()
        stats[split] = {
            "total": len(df),
            "positive": label_counts.get(1, 0),
            "negative": label_counts.get(0, 0),
            "avg_text_len": float(df["text"].str.len().mean()),
        }

    stats_path = os.path.join(processed_dir, "_stats.json")
    import json
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    logger.info(f"\n统计信息已保存: {stats_path}")
    for split, s in stats.items():
        logger.info(f"  {split}: {s['total']} 条 (正:{s['positive']} 负:{s['negative']}), 平均长度 {s['avg_text_len']:.1f}")

    return cleaned_data


def load_processed(processed_dir: Optional[str] = None) -> dict:
    """
    加载已清洗好的 CSV 数据

    Returns:
        {"train": DataFrame, "dev": DataFrame, "test": DataFrame}
    """
    cfg = load_config()
    project_root = get_project_root()
    if processed_dir is None:
        processed_dir = os.path.join(project_root, cfg["data"]["processed_dir"])

    result = {}
    for split, fname in [("train", "train.csv"), ("dev", "dev.csv"), ("test", "test.csv")]:
        fpath = os.path.join(processed_dir, fname)
        if not os.path.exists(fpath):
            raise FileNotFoundError(
                f"找不到 {fpath}，请先运行: python -m src.data.preprocess"
            )
        result[split] = pd.read_csv(fpath)

    return result


if __name__ == "__main__":
    clean_and_save()
