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


def filter_noise(df: pd.DataFrame) -> pd.DataFrame:
    """
    过滤纯数字/符号噪声样本

    ChnSentiCorp 原始数据混入了大量评论 ID（如 "130"、"1116"），
    这类文本不含任何汉字或英文字母，字面上不存在可判断的情感信息，
    但保留着随机的正负标签，会同时污染训练和评测。

    判定标准: 清洗后不含任何汉字或英文字母 → 视为噪声剔除。
    注意: 英文评论（含字母）予以保留，仅剔除纯数字/符号。
    """
    before = len(df)
    has_word = df["text"].str.contains(r"[A-Za-z\u4e00-\u9fa5]", regex=True)
    df = df[has_word].reset_index(drop=True)
    logger.info(f"  去除纯数字/符号噪声: {before - len(df)} 条 (剩 {len(df)})")
    return df


def filter_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    对一个 DataFrame 执行清洗 + 去噪 + 去重 + 空值过滤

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

    # 去除纯数字/符号噪声（评论 ID 等，无任何情感信息）
    df = filter_noise(df)

    # 去重（同一个文本的多条评论，只保留一条，标签用多数投票）
    dup_mask = df.duplicated(subset=["text"], keep=False)
    if dup_mask.any():
        dup_df = df[dup_mask]
        logger.info(f"  发现重复文本 {len(dup_df)} 条 → 多数投票去重")

        deduped = dup_df.groupby("text")["label"].agg(
            lambda s: s.mode().iloc[0]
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
        logger.error("  存在跨集重复样本，请检查上游去重逻辑（应在划分前完成全局去重）")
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

    # 2. 合并后统一清洗（跨 split 一起去重，避免训练/测试泄漏）
    logger.info("\n" + "=" * 50)
    logger.info("Step 2: 数据清洗（合并去重 + 噪声过滤）")
    logger.info("=" * 50)
    merged = pd.concat(list(raw_data.values()), ignore_index=True)
    logger.info(f"合并后总样本: {len(merged)} 条")
    cleaned = filter_and_clean(merged)

    # 3. 重新分层划分 8:1:1（划分种子固定 42，保证测试集可复现）
    logger.info("\n" + "=" * 50)
    logger.info("Step 3: 分层划分 8:1:1（种子 42）")
    logger.info("=" * 50)
    from sklearn.model_selection import train_test_split

    train_df, rest_df = train_test_split(
        cleaned, test_size=0.2, random_state=42, stratify=cleaned["label"]
    )
    dev_df, test_df = train_test_split(
        rest_df, test_size=0.5, random_state=42, stratify=rest_df["label"]
    )
    cleaned_data = {
        "train": train_df.reset_index(drop=True),
        "dev": dev_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }
    for split, df in cleaned_data.items():
        logger.info(
            f"  {split}: {len(df)} 条 (正:{(df['label'] == 1).sum()} 负:{(df['label'] == 0).sum()})"
        )

    # 4. 泄漏检查
    logger.info("\n" + "=" * 50)
    logger.info("Step 4: 数据泄漏检查")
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
