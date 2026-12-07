"""
PyTorch Dataset 封装

提供两种 Dataset:
  - TextDataset: 给 TextCNN/LSTM 等模型用，用 jieba 分词 + 词表编码
  - BertDataset: 给 BERT 用，用 bert-base-chinese tokenizer

用法:
    from src.data.dataset import TextDataset, BertDataset, build_vocab
"""

import os
from collections import Counter
from typing import List, Optional, Tuple

import jieba
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from src.utils.config import load_config, get_project_root
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 特殊 token
PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"
CLS_TOKEN = "[CLS]"
SEP_TOKEN = "[SEP]"


def tokenize_with_jieba(texts: List[str]) -> List[List[str]]:
    """对文本列表进行 jieba 分词"""
    return [list(jieba.cut(text)) for text in tqdm(texts, desc="jieba 分词", leave=False)]


def build_vocab(
    tokenized_texts: List[List[str]],
    max_vocab_size: int = 50000,
    min_freq: int = 2,
) -> dict:
    """
    从分词结果构建词表

    Returns:
        vocab: {token: index}，包含 [PAD] 和 [UNK]
    """
    counter = Counter()
    for tokens in tokenized_texts:
        counter.update(tokens)

    # 过滤低频词
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    idx = 2
    for token, freq in counter.most_common(max_vocab_size - 2):
        if freq >= min_freq:
            vocab[token] = idx
            idx += 1

    logger.info(f"词表大小: {len(vocab)} (过滤低频后保留 top {idx - 1} 词)")
    return vocab


class TextDataset(Dataset):
    """
    传统深度学习模型 (TextCNN, BiLSTM) 用的 Dataset

    处理流程: 原始文本 → jieba 分词 → 词表编码 → padding/truncation
    """

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        vocab: dict,
        max_length: int = 256,
    ):
        """
        Args:
            texts: 原始文本列表
            labels: 标签列表 (0/1)
            vocab: {token: index}，包含 [PAD]=0 和 [UNK]=1
            max_length: 最大序列长度
        """
        self.vocab = vocab
        self.max_length = max_length
        self.pad_idx = vocab[PAD_TOKEN]
        self.unk_idx = vocab[UNK_TOKEN]

        # jieba 分词 + 编码
        encoded_texts = []
        for text in texts:
            tokens = list(jieba.cut(text))
            ids = [vocab.get(t, self.unk_idx) for t in tokens]
            # padding / truncation
            if len(ids) >= max_length:
                ids = ids[:max_length]
            else:
                ids = ids + [self.pad_idx] * (max_length - len(ids))
            encoded_texts.append(ids)

        self.input_ids = torch.tensor(encoded_texts, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "label": self.labels[idx],
        }


class BertDataset(Dataset):
    """
    BERT 用的 Dataset

    处理流程: 原始文本 → BertTokenizer → input_ids / attention_mask
    """

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer,
        max_length: int = 256,
    ):
        """
        Args:
            texts: 原始文本列表
            labels: 标签列表
            tokenizer: BertTokenizer (或 BertTokenizerFast)
            max_length: 最大序列长度
        """
        self.labels = torch.tensor(labels, dtype=torch.long)

        encodings = tokenizer(
            texts,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "label": self.labels[idx],
        }


def collate_textfn(batch):
    """TextCNN Dataset 的 collate_fn"""
    input_ids = torch.stack([b["input_ids"] for b in batch])
    labels = torch.stack([b["label"] for b in batch])
    return {"input_ids": input_ids, "label": labels}


def collate_bertfn(batch):
    """BERT Dataset 的 collate_fn"""
    input_ids = torch.stack([b["input_ids"] for b in batch])
    attention_mask = torch.stack([b["attention_mask"] for b in batch])
    labels = torch.stack([b["label"] for b in batch])
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "label": labels,
    }


if __name__ == "__main__":
    # 快速测试
    from src.data.preprocess import load_processed

    data = load_processed()
    train_texts = data["train"]["text"].tolist()
    train_labels = data["train"]["label"].tolist()

    # TextDataset 测试
    tokenized = tokenize_with_jieba(train_texts[:200])
    vocab = build_vocab(tokenized)
    ds = TextDataset(train_texts[:10], train_labels[:10], vocab, max_length=32)
    sample = ds[0]
    print(f"\nTextDataset 测试: input_ids={sample['input_ids'].shape}, label={sample['label']}")
