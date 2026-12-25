"""
TF-IDF + SVM 情感分类器

这是课程设计里的"传统机器学习"路线。
核心流程: jieba 分词 → TF-IDF 特征提取 → LinearSVC 分类

用法:
    from src.models.svm import SVMMulticlass
    model = SVMMulticlass()
    model.fit(train_texts, train_labels)
    preds = model.predict(test_texts)
"""

import os
import pickle
from typing import List, Optional, Tuple

import jieba
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

from src.utils.logger import get_logger

logger = get_logger(__name__)


class SVMMulticlass:
    """
    TF-IDF + LinearSVC 分类器

    使用 sklearn Pipeline 把分词、TF-IDF、SVM 封装在一起，便于保存和加载。
    """

    def __init__(
        self,
        max_features: int = 20000,
        ngram_range: Tuple[int, int] = (1, 2),
        min_df: int = 2,
        max_df: float = 0.95,
        C: float = 1.0,
        random_state: int = 42,
    ):
        """
        Args:
            max_features: TF-IDF 最大特征数
            ngram_range: n-gram 范围，(1,2) 表示 unigram + bigram
            min_df: 词至少在多少文档中出现
            max_df: 词最多在多少比例的文档中出现（过滤高频词）
            C: SVM 正则化强度
            random_state: 随机种子
        """
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.C = C
        self.random_state = random_state

        # Pipeline 组件
        self.pipeline: Optional[Pipeline] = None

        logger.info(f"[SVM] 初始化: max_features={max_features}, "
                    f"ngram={ngram_range}, C={C}")

    # ----------------------------------------------------------
    # jieba 分词（会在 TfidfVectorizer 的 tokenizer 参数中使用）
    # ----------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """jieba 分词"""
        return list(jieba.cut(text))

    # ----------------------------------------------------------
    # 训练
    # ----------------------------------------------------------

    def fit(
        self,
        texts: List[str],
        labels: List[int],
        dev_texts: Optional[List[str]] = None,
        dev_labels: Optional[List[int]] = None,
    ) -> "SVMMulticlass":
        """
        训练 TF-IDF + SVM 模型

        Args:
            texts: 训练文本
            labels: 训练标签 (0/1)
            dev_texts: 验证集文本（可选，用于报告验证效果）
            dev_labels: 验证集标签（可选）

        Returns:
            self
        """
        # 构建 Pipeline
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                tokenizer=self._tokenize,
                max_features=self.max_features,
                ngram_range=self.ngram_range,
                min_df=self.min_df,
                max_df=self.max_df,
                token_pattern=None,  # 禁用默认 token pattern，用自定义 tokenizer
            )),
            ("clf", LinearSVC(
                C=self.C,
                random_state=self.random_state,
                class_weight="balanced",
                dual="auto",
            )),
        ])

        logger.info(f"[SVM] 开始训练: {len(texts)} 条样本")
        self.pipeline.fit(texts, labels)
        logger.info(f"[SVM] 训练完成")

        # 报告特征维度
        n_features = self.pipeline.named_steps["tfidf"].vocabulary_.__len__()
        logger.info(f"[SVM] TF-IDF 特征维度: {n_features}")

        # 验证集评估（如果提供）
        if dev_texts and dev_labels:
            dev_preds = self.pipeline.predict(dev_texts)
            acc = accuracy_score(dev_labels, dev_preds)
            macro_f1 = f1_score(dev_labels, dev_preds, average="macro")
            logger.info(f"[SVM] 验证集: Accuracy={acc:.4f}, Macro-F1={macro_f1:.4f}")

        return self

    # ----------------------------------------------------------
    # 预测
    # ----------------------------------------------------------

    def predict(self, texts: List[str]) -> np.ndarray:
        """批量预测"""
        assert self.pipeline is not None, "模型未训练，请先调用 fit()"
        return self.pipeline.predict(texts)

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """
        返回每个类别的置信度（对 LinearSVC 用 decision_function 转 sigmoid）
        """
        assert self.pipeline is not None, "模型未训练"
        decision = self.pipeline.decision_function(texts)
        # 二分类: decision 是 1D 数组
        proba = 1.0 / (1.0 + np.exp(-decision))
        return np.column_stack([1 - proba, proba])

    def explain(self, text: str, top_k: int = 8) -> dict:
        """
        解释单条文本的决策依据：
        返回决策函数值，以及对该样本贡献最大的正面/负面 TF-IDF 特征（特征值 × 权重）
        """
        assert self.pipeline is not None, "模型未训练，请先调用 fit()"
        tfidf = self.pipeline.named_steps["tfidf"]
        clf = self.pipeline.named_steps["clf"]

        x = tfidf.transform([text])
        coef = clf.coef_[0] if clf.coef_.ndim == 2 else clf.coef_
        contrib = x.toarray()[0] * coef
        names = tfidf.get_feature_names_out()

        nz_idx = np.nonzero(contrib)[0]
        ordered = nz_idx[np.argsort(contrib[nz_idx])]
        negative = [(str(names[i]), float(contrib[i])) for i in ordered[:top_k] if contrib[i] < 0]
        positive = [(str(names[i]), float(contrib[i])) for i in ordered[::-1][:top_k] if contrib[i] > 0]

        decision = float(self.pipeline.decision_function([text])[0])
        return {"decision": decision, "positive": positive, "negative": negative}

    # ----------------------------------------------------------
    # 模型保存/加载
    # ----------------------------------------------------------

    def save(self, path: str) -> None:
        """保存整个 pipeline 到 pickle"""
        assert self.pipeline is not None, "模型未训练"
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.pipeline, f)
        logger.info(f"[SVM] 模型已保存: {path}")

    def load(self, path: str) -> None:
        """从 pickle 加载模型"""
        with open(path, "rb") as f:
            self.pipeline = pickle.load(f)
        logger.info(f"[SVM] 模型已加载: {path}")

    # ----------------------------------------------------------
    # 在验证集上调参（可选）
    # ----------------------------------------------------------

    def tune_on_dev(
        self,
        train_texts: List[str],
        train_labels: List[int],
        dev_texts: List[str],
        dev_labels: List[int],
    ) -> float:
        """
        在验证集上搜索最佳 C 参数

        返回最佳 C 值，并自动更新 self.C
        """
        best_f1 = 0.0
        best_C = self.C

        for C in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
            self.C = C
            self.fit(train_texts, train_labels)
            preds = self.predict(dev_texts)
            f1 = f1_score(dev_labels, preds, average="macro")
            logger.info(f"[SVM] C={C:.1f} → Macro-F1={f1:.4f}")
            if f1 > best_f1:
                best_f1 = f1
                best_C = C

        self.C = best_C
        logger.info(f"[SVM] 最佳 C={best_C:.1f}, Macro-F1={best_f1:.4f}")

        # 用最佳 C 重新训练
        self.fit(train_texts, train_labels)
        return best_C


# ================================================================
# 快速测试
# ================================================================
if __name__ == "__main__":
    from src.data.preprocess import load_processed

    data = load_processed()
    train_texts = data["train"]["text"].tolist()
    train_labels = data["train"]["label"].tolist()
    dev_texts = data["dev"]["text"].tolist()
    dev_labels = data["dev"]["label"].tolist()
    test_texts = data["test"]["text"].tolist()
    test_labels = data["test"]["label"].tolist()

    model = SVMMulticlass()
    model.fit(train_texts, train_labels, dev_texts, dev_labels)

    test_preds = model.predict(test_texts)
    acc = accuracy_score(test_labels, test_preds)
    f1 = f1_score(test_labels, test_preds, average="macro")
    print(f"\n测试集: Accuracy={acc:.4f}, Macro-F1={f1:.4f}")
