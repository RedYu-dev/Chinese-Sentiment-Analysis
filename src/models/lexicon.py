"""
情感词典 + 规则分类器

核心逻辑:
  1. 对文本进行 jieba 分词
  2. 识别情感词，累加基础分
  3. 处理程度副词 (非常/特别/有点...) 加权
  4. 处理否定词 (不/没/不是...) 翻转情感
  5. 处理转折词 (但是/不过/然而...) 后分句加重
  6. 最终分数阈值 → 正面/负面

用法:
    from src.models.lexicon import LexiconClassifier
    clf = LexiconClassifier()
    pred = clf.predict("这款手机性价比很高")
"""

import os
import re
from typing import Dict, List, Optional, Tuple

import jieba
import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ================================================================
# 内置词典（小型常用词典，覆盖 ChnSentiCorp 评论场景）
# ================================================================

# 正面情感词
DEFAULT_POS_WORDS = {
    # 品质优秀
    "好": 1.0, "不错": 1.2, "很好": 1.5, "优秀": 1.5, "棒": 1.5, "赞": 1.5,
    "满意": 1.5, "喜欢": 1.3, "爱": 1.0, "出色": 1.5, "完美": 2.0,
    "优秀": 1.5, "精致": 1.3, "细腻": 1.3, "舒适": 1.3, "清晰": 1.2,
    "流畅": 1.2, "稳定": 1.2, "耐用": 1.2, "快速": 1.2, "便捷": 1.2,
    # 性价比
    "便宜": 1.0, "实惠": 1.2, "划算": 1.3, "性价比": 1.2, "值": 1.0,
    "超值": 1.5, "不贵": 1.0, "物超所值": 1.8,
    # 服务
    "服务": 0.8, "态度": 0.8, "热情": 1.3, "周到": 1.3, "及时": 1.2,
    "专业": 1.2, "耐心": 1.3, "贴心": 1.3, "负责": 1.2,
    # 外观/设计
    "漂亮": 1.3, "美观": 1.3, "好看": 1.2, "时尚": 1.2, "精美": 1.3,
    "大气": 1.2, "优雅": 1.3, "简约": 1.1,
    # 其他
    "推荐": 1.3, "值得": 1.2, "惊喜": 1.5, "满意": 1.5, "开心": 1.3,
    "愉快": 1.2, "方便": 1.2, "实用": 1.2, "强大": 1.2, "丰富": 1.1,
    # 隐含正面
    "对得起": 1.3, "没让我失望": 1.5, "超出预期": 1.5, "一如既往": 1.0,
    "一如既往好": 1.5,
}

# 负面情感词
DEFAULT_NEG_WORDS = {
    # 品质差
    "差": -1.0, "太差": -1.5, "烂": -1.5, "糟糕": -1.5, "糟糕透了": -2.0,
    "失望": -1.5, "不满": -1.3, "讨厌": -1.5, "垃圾": -1.8, "坑爹": -1.5,
    "破": -1.2, "旧": -0.8, "坏": -1.2, "故障": -1.3, "问题": -0.8,
    "瑕疵": -1.2, "故障": -1.3, "噪音": -1.0, "发热": -1.0, "卡顿": -1.2,
    # 性价比
    "贵": -0.8, "太贵": -1.3, "不值": -1.3, "鸡肋": -1.3, "坑爹": -1.5,
    "坑": -1.3, "上当": -1.5, "被坑": -1.5,
    # 服务
    "服务差": -1.5, "态度差": -1.5, "态度不好": -1.5, "敷衍": -1.3,
    "推诿": -1.3, "不理": -1.3, "糟糕": -1.5, "投诉": -1.3,
    # 其他
    "难用": -1.3, "麻烦": -0.8, "繁琐": -1.0, "复杂": -0.8,
    "难看": -1.2, "笨重": -1.0, "不方便": -1.2, "不实用": -1.3,
    "慢": -0.8, "耗电": -1.0, "续航差": -1.3, "短": -0.8,
    # 隐含负面
    "不是不好": 0.0, "不是不能": 0.0, "不失望": 0.0,  # 双重否定表肯定
}

# 否定词（会翻转后面情感词的方向）
DEFAULT_NEGATION_WORDS = [
    "不", "没", "没有", "不是", "未", "并非", "别", "莫",
    "不太", "不太好", "不大", "不甚",
]

# 程度副词（调节权重）
DEFAULT_DEGREE_WORDS = {
    # 高强度
    "非常": 2.0, "特别": 2.0, "十分": 2.0, "极其": 2.5, "相当": 1.5,
    "超级": 2.0, "极度": 2.5, "无比": 2.5, "大大的": 1.8,
    # 中等强度
    "很": 1.5, "挺": 1.3, "满": 1.3, "蛮": 1.3, "还": 1.0,
    # 低强度（减弱）
    "有点": 0.6, "有些": 0.6, "略微": 0.5, "稍微": 0.5,
    "一般": 0.3, "还行": 0.8, "勉强": 0.5,
}

# 转折词（后面的分句权重更高）
DEFAULT_CONJUNCTIVE_WORDS = [
    "但是", "但", "可是", "不过", "然而", "只是", "就是", "却",
    "虽然", "尽管", "反而",
]

# 停用词（过滤掉不影响情感的词）
DEFAULT_STOPWORDS = set("的 了 是 在 我 有 和 就 不 人 都 一 一个 上 也 很 到 说 要 去 你 会 着 没有 看 好 自己 这".split())


class LexiconClassifier:
    """
    情感词典 + 规则分类器

    Attributes:
        pos_dict: {word: score} 正面情感词及分数
        neg_dict: {word: score} 负面情感词及分数
        negation_words: 否定词列表
        degree_words: {word: multiplier} 程度副词及权重
        conjunctive_words: 转折词列表
        threshold: 分类阈值（score > threshold 判正面）
    """

    def __init__(
        self,
        pos_dict: Optional[Dict[str, float]] = None,
        neg_dict: Optional[Dict[str, float]] = None,
        negation_words: Optional[List[str]] = None,
        degree_words: Optional[Dict[str, float]] = None,
        conjunctive_words: Optional[List[str]] = None,
        threshold: float = 0.1,
    ):
        self.pos_dict = pos_dict or DEFAULT_POS_WORDS
        self.neg_dict = neg_dict or DEFAULT_NEG_WORDS
        self.negation_words = negation_words or DEFAULT_NEGATION_WORDS
        self.degree_words = degree_words or DEFAULT_DEGREE_WORDS
        self.conjunctive_words = conjunctive_words or DEFAULT_CONJUNCTIVE_WORDS
        self.threshold = threshold

        # 构建快速查找集合
        self._pos_set = set(self.pos_dict.keys())
        self._neg_set = set(self.neg_dict.keys())
        self._neg_set_words = set(self.negation_words)
        self._conj_set = set(self.conjunctive_words)

        logger.info(f"[Lexicon] 词典加载完成: 正面 {len(self.pos_dict)} 词, 负面 {len(self.neg_dict)} 词, "
                    f"否定 {len(self.negation_words)} 词, 程度副词 {len(self.degree_words)} 词")

    # ----------------------------------------------------------
    # 核心打分逻辑
    # ----------------------------------------------------------

    def _score_sentence(self, tokens: List[str]) -> float:
        """
        对一个分句（已经 jieba 分词）计算情感分数

        Args:
            tokens: jieba 分词后的 token 列表

        Returns:
            该分句的情感分数（正数=偏正，负数=偏负）
        """
        score = 0.0
        i = 0
        n = len(tokens)

        while i < n:
            token = tokens[i]

            # 1. 先检查否定词 / 程度副词 / 转折词（它们影响后面的情感词）
            is_negation = token in self._neg_set_words
            degree_mult = self.degree_words.get(token, 1.0)

            # 2. 查找当前词是否是情感词
            base_score = self.pos_dict.get(token) or self.neg_dict.get(token)

            # 也尝试更长的匹配（2-gram）
            if base_score is None and i + 1 < n:
                bigram = token + tokens[i + 1]
                base_score = self.pos_dict.get(bigram) or self.neg_dict.get(bigram)
                if base_score is not None:
                    i += 1  # 跳过下一个 token

            if base_score is not None:
                # 是情感词 → 开始处理修饰
                # 先检查前面的程度副词和否定词
                mod_mult = 1.0
                negation_flip = False

                # 向前看 2-3 个 token 找修饰词
                look_back = min(i, 3)
                for j in range(i - 1, i - 1 - look_back, -1):
                    prev = tokens[j]
                    if prev in self.degree_words:
                        mod_mult *= self.degree_words[prev]
                    if prev in self._neg_set_words:
                        negation_flip = True

                # 当前 token 自己是否是否定词（如 "不好"）
                if is_negation and i + 1 < n:
                    next_score = self.pos_dict.get(tokens[i + 1])
                    if next_score is not None:
                        base_score = -next_score  # 否定翻转
                        i += 1
                        continue

                # 应用修饰
                adjusted = base_score * mod_mult
                if negation_flip:
                    adjusted = -abs(adjusted)

                score += adjusted

            elif is_negation and i + 1 < n:
                # "不 + 情感词" 模式
                next_score = self.pos_dict.get(tokens[i + 1]) or self.neg_dict.get(tokens[i + 1])
                if next_score is not None:
                    score += -next_score * self.degree_words.get(tokens[i + 1], 1.0)
                    i += 1
                    continue

            i += 1

        return score

    def score_text(self, text: str) -> float:
        """
        对一段完整文本计算情感分数（处理转折词）

        策略:
          - 按转折词把文本分成若干分句
          - 各分句打分
          - 转折词后的分句权重更高（1.5x）
          - 最终分数 = 加权求和
        """
        # 1. 先按标点和转折词分句
        # 用正则按标点分句，但保留转折词位置
        segments = re.split(r"([，。！？,!.?；;、])", text)

        # 重新组装：把标点和内容配对
        clauses = []
        current = ""
        for i, seg in enumerate(segments):
            current += seg
            if seg in "，。！？,!.?；;、":
                if current.strip():
                    clauses.append(current.strip())
                current = ""
        if current.strip():
            clauses.append(current.strip())

        # 如果没有分句（太短的文本），直接作为一个 clause
        if not clauses:
            clauses = [text]

        # 2. 对每个分句 jieba 分词 + 打分
        weighted_score = 0.0
        has_conj = False

        for idx, clause in enumerate(clauses):
            tokens = list(jieba.cut(clause))
            clause_score = self._score_sentence(tokens)

            # 检查这个分句是否以转折词开头
            clause_has_conj = any(clause.startswith(w) for w in self.conjunctive_words)

            if clause_has_conj and idx > 0:
                # 转折后的分句，权重 1.5
                weighted_score += clause_score * 1.5
                has_conj = True
            elif has_conj:
                # 已经进入转折后区域，后续分句也给稍高权重
                weighted_score += clause_score * 1.2
            else:
                weighted_score += clause_score * 1.0

        return weighted_score

    # ----------------------------------------------------------
    # 分类接口
    # ----------------------------------------------------------

    def predict(self, text: str) -> int:
        """
        对单条文本分类

        Returns:
            0 = 负面, 1 = 正面
        """
        score = self.score_text(text)
        return 1 if score > self.threshold else 0

    def predict_with_score(self, text: str) -> Tuple[int, float]:
        """返回预测标签 + 原始分数"""
        score = self.score_text(text)
        label = 1 if score > self.threshold else 0
        return label, score

    def predict_batch(self, texts: List[str]) -> np.ndarray:
        """对文本列表批量预测"""
        return np.array([self.predict(t) for t in texts])

    # ----------------------------------------------------------
    # 阈值调优（在验证集上自动搜索最佳阈值）
    # ----------------------------------------------------------

    def tune_threshold(self, texts: List[str], labels: List[int]) -> float:
        """
        在验证集上搜索最佳阈值

        搜索范围 [-1.0, 1.0]，步长 0.05
        返回使 Macro-F1 最高的阈值
        """
        from sklearn.metrics import f1_score

        # 先计算所有分数
        scores = np.array([self.score_text(t) for t in texts])
        labels = np.array(labels)

        best_f1 = 0.0
        best_thresh = self.threshold

        for thresh in np.arange(-1.0, 1.05, 0.05):
            preds = (scores > thresh).astype(int)
            f1 = f1_score(labels, preds, average="macro")
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = thresh

        self.threshold = float(best_thresh)
        logger.info(f"[Lexicon] 阈值调优完成: best_threshold={best_thresh:.2f}, Macro-F1={best_f1:.4f}")
        return best_thresh

    # ----------------------------------------------------------
    # 分析辅助（用于错误案例分析）
    # ----------------------------------------------------------

    def analyze_text(self, text: str) -> dict:
        """
        分析一段文本的打分过程（用于调试和错误分析）

        Returns:
            {"score": 分数, "label": 0/1, "details": [每个 token 的贡献]}
        """
        tokens = list(jieba.cut(text))
        details = []
        running_score = 0.0

        for i, token in enumerate(tokens):
            is_pos = token in self._pos_set
            is_neg = token in self._neg_set
            is_negation = token in self._neg_set_words
            is_degree = token in self.degree_words
            is_conj = token in self._conj_set

            contribution = self.pos_dict.get(token, self.neg_dict.get(token, 0.0)) if (is_pos or is_neg) else 0.0
            running_score += contribution

            details.append({
                "token": token,
                "is_pos": is_pos,
                "is_neg": is_neg,
                "is_negation": is_negation,
                "is_degree": is_degree,
                "contribution": contribution,
            })

        final_score = self.score_text(text)
        return {
            "text": text,
            "tokens": tokens,
            "score": final_score,
            "label": 1 if final_score > self.threshold else 0,
            "details": details,
        }


# ================================================================
# 快速测试
# ================================================================
if __name__ == "__main__":
    clf = LexiconClassifier()

    test_texts = [
        "这款手机性价比很高，拍照也清晰",
        "电池续航太差了，一天充三次电都不够用",
        "画面还行，但是音质一般，性价比不高",
        "不是不好用，只是太贵了",
        "这个价格对得起这个性能",
        "酒店房间很干净，服务态度很好，早餐也很丰盛",
        "商品的不足暂时还没发现，京东的订单处理速度实在太差",
    ]

    for text in test_texts:
        label, score = clf.predict_with_score(text)
        sentiment = "正面" if label == 1 else "负面"
        print(f"  [{sentiment}] (score={score:+.3f}) {text}")
