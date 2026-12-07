"""
TextCNN —— 基于卷积神经网络的文本分类

参考论文: Yoon Kim, "Convolutional Neural Networks for Sentence Classification", EMNLP 2014

模型结构:
  Input (batch_size, max_length)
    → Embedding (batch_size, max_length, embed_dim)
    → Conv1D × K (不同 kernel_size: 2, 3, 4)
    → ReLU + MaxPooling1D
    → Concatenate
    → Dropout
    → Linear → Softmax

用法:
    from src.models.textcnn import TextCNN
    model = TextCNN(vocab_size=10000, num_classes=2)
    logits = model(input_ids)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    """
    TextCNN 文本分类模型

    Args:
        vocab_size: 词表大小
        num_classes: 分类数 (本项目固定 2)
        embedding_dim: 词向量维度
        filter_sizes: 卷积核大小列表，如 [2, 3, 4]
        num_filters: 每种卷积核的通道数
        dropout: Dropout 比率
        padding_idx: [PAD] token 的 index
    """

    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 2,
        embedding_dim: int = 300,
        filter_sizes=None,
        num_filters: int = 100,
        dropout: float = 0.5,
        padding_idx: int = 0,
    ):
        super().__init__()

        if filter_sizes is None:
            filter_sizes = [2, 3, 4]

        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.filter_sizes = filter_sizes
        self.num_filters = num_filters

        # Embedding 层
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=padding_idx
        )

        # 多尺度卷积层
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, num_filters, kernel_size=fs)
            for fs in filter_sizes
        ])

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # 全连接分类层
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: (batch_size, max_length) 词索引序列

        Returns:
            logits: (batch_size, num_classes) 分类 logits
        """
        # (batch_size, max_length) → (batch_size, max_length, embed_dim)
        embedded = self.embedding(input_ids)

        # Conv1D 要求输入维度: (batch_size, in_channels, seq_length)
        # 所以要把 embedded 转置一下
        # (batch_size, max_length, embed_dim) → (batch_size, embed_dim, max_length)
        embedded = embedded.permute(0, 2, 1)

        # 对每个卷积核: Conv → ReLU → MaxPool
        pooled_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(embedded))  # (batch_size, num_filters, seq_len - kernel_size + 1)
            # 全局最大池化：对最后一维取 max
            pooled = F.max_pool1d(conv_out, kernel_size=conv_out.shape[2])
            # 把最后一维 squeeze 掉
            pooled = pooled.squeeze(2)  # (batch_size, num_filters)
            pooled_outputs.append(pooled)

        # 拼接所有卷积核的输出
        combined = torch.cat(pooled_outputs, dim=1)  # (batch_size, num_filters × len(filter_sizes))

        # Dropout + 全连接
        combined = self.dropout(combined)
        logits = self.fc(combined)  # (batch_size, num_classes)

        return logits


# ================================================================
# 快速测试
# ================================================================
if __name__ == "__main__":
    model = TextCNN(vocab_size=5000, num_classes=2)
    x = torch.randint(0, 5000, (4, 128))  # 4 条样本，每条 128 token
    logits = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {logits.shape}")
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")
