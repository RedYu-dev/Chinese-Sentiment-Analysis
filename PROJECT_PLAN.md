# 中文文本情感分类与多模型对比 — 项目规划书

> 本文件为项目执行依据。确认后按阶段推进。

---

## 一、完整项目架构

```
┌─────────────────────────────────────────────────────────────┐
│                        用户界面层                            │
│                  Streamlit 原型系统 (app/)                   │
└──────────────────────────────┬──────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────┐
│                        评价分析层                            │
│         evaluate.py  metrics.py  confusion_matrix.py         │
│                  error_analysis.py  (src/evaluation/)        │
└──────────────────────────────┬──────────────────────────────┘
                               │
        ┌──────────┬───────────┼───────────┬──────────┐
        │          │           │           │          │
┌───────▼──┐ ┌────▼────┐ ┌────▼────┐ ┌────▼────┐ ┌───▼────┐
│ 情感词典 │ │TF-IDF   │ │TextCNN  │ │  BERT   │ │  统一   │
│  + 规则  │ │ + SVM   │ │ PyTorch │ │  微调   │ │ 测试集  │
└────┬─────┘ └────┬────┘ └────┬────┘ └────┬────┘ └───┬────┘
     │            │           │           │          │
     │     ┌──────┴──────┐    │    ┌──────┴──────┐   │
     │     │  数据预处理  │    │    │  Tokenizer  │   │
     │     │ jieba/TF-IDF│    │    │  bert-base  │   │
     │     └──────┬──────┘    │    └──────┬──────┘   │
     │            │           │           │          │
┌────┴────────────┴───────────┴───────────┴──────────┴────┐
│                     数据管理层 (src/data/)                  │
│         download.py  preprocess.py  dataset.py            │
└──────────────────────────────┬───────────────────────────┘
                               │
                    ChnSentiCorp 数据集
```

---

## 二、详细目录结构

```
Chinese-Sentiment-Analysis/
│
├── PROJECT_PLAN.md                 # 本规划书
├── README.md                       # 项目说明 + 运行指南
├── requirements.txt                # Python 依赖
├── config.yaml                     # 全局配置
├── .gitignore                      # Git 忽略规则
│
├── data/                           # 数据集目录
│   ├── raw/                        # 原始下载数据
│   └── processed/                  # 清洗后数据 (train/dev/test.csv)
│
├── configs/                        # 各模型配置文件
│   ├── svm.yaml
│   ├── textcnn.yaml
│   └── bert.yaml
│
├── src/                            # 源代码
│   ├── __init__.py
│   ├── data/                       # 数据管理模块
│   │   ├── download.py             # 数据集下载
│   │   ├── preprocess.py           # 数据清洗/划分
│   │   └── dataset.py              # Dataset 类封装
│   ├── models/                     # 算法模型模块
│   │   ├── __init__.py
│   │   ├── lexicon.py              # 情感词典 + 规则
│   │   ├── svm.py                  # TF-IDF + SVM
│   │   ├── textcnn.py              # TextCNN (PyTorch)
│   │   └── bert.py                 # BERT 微调
│   ├── training/                   # 训练脚本
│   │   ├── train_textcnn.py
│   │   └── train_bert.py
│   ├── evaluation/                 # 评价模块
│   │   ├── metrics.py              # 指标计算
│   │   ├── evaluate.py             # 统一评测入口
│   │   ├── confusion_matrix.py     # 混淆矩阵
│   │   └── error_analysis.py        # 错误案例分析
│   └── utils/                      # 工具函数
│       ├── seed.py                 # 随机种子
│       ├── logger.py               # 日志
│       └── config.py               # 配置加载
│
├── app/                            # Streamlit 原型系统
│   ├── main.py                     # 主入口
│   └── pages/
│       ├── dataset.py              # 数据集统计页面
│       ├── prediction.py           # 单文本预测页面
│       ├── comparison.py           # 多模型对比页面
│       └── analysis.py             # 错误分析页面
│
├── experiments/                    # 实验输出
│   ├── results/                    # 指标 CSV
│   ├── figures/                    # 图表 PNG
│   ├── logs/                       # 训练日志
│   └── predictions/                # 各模型预测结果
│
├── models/                         # 训练好的模型权重
│   ├── svm/
│   ├── textcnn/
│   └── bert/
│
├── reports/                        # 技术报告
│   └── technical_report.md
│
└── scripts/                        # 便捷脚本
    ├── run_all.py                  # 一键运行所有实验
    ├── train_all.py                # 一键训练所有模型
    └── evaluate_all.py             # 一键评测所有模型
```

---

## 三、各模块职责

### 3.1 src/data — 数据管理层

| 文件 | 职责 | 核心函数 |
|------|------|----------|
| download.py | 下载 ChnSentiCorp 数据集 | `download_chnsenticorp()` |
| preprocess.py | 清洗文本、去重、处理空值、划分 train/dev/test | `clean_text()`, `split_dataset()` |
| dataset.py | 封装 PyTorch Dataset，支持分词/编码 | `SentimentDataset`, `collate_fn` |

### 3.2 src/models — 算法模型模块

| 文件 | 职责 | 核心类/函数 |
|------|------|-------------|
| lexicon.py | 情感词典加载 + 规则打分（否定词、程度副词、转折词） | `LexiconClassifier` |
| svm.py | jieba 分词 + TF-IDF + LinearSVC 训练预测 | `SVMMulticlass` / `train_and_predict` |
| textcnn.py | PyTorch 实现 TextCNN 结构 | `TextCNN` (nn.Module) |
| bert.py | BERT 微调封装（基于 transformers） | `BertClassifier`, `train_bert()` |

### 3.3 src/training — 训练脚本

| 文件 | 职责 |
|------|------|
| train_textcnn.py | TextCNN 完整训练流程：数据加载 → 前向传播 → 损失计算 → 反向传播 → 验证集评估 → 保存最佳模型 → 绘制训练曲线 |
| train_bert.py | BERT 完整微调流程：tokenization → DataLoader → 训练循环 → 验证 → 保存 → 曲线 |

### 3.4 src/evaluation — 评价模块

| 文件 | 职责 | 核心函数 |
|------|------|----------|
| metrics.py | Accuracy, Precision, Recall, F1, Macro-F1 计算 | `compute_metrics()` |
| evaluate.py | 统一评测入口，调用四种方法生成预测并汇总指标 | `evaluate_all()` |
| confusion_matrix.py | 绘制四种模型的混淆矩阵热力图 | `plot_confusion_matrix()` |
| error_analysis.py | 提取错误样本，按错误类型（否定词/转折句/隐含情感）分类 | `analyze_errors()` |

### 3.5 src/utils — 工具函数

| 文件 | 职责 |
|------|------|
| seed.py | `set_seed(42)` 固定所有随机种子（random, numpy, torch） |
| logger.py | 统一 logging 配置，输出到控制台 + 文件 |
| config.py | YAML 配置加载 |

### 3.6 app/ — Streamlit 原型系统

| 页面 | 功能 |
|------|------|
| main.py | 首页：项目介绍 + 四种模型卡片 |
| dataset.py | 数据集统计：样本数、类别分布、直方图 |
| prediction.py | 输入一段中文评论 → 四种模型各自输出预测结果 + 置信度 |
| comparison.py | 四种模型对比：给定文本，并排显示所有方法的结果 |
| analysis.py | 错误案例浏览：从 experiments/predictions 加载真实错例 |

### 3.7 experiments/ — 实验输出

| 目录 | 内容 |
|------|------|
| results/metrics.csv | 四种方法的 Accuracy、Macro-F1、各指标 |
| figures/*.png | Accuracy 对比柱状图、混淆矩阵、训练曲线 |
| logs/train_*.log | TextCNN / BERT 训练日志 |
| predictions/*.csv | 各模型在测试集上的预测结果 (text, true_label, pred_label) |

---

## 四、依赖及版本建议

### 核心依赖

```yaml
# requirements.txt — 锁定版本，保证可复现
torch:          2.2.x+       # PyTorch (CPU 版)；GPU 版按 CUDA 版本选
transformers:   4.40.x+      # HuggingFace Transformers (BERT)
datasets:       2.18.x+      # HuggingFace Datasets (数据加载)
scikit-learn:   1.4.x+       # SVM、TF-IDF、评价指标
jieba:          0.42.1       # 中文分词
numpy:          1.26.x+
pandas:         2.2.x+
matplotlib:     3.8.x+       # 绘图
seaborn:        0.13.x+      # 混淆矩阵热力图
streamlit:      1.32.x+      # 原型系统
pyyaml:         6.0+         # YAML 配置
tqdm:           4.66+        # 进度条
```

### 安装命令
```bash
pip install -r requirements.txt
```

### GPU 可选安装
```bash
# CUDA 11.8 示例
pip install torch==2.2.2+cu118 torchvision==0.17.2+cu118 --index-url https://download.pytorch.org/whl/cu118
```

---

## 五、硬件要求

| 配置 | CPU | 内存 | GPU | 显存 | 硬盘 |
|------|-----|------|-----|------|------|
| **最低（仅词典+SVM）** | i5 / R5 | 8GB | 不需要 | — | 2GB |
| **推荐（含 TextCNN + BERT）** | i5 / R5 | 16GB | NVIDIA GTX 1060+ | 6GB | 15GB |
| **理想** | i7 / R7 | 32GB | RTX 3060+ | 12GB | 20GB |

### 无 GPU 时的降级方案
- BERT 使用 `bert-base-chinese`，Batch Size 改为 8，max_length 改为 128
- 训练 Epoch 减少到 2，使用梯度累积（`gradient_accumulation_steps=2`）模拟大 batch
- 如果 BERT CPU 跑太慢，可用 DistilBERT（`distilbert-base-chinese`），体积 1/3，速度约 2 倍

### 模型权重体积参考
| 模型 | 磁盘占用 |
|------|----------|
| bert-base-chinese | ~400MB |
| TextCNN (300d embed) | ~10MB |
| SVM + TF-IDF | ~5MB |

---

## 六、开发阶段安排

| 阶段 | 内容 | 预估工时 | 交付物 |
|------|------|----------|--------|
| **1. 环境搭建** | 创建文件、requirements.txt、config.yaml、.gitignore、src/utils/ 工具函数 | 1h | 环境可 pip install 成功，种子函数可用 |
| **2. 数据处理** | download.py 下载、preprocess.py 清洗划分、dataset.py 封装 | 2h | `data/processed/train.csv` 等三个文件 |
| **3. 情感词典** | lexicon.py：加载词典 + 否定/程度/转折规则 | 2h | 能跑通单条文本 → 输出 0/1 |
| **4. TF-IDF+SVM** | svm.py：jieba + TF-IDF + LinearSVC | 1h | 训练完成，测试集预测 |
| **5. TextCNN** | textcnn.py 模型 + train_textcnn.py 训练循环 | 4h | 训练曲线、模型权重保存、测试集预测 |
| **6. BERT 微调** | bert.py 封装 + train_bert.py 微调 | 4h (等 GPU) | 模型权重保存、测试集预测 |
| **7. 实验评价** | evaluate.py + metrics.py 统一评测所有方法 | 2h | `experiments/results/metrics.csv`、混淆矩阵 |
| **8. 错误分析** | error_analysis.py 抽取错误样本并分类 | 2h | 错误分析报告 + 可视化表格 |
| **9. Streamlit** | app/ 下 5 个页面 | 3h | `streamlit run app/main.py` 可启动 |
| **10. 技术报告** | technical_report.md 按学术论文结构撰写 | 8h | 完整报告 |
| **11. Git 发布** | 上传代码、整理 README、排除敏感文件 | 1h | Git 仓库可 clone 并复现 |
| **12. 答辩准备** | 演示脚本、PPT 大纲、可能问题 | 4h | 3~5 分钟演示 + 问答准备 |

**总计预估工时：34 小时**（不含 GPU 等待时间）

---

## 七、技术风险与解决方案

| 风险 | 概率 | 影响 | 解决方案 |
|------|------|------|----------|
| ChnSentiCorp 下载链接失效 | 中 | 高 | 备选：HuggingFace datasets `lxyuan/ChnSentiCorp` 或 `shuangsi/ChnSentiCorp`；或用 paddleNLP 内置 loader |
| bert-base-chinese 下载慢/失败 | 高 | 中 | 设置 `HF_ENDPOINT=https://hf-mirror.com` 使用镜像；或提前在有网环境下载好本地缓存 |
| BERT CPU 训练太慢（>30 min/epoch） | 高 | 中 | 用 Colab/Kaggle 免费 GPU；或换 DistilBERT |
| 显存不足（OOM） | 中 | 中 | 减小 Batch Size 到 8/4；max_length 从 256 降到 128；启用梯度累积；改用 gradient_checkpointing |
| jieba 分词效果差（专有名词/网络语） | 低 | 低 | ChnSentiCorp 都是普通评论，jieba 足够；可加载自定义词典补充 |
| SVM 预测效果不好 | 低 | 低 | 调参 C（正则化强度）；增加 ngram_range 到 (1,3)；或改用 LinearSVC |
| TextCNN 过拟合 | 中 | 低 | 增加 Dropout；早停（patience=3）；减小 filter 数量 |
| 情感词典词典不全导致判断偏差 | 中 | 低 | 结合 snownlp 的词典扩展；加入领域词（如"性价比""续航"） |
| Windows 下 streamlit 启动异常 | 低 | 低 | 升级 Python 到 3.9+；使用 `python -m streamlit run app/main.py` |
| 实验结果无法复现 | 低 | 高 | 所有随机种子固定为 42；记录依赖版本（requirements.txt pin 版本）；数据处理时保存随机划分的 index |

---

## 八、确认清单

开始编码前，请确认以下事项：

- [ ] 目录结构没问题
- [ ] 四种算法方案（词典/SVM/TextCNN/BERT）确认
- [ ] 硬件能跑 BERT（不行的话提前决定是否换 DistilBERT）
- [ ] 是否有网络下载依赖（没有的话需要提前离线准备）
- [ ] 开发阶段从阶段 1 开始

---

*请确认本规划后回复"开始阶段1"，我将按顺序执行。*
