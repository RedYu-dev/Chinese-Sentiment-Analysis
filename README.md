# 中文文本情感分类与多模型对比

> 📦 **项目仓库**：<https://github.com/RedYu-dev/Chinese-Sentiment-Analysis>
>
> 模型权重不随仓库发布，首次运行请先按「运行流程」训练一次（缺失时系统会自动降级提示）。

基于 **ChnSentiCorp** 数据集的中文评论情感二分类（正面 / 负面）课程设计。
实现并对比四种技术路线：**情感词典规则、TF-IDF+SVM、TextCNN、BERT 微调**。

全部模型均在本地训练与推理，不依赖任何在线大模型 API。

---

## 实验结果（测试集 793 条，清洗去噪后）

数据预处理：剔除 1190 条纯数字/符号噪声样本（11.5%），划分前对全量数据全局去重 1220 条，最终 train/dev/test = 6340 / 793 / 793，跨集重叠为 0。

| 方法 | Accuracy | Macro-F1 | 推理延迟 |
|------|----------|----------|----------|
| BERT 微调 | **92.81%** | **92.79%** | 108.75 ms/条（CPU） |
| TF-IDF + SVM | 89.79% | 89.77% | 0.53 ms/条 |
| TextCNN | 87.39% | 87.36% | 1.60 ms/条 |
| 情感词典 + 规则 | 77.05% | 77.00% | 0.54 ms/条 |

- 数据集划分：train 6340 / dev 793 / test 793（8:1:1 分层；划分种子 42，训练种子 4562413）
- 所有方法使用同一测试集、零跨集重叠、同一训练随机种子（4562413）
- BERT 训练环境：RTX 3050 Laptop 4GB，`batch_size=8`、`max_length=128`、梯度累积 2 步、3 epoch，约 8.2 分钟
- 详细结果见 `experiments/results/metrics_summary.csv` 与 `all_results.json`

### 主要结论

1. 清洗去噪后 BERT 微调精度最优（Accuracy 92.81%、Macro-F1 92.79%），比 SVM 高约 3.0 个百分点；预训练模型的优势在干净数据上得以体现。
2. TF-IDF + SVM 是最强传统基线（89.79%），推理仅 0.53 ms/条，比 BERT 快约 200 倍，是资源受限场景的首选。
3. TextCNN 推理速度接近传统方法（1.60 ms/条），但在 6.3k 训练样本上出现过拟合，精度（87.39%）未超过 SVM。
4. 情感词典 + 规则可解释性强但覆盖不足（77.05%）；阈值在验证集上搜索得 1.00（验证 Macro-F1 0.7590），测试集不参与调参。
5. 转折句是 SVM、TextCNN 与词典方法共同的最大错误来源（占错误样本 39.5%–48.9%）；BERT 的错误重心转向否定结构（40.4%）。
6. 与清洗前的对照实验相比，去噪与全局去重使四种方法 Macro-F1 分别提升 3.84、2.37、3.16、5.43 个百分点，并使 BERT 与 SVM 的排序从"接近并列"变为"BERT 领先 3.0 个百分点"。对照数据见 `experiments/results/all_results_before_noise_filter.json`。
7. 极短文本（如"酒店房间"）不含显式情感词，属于数据边界情况，四种模型均难以判断。

---

## 项目结构

```
Chinese-Sentiment-Analysis/
├── config.yaml                  # 全局配置（数据、模型、训练参数）
├── requirements.txt
├── data/
│   ├── raw/                     # 原始数据
│   └── processed/               # 处理后 train/dev/test.csv
├── src/
│   ├── data/                    # 下载、预处理、Dataset 封装
│   ├── models/                  # lexicon / svm / textcnn
│   ├── training/                # train_textcnn.py / train_bert.py
│   ├── evaluation/              # 指标、混淆矩阵、错误分析、统一评测
│   └── utils/                   # 配置、日志、随机种子
├── app/main.py                  # Streamlit 原型系统
├── scripts/
│   ├── check_app.py             # Streamlit 页面冒烟测试
│   └── check_env.py             # 环境自检
├── experiments/
│   ├── results/                 # 指标 CSV / JSON
│   ├── figures/                 # 对比图、混淆矩阵、训练曲线
│   └── predictions/             # 预测结果、错误样本
├── models/                      # 训练好的模型（不入库，需重新生成）
└── reports/                     # 技术报告
```

---

## 环境准备

Python 3.9+，建议使用独立虚拟环境（避免污染系统环境）。

```powershell
python -m venv venv
venv\Scripts\python.exe -m pip install --upgrade pip

# GPU 版 PyTorch（CUDA 12.1，按显卡驱动选择对应版本）
venv\Scripts\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 其余依赖（transformers 需 < 5，兼容 torch 2.5）
venv\Scripts\python.exe -m pip install "transformers>=4.46,<5" "tokenizers>=0.20,<0.22"
venv\Scripts\python.exe -m pip install datasets scikit-learn jieba numpy pandas matplotlib seaborn streamlit pyyaml tqdm requests
```

国内下载 BERT 建议使用镜像（本项目已配置）：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:HF_HOME = "D:\hf-cache"      # 避免占用 C 盘
```

---

## ⚠️ 首次运行须知：模型需在本地训练

模型文件（约 410 MB）不随仓库发布。克隆后需按下方流程训练一次；训练前原型系统仍可启动：

- **情感词典**：无需模型，直接可用
- **TF-IDF+SVM**：缺少权重时会用训练集自动重训（约数秒），也可由评测脚本生成
- **TextCNN / BERT**：显示「⚪ 未训练」并提示对应训练命令，不会报错崩溃

只做结果核对时，仓库已包含全部预测结果、指标 CSV 与图表，可直接查看 `experiments/`。

---

## 运行流程

```powershell
# 0. 环境自检
venv\Scripts\python.exe scripts\check_env.py

# 1. 数据准备（下载 + 清洗 + 划分）
venv\Scripts\python.exe -m src.data.preprocess

# 2. TextCNN 训练（GPU 约 1 分钟）
venv\Scripts\python.exe -m src.training.train_textcnn

# 3. BERT 微调（GPU 约 8.2 分钟；4GB 显存可运行）
venv\Scripts\python.exe -m src.training.train_bert

# 4. 统一评测（词典 + SVM + 读取 TextCNN/BERT 预测）
venv\Scripts\python.exe -m src.evaluation.evaluate

# 5. 启动原型系统
venv\Scripts\python.exe -m streamlit run app\main.py
```

原型系统页面：首页 / 数据集统计 / 单文本预测（四模型对比）/ 实验结果 / 错误分析。

---

## 关键配置（config.yaml）

| 配置项 | 值 | 说明 |
|--------|-----|------|
| `seed` | 4562413 | 全局随机种子 |
| `svm.tfidf.max_features` | 20000 | TF-IDF 特征上限 |
| `textcnn.batch_size` | 32 | TextCNN 批大小 |
| `textcnn.max_length` | 256 | 序列截断长度 |
| `bert.batch_size` | 8 | 受 4GB 显存限制 |
| `bert.max_length` | 128 | 降低显存与耗时 |
| `bert.gradient_accumulation_steps` | 2 | 有效批大小 16 |

---

## 复现说明

- 数据划分固定随机种子 42，模型训练固定随机种子 4562413，配置文件与代码版本一并提交。
- `models/` 目录不纳入 Git（BERT 权重约 390 MB），按上述流程重新训练即可复现。
- 评测结果、图表、错误样本均随仓库提交，可用于结果核对。
- 硬件不同（CPU / GPU、显存大小）只影响训练耗时，不影响固定种子下的指标趋势。
