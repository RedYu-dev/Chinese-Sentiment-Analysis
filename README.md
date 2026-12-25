# 中文文本情感分类与多模型对比

> 📦 **项目仓库**：<https://github.com/RedYu-dev/Chinese-Sentiment-Analysis>
>
> 模型权重不随仓库发布，首次运行请先按「运行流程」训练一次（缺失时系统会自动降级提示）。

基于 **ChnSentiCorp** 数据集的中文评论情感二分类（正面 / 负面）课程设计。
实现并对比四种技术路线：**情感词典规则、TF-IDF+SVM、TextCNN、BERT 微调**。

全部模型均在本地训练与推理，不依赖任何在线大模型 API。

---

## 实验结果（测试集 1028 条）

| 方法 | Accuracy | Macro-F1 | 推理延迟 |
|------|----------|----------|----------|
| TF-IDF + SVM | **87.45%** | **87.40%** | 0.48 ms/条 |
| BERT 微调 | **87.45%** | 87.36% | 102.03 ms/条（CPU） |
| TextCNN | 84.24% | 84.20% | 1.55 ms/条 |
| 情感词典 + 规则 | 71.30% | 70.86% | 0.52 ms/条 |

- 数据集划分：train 7464 / dev 1022 / test 1028（8:1:1 分层）
- 所有方法使用同一测试集、同一随机种子（4562413）
- BERT 训练环境：RTX 3050 Laptop 4GB，`batch_size=8`、`max_length=128`、3 epoch，约 10 分钟
- 详细结果见 `experiments/results/metrics_summary.csv` 与 `all_results.json`

### 主要结论

1. 小规模数据集上，特征工程 + 线性模型（SVM）综合表现最好且推理最快（0.48 ms/条）。
2. TextCNN 推理速度接近传统方法，但受限于数据规模，效果低于 SVM。
3. BERT 微调后测试集 Accuracy 与 SVM 持平（均 87.45%），Macro-F1 相差仅 0.05 个百分点，但推理成本高约两个数量级，说明 7.4k 训练样本尚未充分释放预训练模型的优势。
4. BERT 对小数据集随机初始化较敏感：换种子（42 → 4562413）后 Macro-F1 波动约 1.4 个百分点，而 SVM 与词典方法完全稳定，TextCNN 波动约 0.3 个百分点。
5. 四模型共同的最大错误来源是**隐含情感**（占错误样本 38%–46%）；情感词典方法的最大问题是**转折句**（41.7%）。
6. 测试集中存在纯数字、极短文本等标注噪声样本，四种模型均无法正确判断。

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

# 2. TextCNN 训练（CPU 约 60 分钟，GPU 约 3–6 分钟）
venv\Scripts\python.exe -m src.training.train_textcnn

# 3. BERT 微调（GPU 约 10 分钟；4GB 显存可运行）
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

- 所有实验固定随机种子 4562413，配置文件与代码版本一并提交。
- `models/` 目录不纳入 Git（BERT 权重约 390 MB），按上述流程重新训练即可复现。
- 评测结果、图表、错误样本均随仓库提交，可用于结果核对。
- 硬件不同（CPU / GPU、显存大小）只影响训练耗时，不影响固定种子下的指标趋势。
