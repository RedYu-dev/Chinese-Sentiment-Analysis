"""
Streamlit 原型系统 —— 中文情感分类

运行:
    streamlit run app/main.py

页面导航:
  - 首页: 项目介绍
  - 数据集统计: 样本分布
  - 单文本预测: 输入评论，四种模型各给预测
  - 多模型对比: 同一文本并排对比
  - 实验结果: 汇总指标
  - 错误分析: 真实错例展示
"""

import json
import os
import sys

# 把项目根目录加入 path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import streamlit as st
import pandas as pd
import numpy as np

from src.utils.config import load_config, get_project_root
from src.data.preprocess import load_processed

# 中文字体（避免图表中文乱码）
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

st.set_page_config(
    page_title="中文情感分类系统",
    page_icon="🎯",
    layout="wide",
)


# ================================================================
# 缓存 —— 避免重复加载
# ================================================================
@st.cache_resource
def load_models():
    """加载所有模型（带缓存）"""
    from src.models.lexicon import LexiconClassifier
    from src.models.svm import SVMMulticlass

    models = {}

    # 情感词典
    models["lexicon"] = LexiconClassifier()

    # SVM
    svm = SVMMulticlass()
    svm_path = os.path.join(get_project_root(), "models", "svm", "model.pkl")
    if os.path.exists(svm_path):
        svm.load(svm_path)
    else:
        data = load_processed()
        svm.fit(data["train"]["text"].tolist(), data["train"]["label"].tolist())
    models["svm"] = svm

    return models


@st.cache_data
def load_data():
    """加载数据集"""
    return load_processed()


@st.cache_resource
def load_textcnn_model():
    """加载 TextCNN 最佳模型（CPU 推理，带缓存）"""
    import torch
    from src.models.textcnn import TextCNN
    from src.data.dataset import PAD_TOKEN

    root = get_project_root()
    ckpt = torch.load(
        os.path.join(root, "models", "textcnn", "best_model.pt"),
        map_location="cpu", weights_only=False,
    )
    tcfg = ckpt["config"]
    model = TextCNN(
        vocab_size=len(ckpt["vocab"]),
        num_classes=2,
        embedding_dim=tcfg["embedding_dim"],
        filter_sizes=tcfg["filter_sizes"],
        num_filters=tcfg["num_filters"],
        dropout=tcfg["dropout"],
        padding_idx=ckpt["vocab"][PAD_TOKEN],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return ckpt["vocab"], tcfg, model


@st.cache_resource
def load_bert_model():
    """加载本地微调的 BERT（不联网，带缓存）"""
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    bert_dir = os.path.join(get_project_root(), "models", "bert")
    tokenizer = AutoTokenizer.from_pretrained(bert_dir)
    model = AutoModelForSequenceClassification.from_pretrained(bert_dir)
    model.eval()
    return tokenizer, model


def check_missing_models():
    """检查模型文件是否已生成（模型不入库，需本地训练），返回缺失清单"""
    root = get_project_root()
    missing = []
    if not os.path.exists(os.path.join(root, "models", "textcnn", "best_model.pt")):
        missing.append(("TextCNN", "python -m src.training.train_textcnn"))
    if not os.path.isdir(os.path.join(root, "models", "bert")):
        missing.append(("BERT", "python -m src.training.train_bert"))
    return missing


def predict_textcnn(texts, vocab, tcfg, model):
    import torch
    from src.data.dataset import TextDataset

    ds = TextDataset(texts, [0] * len(texts), vocab, max_length=tcfg["max_length"])
    with torch.no_grad():
        logits = model(ds.input_ids)
    return logits.argmax(dim=-1).tolist()


def predict_textcnn_proba(texts, vocab, tcfg, model):
    """返回 [P(负面), P(正面)] 列表，用于展示打分过程"""
    import torch
    from src.data.dataset import TextDataset

    ds = TextDataset(texts, [0] * len(texts), vocab, max_length=tcfg["max_length"])
    with torch.no_grad():
        logits = model(ds.input_ids)
    return torch.softmax(logits, dim=-1).tolist()


def predict_bert(texts, tokenizer, model, max_len):
    import torch

    enc = tokenizer(texts, max_length=max_len, truncation=True,
                    padding=True, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits
    return logits.argmax(dim=-1).tolist()


def predict_bert_proba(texts, tokenizer, model, max_len):
    """返回 [P(负面), P(正面)] 列表，用于展示打分过程"""
    import torch

    enc = tokenizer(texts, max_length=max_len, truncation=True,
                    padding=True, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits
    return torch.softmax(logits, dim=-1).tolist()


# ================================================================
# 首页
# ================================================================
def show_home():
    st.title("🎯 中文文本情感分类系统")
    st.markdown("""
    ### 基于 ChnSentiCorp 数据集的多模型对比实验

    本系统实现了 **四种不同技术路线** 的中文情感分类方法：

    | 方法 | 技术路线 | 特点 |
    |------|----------|------|
    | **情感词典 + 规则** | 规则方法 | 无需训练、可解释性强、但依赖词典覆盖度 |
    | **TF-IDF + SVM** | 传统机器学习 | 特征工程 + 统计学习、效果稳定 |
    | **TextCNN** | 深度学习 | 卷积神经网络、自动学习特征 |
    | **BERT 微调** | 预训练语言模型 | 迁移学习、算力需求大、小数据集上需谨慎调参 |

    ---

    ### 📂 数据集信息

    - **ChnSentiCorp**：中文情感分析经典数据集
    - 来源：携程、淘宝等平台的用户评论
    - 标签：1=正面  0=负面
    - 已按 8:1:1 分层划分为 train/dev/test

    ---

    ### 📖 使用说明

    请在左侧导航栏选择功能页面：
    - **数据集统计** — 查看数据分布
    - **单文本预测** — 输入一段评论，四种方法分别预测
    - **实验结果** — 查看统一评测指标
    - **错误分析** — 查看典型错误案例
    """)


# ================================================================
# 数据集统计
# ================================================================
def show_dataset():
    st.title("📊 数据集统计")

    data = load_data()

    col1, col2, col3 = st.columns(3)
    for col, split in zip([col1, col2, col3], ["train", "dev", "test"]):
        df = data[split]
        pos = (df["label"] == 1).sum()
        neg = (df["label"] == 0).sum()
        col.metric(f"{split}", f"{len(df)} 条", f"正:{pos} 负:{neg}")

    st.subheader("标签分布")
    split = st.selectbox("选择数据集", ["train", "dev", "test"])
    df = data[split]

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.bar(["负面(0)", "正面(1)"], [(df["label"]==0).sum(), (df["label"]==1).sum()],
           color=["#ff6b6b", "#51cf66"])
    ax.set_ylabel("数量")
    ax.set_title(f"{split} 标签分布")
    st.pyplot(fig)

    st.subheader("文本长度分布")
    df["text_len"] = df["text"].str.len()
    # 数据中存在极少数超长文本（最长数万字），直接把全量范围画进直方图会把主体压缩成一根柱子，
    # 因此按 P99.5 截断显示范围，并单独说明被截断的超长样本数量
    upper = max(int(df["text_len"].quantile(0.995)), 20)
    clipped = df.loc[df["text_len"] <= upper, "text_len"]
    n_outlier = len(df) - len(clipped)

    col1, col2, col3 = st.columns(3)
    col1.metric("平均长度", f"{df['text_len'].mean():.1f} 字")
    col2.metric("长度中位数", f"{df['text_len'].median():.0f} 字")
    col3.metric("最长文本", f"{df['text_len'].max()} 字")

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(clipped, bins=60, color="#339af0", edgecolor="white")
    ax.set_xlabel("字符数")
    ax.set_ylabel("样本数")
    ax.set_title(f"{split} 文本长度分布（显示范围 ≤ {upper} 字）")
    st.pyplot(fig)
    if n_outlier:
        st.caption(
            f"注：另有 {n_outlier} 条超长文本（> {upper} 字）未画入区间，"
            f"占 {n_outlier / len(df) * 100:.2f}%。"
        )

    st.subheader("样本预览")
    st.dataframe(df.head(10), width="stretch")


# ================================================================
# 单文本预测
# ================================================================
def show_prediction():
    st.title("🔮 单文本预测")

    models = load_models()

    missing = check_missing_models()
    if missing:
        st.warning("检测到以下模型文件尚未生成，系统会降级为只展示已就绪模型的预测：")
        for name, cmd in missing:
            st.markdown(f"- **{name}**：请先运行 `{cmd}`")
        st.caption("模型文件不随仓库发布，完整流程见 README「快速开始」一节。")

    # 示例文本（点击后自动填入并直接预测）
    examples = [
        "这款手机性价比很高，拍照也清晰",
        "电池续航太差了，一天充三次电都不够用",
        "画面还行，但是音质一般，性价比不高",
        "不是不好用，只是太贵了",
        "这个价格对得起这个性能",
    ]

    if "pred_text" not in st.session_state:
        st.session_state["pred_text"] = examples[0]
    if "auto_predict" not in st.session_state:
        st.session_state["auto_predict"] = False

    def _use_example(ex):
        # 回调在本次 rerun 开始前执行，输入框会用新值渲染，无需点第二次
        st.session_state["pred_text"] = ex
        st.session_state["auto_predict"] = True

    st.caption("快速示例（点击自动填入并预测）")
    for row_start in (0, 3):
        cols = st.columns(3)
        for j, ex in enumerate(examples[row_start:row_start + 3]):
            cols[j].button(
                ex[:12] + "…",
                key=f"example_{row_start + j}",
                help=ex,
                on_click=_use_example,
                args=(ex,),
                use_container_width=True,
            )

    text = st.text_area(
        "请输入中文评论：",
        key="pred_text",
        height=100,
        placeholder="例如：这款手机性价比很高，拍照也清晰",
    )

    col1, col2 = st.columns([1, 3])
    auto = st.session_state.pop("auto_predict", False)
    if col1.button("🚀 开始预测", type="primary") or auto:
        if not text.strip():
            st.warning("请输入文本")
        else:
            # 情感词典
            label_lex, score_lex = models["lexicon"].predict_with_score(text)

            # SVM
            label_svm = models["svm"].predict([text])[0]
            proba_svm = models["svm"].predict_proba([text])[0]
            svm_explain = models["svm"].explain(text)

            # TextCNN / BERT（各自独立判断是否已训练）
            tc_ready = all(name != "TextCNN" for name, _ in missing)
            bert_ready = all(name != "BERT" for name, _ in missing)
            proba_tc = proba_bert = None
            label_tc = label_bert = None
            if tc_ready:
                vocab, tcfg, textcnn = load_textcnn_model()
                proba_tc = predict_textcnn_proba([text], vocab, tcfg, textcnn)[0]
                label_tc = int(max(range(2), key=lambda i: proba_tc[i]))
            if bert_ready:
                tokenizer, bert = load_bert_model()
                cfg = load_config()
                proba_bert = predict_bert_proba([text], tokenizer, bert, cfg["bert"]["max_length"])[0]
                label_bert = int(max(range(2), key=lambda i: proba_bert[i]))

            def fmt(label):
                if label is None:
                    return "⚪ 未训练"
                return "🟢 正面" if label == 1 else "🔴 负面"

            # 各模型结果
            cols = st.columns(4)
            with cols[0]:
                st.metric("情感词典", fmt(label_lex), f"score={score_lex:+.2f}")
            with cols[1]:
                st.metric("TF-IDF+SVM", fmt(label_svm))
            with cols[2]:
                st.metric("TextCNN", fmt(label_tc))
            with cols[3]:
                st.metric("BERT", fmt(label_bert))

            # 可用模型的一致性提示
            votes = [v for v in (label_lex, label_svm, label_tc, label_bert) if v is not None]
            n_pos = sum(1 for v in votes if v == 1)
            if n_pos == len(votes):
                st.success(f"{len(votes)} 个可用模型一致判定为正面")
            elif n_pos == 0:
                st.success(f"{len(votes)} 个可用模型一致判定为负面")
            else:
                st.warning(f"模型判断不一致：{n_pos} 票正面 / {len(votes) - n_pos} 票负面")

            # ---------------- 四种模型的打分过程 ----------------
            with st.expander("📖 情感词典打分过程"):
                analysis = models["lexicon"].analyze_text(text)
                st.write(f"最终分数：**{analysis['score']:+.3f}**（超过阈值判为正面）")
                rows = []
                for d in analysis["details"]:
                    if d["contribution"] != 0 or d["is_negation"] or d["is_degree"]:
                        rows.append({
                            "token": d["token"],
                            "贡献": round(d["contribution"], 3),
                            "正面词": "是" if d["is_pos"] else "",
                            "负面词": "是" if d["is_neg"] else "",
                            "否定": "是" if d["is_negation"] else "",
                            "程度副词": "是" if d["is_degree"] else "",
                        })
                if rows:
                    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                else:
                    st.caption("文本中未命中任何情感词，分数为 0")

            with st.expander("📈 TF-IDF + SVM 打分过程"):
                st.write(f"决策函数值：**{svm_explain['decision']:+.4f}**（> 0 判为正面）")
                st.write(f"Sigmoid 置信度：正面 {proba_svm[1]:.2%} ／ 负面 {proba_svm[0]:.2%}")
                col_p, col_n = st.columns(2)
                with col_p:
                    st.caption("→ 正面贡献 Top 特征")
                    if svm_explain["positive"]:
                        st.dataframe(
                            pd.DataFrame(svm_explain["positive"], columns=["特征", "贡献"]),
                            width="stretch", hide_index=True,
                        )
                    else:
                        st.caption("无")
                with col_n:
                    st.caption("→ 负面贡献 Top 特征")
                    if svm_explain["negative"]:
                        st.dataframe(
                            pd.DataFrame(svm_explain["negative"], columns=["特征", "贡献"]),
                            width="stretch", hide_index=True,
                        )
                    else:
                        st.caption("无")

            with st.expander("🧠 TextCNN 打分过程"):
                if proba_tc is None:
                    st.info("TextCNN 模型未训练，运行 `python -m src.training.train_textcnn` 后可使用。")
                else:
                    st.progress(
                        float(proba_tc[1]),
                        text=f"正面 {proba_tc[1]:.2%}　负面 {proba_tc[0]:.2%}",
                    )
                    st.caption("Softmax 层输出的正/负面概率，概率更高的一类为最终判定。")

            with st.expander("🤖 BERT 打分过程"):
                if proba_bert is None:
                    st.info("BERT 模型未训练，运行 `python -m src.training.train_bert` 后可使用。")
                else:
                    st.progress(
                        float(proba_bert[1]),
                        text=f"正面 {proba_bert[1]:.2%}　负面 {proba_bert[0]:.2%}",
                    )
                    st.caption("Softmax 层输出的正/负面概率，概率更高的一类为最终判定。")

    st.caption("提示：修改上方文本后点击「开始预测」即可重新判定。")


# ================================================================
# 实验结果
# ================================================================
def show_results():
    st.title("📈 实验结果")

    result_dir = os.path.join(get_project_root(), "experiments", "results")
    metrics_path = os.path.join(result_dir, "metrics_summary.csv")

    if os.path.exists(metrics_path):
        df = pd.read_csv(metrics_path)
        st.dataframe(df, width="stretch")

        # 指标对比图
        fig_dir = os.path.join(get_project_root(), "experiments", "figures")
        comp_path = os.path.join(fig_dir, "accuracy_macro_f1_comparison.png")
        if os.path.exists(comp_path):
            st.image(comp_path, caption="Accuracy / Macro-F1 对比", width="stretch")

        st.info("💡 运行 `python -m src.evaluation.evaluate` 更新评测结果")
    else:
        st.warning("实验结果不存在，请先运行：`python -m src.evaluation.evaluate`")


# ================================================================
# 错误分析
# ================================================================
def show_error_analysis():
    st.title("🔍 错误案例分析")

    pred_dir = os.path.join(get_project_root(), "experiments", "predictions")

    available = []
    for fname in os.listdir(pred_dir):
        if fname.startswith("errors_") and fname.endswith(".csv"):
            available.append(fname[len("errors_"):-len(".csv")])

    if not available:
        st.warning("还没有错误分析结果，请先运行评测脚本")
        return

    model = st.selectbox("选择模型", available)
    df = pd.read_csv(os.path.join(pred_dir, f"errors_{model}.csv"))

    stats_path = os.path.join(pred_dir, f"error_stats_{model}.json")
    if os.path.exists(stats_path):
        with open(stats_path, "r", encoding="utf-8") as f:
            total = json.load(f)["total"]
    else:
        total = len(pd.read_csv(os.path.join(get_project_root(), "data", "processed", "test.csv")))
    col1, col2 = st.columns(2)
    col1.metric("测试集总样本数", total)
    col2.metric("错误数 / 错误率", f"{len(df)} / {len(df) / total * 100:.1f}%")

    type_map = {
        "negation": "否定词",
        "conjunctive": "转折句",
        "implicit": "隐含情感",
        "other": "其他",
    }
    df["类型"] = df["error_type"].map(type_map).fillna("其他")

    st.subheader("按错误类型统计")
    counts = df["类型"].value_counts()
    st.dataframe(counts.rename("错误数").to_frame(), width="stretch")

    show_types = st.multiselect(
        "筛选错误类型", list(type_map.values()), default=list(type_map.values())
    )

    for t in show_types:
        sub = df[df["类型"] == t]
        st.markdown(f"### {t}（{len(sub)} 条）")
        for _, row in sub.head(10).iterrows():
            true = "正面" if row["true_label"] == 1 else "负面"
            pred = "正面" if row["pred_label"] == 1 else "负面"
            st.markdown(f"- `真实={true}` `预测={pred}`　{str(row['text'])[:80]}")


# ================================================================
# 主入口
# ================================================================
def main():
    st.sidebar.title("🧭 导航")
    page = st.sidebar.radio(
        "功能页面",
        ["🏠 首页", "📊 数据集统计", "🔮 单文本预测", "📈 实验结果", "🔍 错误分析"],
    )

    if page == "🏠 首页":
        show_home()
    elif page == "📊 数据集统计":
        show_dataset()
    elif page == "🔮 单文本预测":
        show_prediction()
    elif page == "📈 实验结果":
        show_results()
    elif page == "🔍 错误分析":
        show_error_analysis()


if __name__ == "__main__":
    main()
