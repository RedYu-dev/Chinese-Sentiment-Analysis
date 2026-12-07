"""
数据集下载模块 —— ChnSentiCorp

支持三种获取方式（按优先级自动尝试）：
  1. HuggingFace Datasets (推荐)
  2. PaddleNLP
  3. 官方 zip 下载

用法:
    from src.data.download import download_chnsenticorp
    download_chnsenticorp("data/raw")
"""

import os
import zipfile
from typing import Optional

import pandas as pd

from src.utils.config import load_config, get_project_root
from src.utils.logger import get_logger

logger = get_logger(__name__)


def download_via_huggingface(save_dir: str) -> Optional[dict]:
    """
    方式 1: 使用 HuggingFace datasets 库加载

    返回原始 dict（包含 train/dev/test DataFrame），失败返回 None
    """
    try:
        from datasets import load_dataset
        cfg = load_config()
        hf_path = cfg["dataset"]["hf_path"]

        logger.info(f"[HF] 尝试从 HuggingFace 加载: {hf_path}")
        ds = load_dataset(hf_path)

        result = {}
        split_map = {
            "train": "train",
            "validation": "dev",
            "test": "test",
        }
        for hf_split, our_split in split_map.items():
            if hf_split in ds:
                df = ds[hf_split].to_pandas()
                # 统一列名: text / label
                cols = df.columns.tolist()
                # 找到文本列和标签列
                text_col = [c for c in cols if c != "label" and c != "labels"][0]
                label_col = "label" if "label" in cols else "labels"
                df = df.rename(columns={text_col: "text", label_col: "label"})
                df = df[["text", "label"]]
                result[our_split] = df
                logger.info(f"[HF] {our_split}: {len(df)} 条")

        return result if result else None

    except Exception as e:
        logger.warning(f"[HF] 加载失败: {e}")
        return None


def download_via_paddlenlp() -> Optional[dict]:
    """
    方式 2: 使用 PaddleNLP 内置 loader

    返回原始 dict（包含 train/dev/test DataFrame），失败返回 None
    """
    try:
        from paddlenlp.datasets import load_dataset as pp_load_dataset

        cfg = load_config()
        ds_name = cfg["dataset"]["paddlenlp"]

        logger.info(f"[Paddle] 尝试使用 PaddleNLP 加载: {ds_name}")
        train_ds, dev_ds, test_ds = pp_load_dataset(ds_name)

        def _to_df(ds):
            return pd.DataFrame(
                [{"text": ex["text"], "label": ex["label"]} for ex in ds]
            )

        return {
            "train": _to_df(train_ds),
            "dev": _to_df(dev_ds),
            "test": _to_df(test_ds),
        }

    except ImportError:
        logger.warning("[Paddle] paddlenlp 未安装")
        return None
    except Exception as e:
        logger.warning(f"[Paddle] 加载失败: {e}")
        return None


def _try_read_tsv(fpath: str) -> pd.DataFrame:
    """
    智能读取 TSV 文件，自动检测编码和 header
    ChnSentiCorp 格式: header = 'label\ttext_a', 编码 = utf-8
    """
    encodings = ["utf-8", "utf-8-sig", "gbk", "gb18030", "latin-1"]
    for enc in encodings:
        try:
            # 先尝试有 header 的情况
            df = pd.read_csv(fpath, sep="\t", encoding=enc)
            if "text" in df.columns and "label" in df.columns:
                return df[["text", "label"]]
            # 可能列名不同 (text_a / text_b)
            if "label" in df.columns:
                text_cols = [c for c in df.columns if c != "label"]
                if text_cols:
                    df = df.rename(columns={text_cols[0]: "text"})
                    return df[["text", "label"]]
        except Exception:
            continue

    # 兜底：无 header
    for enc in encodings:
        try:
            df = pd.read_csv(fpath, sep="\t", header=None, encoding=enc)
            if len(df.columns) >= 2:
                df = df.rename(columns={0: "label", 1: "text"})
                return df[["text", "label"]]
        except Exception:
            continue

    raise ValueError(f"无法读取文件: {fpath}")


def _safe_read_tsv(fpath: str) -> Optional[pd.DataFrame]:
    """读取 TSV 并尝试提取 label 列，失败或无 label 时返回 None"""
    try:
        df = _try_read_tsv(fpath)
        if _check_label_column(df):
            df["label"] = df["label"].astype(int)
            return df
        else:
            logger.info(f"[ZIP] {os.path.basename(fpath)} 无 label 列，跳过")
            return None
    except Exception as e:
        logger.warning(f"[ZIP] 读取 {os.path.basename(fpath)} 失败: {e}")
        return None


def download_via_zip(save_dir: str) -> Optional[dict]:
    """
    方式 3: 下载官方 zip 并手动解析（或复用已下载的）

    返回原始 dict（包含 train/dev/test DataFrame），某些 split 可能缺失（test 无 label）
    """
    try:
        import requests

        cfg = load_config()
        url = cfg["dataset"]["official_url"]

        os.makedirs(save_dir, exist_ok=True)

        def _read_all_tsv() -> dict:
            """扫描 save_dir 下所有 .tsv 文件"""
            result = {}
            for fname, key in [("train", "train"), ("dev", "dev"), ("test", "test")]:
                for root, _, files in os.walk(save_dir):
                    for f in files:
                        if f == f"{fname}.tsv":
                            fpath = os.path.join(root, f)
                            logger.info(f"[ZIP] 读取: {fpath}")
                            df = _safe_read_tsv(fpath)
                            if df is not None:
                                result[key] = df
                                logger.info(f"[ZIP] {key}: {len(df)} 条")
                            break
                    if key in result:
                        break
            return result

        # 尝试读取已有文件
        result = _read_all_tsv()

        # 如果 train 都没有，需要重新下载
        if "train" not in result:
            logger.info(f"[ZIP] 尝试从官方下载: {url}")
            zip_path = os.path.join(save_dir, "ChnSentiCorp.zip")
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            with open(zip_path, "wb") as f:
                f.write(resp.content)

            with zipfile.ZipFile(zip_path, "r") as z:
                z.extractall(save_dir)

            result = _read_all_tsv()

        # 至少要有 train 才算成功
        if "train" not in result:
            return None

        return result

    except ImportError:
        logger.warning("[ZIP] requests 未安装")
        return None
    except Exception as e:
        logger.warning(f"[ZIP] 下载失败: {e}")
        return None


def _handle_no_label_test(train_df: pd.DataFrame, dev_df: pd.DataFrame) -> dict:
    """
    官方 test.tsv 无标签，需要从 train + dev 重新划分 train/dev/test

    方案: 合并 train+dev (共 10346 条带标签)，按 8:1:1 分层划分
    """
    logger.info("[策略] test.tsv 无标签，从 train+dev 重新划分 train/dev/test")

    from sklearn.model_selection import train_test_split

    # 合并
    combined = pd.concat([train_df, dev_df], ignore_index=True)
    logger.info(f"合并后总数据: {len(combined)} 条")

    # 第一次划分: 80% train, 20% 剩余
    train, rest = train_test_split(
        combined, test_size=0.2, random_state=42, stratify=combined["label"]
    )
    # 第二次划分: 剩余中分 dev 和 test (各 10%)
    dev, test = train_test_split(
        rest, test_size=0.5, random_state=42, stratify=rest["label"]
    )

    result = {
        "train": train.reset_index(drop=True),
        "dev": dev.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }

    for k, df in result.items():
        logger.info(f"  {k}: {len(df)} 条 (正:{(df['label']==1).sum()} 负:{(df['label']==0).sum()})")

    return result


def _check_label_column(df: pd.DataFrame) -> bool:
    """检查 DataFrame 是否有 label 列"""
    return "label" in df.columns and not df["label"].isna().all()


def download_chnsenticorp(save_dir: Optional[str] = None) -> dict:
    """
    下载 ChnSentiCorp 数据集（自动尝试三种方式）

    Args:
        save_dir: 保存目录，None 则用 config.yaml 中的 data.raw_dir

    Returns:
        dict: {"train": DataFrame, "dev": DataFrame, "test": DataFrame}
    """
    if save_dir is None:
        cfg = load_config()
        save_dir = os.path.join(get_project_root(), cfg["data"]["raw_dir"])

    os.makedirs(save_dir, exist_ok=True)

    # 检查是否已存在有效缓存
    raw_cache_path = os.path.join(save_dir, "_raw_cache.parquet")
    if os.path.exists(raw_cache_path):
        import joblib
        cached = joblib.load(raw_cache_path)
        # 验证缓存有效性
        if all(_check_label_column(cached.get(k, pd.DataFrame())) for k in ["train", "dev", "test"]):
            logger.info(f"[Cache] 发现已缓存的完整数据: {raw_cache_path}")
            return cached
        else:
            logger.info("[Cache] 缓存不完整，重新加载")

    # 注意: download_via_zip 里 _try_read_tsv 已经做了 label 检查
    data = (
        download_via_huggingface(save_dir)
        or download_via_paddlenlp()
        or download_via_zip(save_dir)
    )

    if data is None:
        raise RuntimeError(
            "三种下载方式都失败了。请检查网络，或手动下载 ChnSentiCorp.zip "
            f"并解压到 {save_dir}"
        )

    # 检查各 split 是否都有 label
    all_have_labels = all(_check_label_column(data.get(k, pd.DataFrame())) for k in ["train", "dev", "test"])

    if not all_have_labels:
        logger.warning("某些 split 缺少 label 列，重新划分 train/dev/test")
        train_df = data.get("train", pd.DataFrame())
        dev_df = data.get("dev", pd.DataFrame())

        # 确保 train/dev 都有 label
        if not _check_label_column(train_df):
            raise RuntimeError("train split 缺少 label 列，无法处理")

        if not _check_label_column(dev_df):
            dev_df = pd.DataFrame()

        data = _handle_no_label_test(train_df, dev_df)

    # 统一列类型
    for split, df in data.items():
        df["label"] = df["label"].astype(int)
        df["text"] = df["text"].astype(str)

    # 缓存
    import joblib
    joblib.dump(data, raw_cache_path)
    logger.info(f"[Cache] 原始数据已缓存到 {raw_cache_path}")

    return data


if __name__ == "__main__":
    data = download_chnsenticorp()
    for split, df in data.items():
        print(f"\n[{split}] {len(df)} 条")
        print(df.head(3))
