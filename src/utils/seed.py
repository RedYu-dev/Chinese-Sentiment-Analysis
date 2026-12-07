"""
固定随机种子工具 —— 保证实验可复现

用法:
    from src.utils.seed import set_seed
    set_seed(42)
"""

import random
import os
import numpy as np


def set_seed(seed: int = 42) -> None:
    """
    固定所有随机种子

    Args:
        seed: 随机种子值
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # PyTorch (可选导入)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    print(f"[seed] All random seeds set to {seed}")
