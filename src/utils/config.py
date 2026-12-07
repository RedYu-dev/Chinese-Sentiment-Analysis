"""
YAML 配置加载工具

用法:
    from src.utils.config import load_config
    cfg = load_config("config.yaml")
    print(cfg["seed"])
"""

import os
from typing import Any, Dict

import yaml


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """
    加载 YAML 配置文件

    Args:
        config_path: 相对或绝对路径，相对路径会自动基于项目根目录解析

    Returns:
        配置字典
    """
    if not os.path.isabs(config_path):
        # 基于项目根目录（包含 config.yaml 的目录）
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        config_path = os.path.join(project_root, config_path)

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    return cfg


def get_project_root() -> str:
    """返回项目根目录的绝对路径"""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
