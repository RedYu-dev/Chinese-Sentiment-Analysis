"""
统一日志配置工具

用法:
    from src.utils.logger import get_logger
    logger = get_logger(__name__, log_file="train.log")
    logger.info("hello")
"""

import logging
import os
import sys
from datetime import datetime
from typing import Optional


def get_logger(
    name: str = "main",
    log_file: Optional[str] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """
    获取统一格式的 logger

    Args:
        name: logger 名称，通常传 __name__
        log_file: 日志文件路径，None 则只输出到控制台
        level: 日志级别

    Returns:
        配置好的 Logger
    """
    logger = logging.getLogger(name)

    # 避免重复添加 handler
    if logger.handlers:
        return logger

    logger.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台 handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件 handler（可选）
    if log_file:
        os.makedirs(os.path.dirname(log_file) if os.path.dirname(log_file) else ".", exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_timestamp() -> str:
    """返回当前时间戳字符串，用于文件命名"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")
