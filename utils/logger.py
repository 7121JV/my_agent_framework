"""
日志配置

特性：
  - 同时输出到控制台（彩色）和滚动文件
  - 日志级别由 settings.log_level 控制
  - 使用 get_logger(__name__) 获取子 logger，无需重复配置
"""
from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path


def _setup_root_logger(log_level: str, log_file: Path) -> None:
    """初始化根 logger（仅执行一次）。"""
    root = logging.getLogger()
    if root.handlers:
        return  # 已初始化，跳过

    root.setLevel(log_level)
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台 handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)
    root.addHandler(console_handler)

    # 文件 handler（按大小滚动，最多保留 5 个备份）
    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.handlers.RotatingFileHandler(
        filename=log_file,
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """
    获取命名 logger。

    用法：
        from utils.logger import get_logger
        logger = get_logger(__name__)
    """
    # 延迟导入避免循环依赖
    from config.settings import settings  # noqa: PLC0415

    _setup_root_logger(settings.log_level, settings.log_file)
    return logging.getLogger(name)
