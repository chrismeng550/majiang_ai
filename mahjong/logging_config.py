# -*- coding: utf-8 -*-
"""统一日志配置。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def setup_logging(level: str = "INFO", log_file: Optional[str | Path] = None) -> logging.Logger:
    """初始化根日志器，可选同时写入文件。"""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(path, encoding="utf-8"))
    numeric = getattr(logging, str(level).upper(), logging.INFO)
    logging.basicConfig(level=numeric, format=LOG_FORMAT, handlers=handlers, force=True)
    return logging.getLogger("mahjong")


def get_logger(name: str) -> logging.Logger:
    """获取模块日志器。"""
    return logging.getLogger(name)
