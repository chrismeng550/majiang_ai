# -*- coding: utf-8 -*-
"""允许通过 ``python -m mahjong`` 调用命令行工具。"""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
