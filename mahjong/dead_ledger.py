# -*- coding: utf-8 -*-
"""增量死牌账本（DeadLedger）门面。

纯等价拆分后仅 re-export，实现位于：
- ``dead_ledger_models``：``DeadLedgerConfig`` / ``_Candidate`` / ``_DeadRow`` / 几何与投票权重纯函数；
- ``dead_ledger_engine``：``DeadLedger`` 引擎 + ``filter_dead_history_rows`` / ``dedup_near_history_rows``。

范式：打过且没人要的牌就是「死牌」；准确识别入帐后不再重新识别，
后续每帧只做「当前观测 vs 已记录死牌锚点」的增量差集，只处理新增候选。

死牌四不变（自动过程永不违反）：
  1. 不改名：已入帐 DEAD 的 tile 永不被后续观测/置信度/refresh/reid 改写；
  2. 不删除：漏检、遮挡、手牌带扫过、镜头移动都不自动删除；
  3. 不换序：入帐时分配单调递增永不复用的 seq，snapshot() 永远按 seq 升序；
  4. 不被副本上限/去重顶掉：同牌达 copies_limit 后新候选标 overflow 留候选池自然淘汰。

唯一人工通道：user_fix(ledger_id, tile=..., remove=...)。
本模块纯 Python 逻辑，不调用任何视觉模型。
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .table_memory import warp_box
from .table_regions import meld_zone_of_box
from .dead_ledger_models import (
    DeadLedgerConfig, _Candidate, _DeadRow, _NO_NAME,
    _center, _dist, _box_w, _row_vote_weight,
)
from .dead_ledger_engine import (
    DeadLedger, filter_dead_history_rows, dedup_near_history_rows,
    filter_dead_history_rows_keep, _install_occluded_keep,
)
