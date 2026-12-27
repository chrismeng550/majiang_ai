# -*- coding: utf-8 -*-
"""手牌 HUD 展示顺序对齐纯函数（从 glasses.py 逐字搬出）。

仅包含 ``order_own_hand_for_display``，无 glasses 内部符号依赖；
由 ``mahjong.glasses`` re-export，既有导入路径与对象身份不变。
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence


def order_own_hand_for_display(
    own: Sequence[str],
    hand_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    prev_order: Optional[Sequence[str]] = None,
) -> list[str]:
    """手牌 HUD 展示顺序对齐（不改 ``own`` 多重集，只调整显示顺序）。

    规则（与 ``glasses_page.py`` 的 ``orderOwnHandForDisplay`` 逐字同逻辑）：
    - ``hand_rows`` 非空、行数 == ``len(own)`` 且每行带合法 ``box``（len>=4）：按框中心 x（左边界/索引破并列）
      从左到右排槽位，用 ``own`` 的多重集逐槽位分配：该行牌名在剩余多重集中则取它（同名牌按出现顺序稳定匹配），
      否则该槽位留空；空槽位最后按从左到右顺序用 ``own`` 中剩余的牌依次补齐（保证不丢牌、不重牌）。
    - 无框或张数不一致：保持 ``prev_order`` 里仍存在于 ``own`` 多重集中的牌及其顺序，剩余新增牌按 ``own`` 原顺序补尾；
      ``prev_order`` 为空时即 ``own`` 原顺序。
    """
    tl = [str(x) for x in (own or [])]
    n = len(tl)
    if n == 0:
        return []
    rows = list(hand_rows or [])
    prev = [str(x) for x in (prev_order or [])]
    usable = len(rows) == n
    if usable:
        for r in rows:
            b = r.get("box") if isinstance(r, Mapping) else None
            if not (isinstance(b, (list, tuple)) and len(b) >= 4):
                usable = False
                break
    if usable:
        keyed = []
        for i, r in enumerate(rows):
            b = r["box"]
            x0 = float(b[0])
            cx = (x0 + float(b[2])) / 2.0
            keyed.append((cx, x0, i, str(r.get("tile") or "")))
        keyed.sort(key=lambda t: (t[0], t[1], t[2]))
        pool = list(tl)
        out: list[Optional[str]] = [None] * n
        defer: list[int] = []
        for k, item in enumerate(keyed):
            t = item[3]
            if t in pool:
                pool.remove(t)
                out[k] = t
            else:
                defer.append(k)
        for k in defer:
            out[k] = pool.pop(0)
        return [str(x) for x in out if x is not None]

    rem: dict[str, int] = {}
    for t in tl:
        rem[t] = rem.get(t, 0) + 1
    kept: list[str] = []
    for t in prev:
        if rem.get(t, 0) > 0:
            kept.append(t)
            rem[t] -= 1
    rest: list[str] = []
    for t in tl:
        if rem.get(t, 0) > 0:
            rest.append(t)
            rem[t] -= 1
    res = kept + rest
    return res if len(res) == n else list(tl)
