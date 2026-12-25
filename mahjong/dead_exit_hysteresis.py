# -*- coding: utf-8 -*-
"""死牌「消失迟滞」视图防闪烁器（D2，2026-12-25）。

## 它解决什么
HUD「未归属」栏里的弃牌会闪现/闪没：一条已显示的死牌因为本帧被过滤器挡掉（遮挡/低置信/去重）
而消失，下一帧又塞回来。视觉上就是牌在闪。本模块只在**视图出口**做一件事：

> **只延迟摘除，绝不锁死牌名、绝不阻断真新牌进入。**

## 规则（与任务约定一一对应）
1. 条目身份键：优先 `track_id`；没有时用 `seq`；再没有时用「量化后的框中心」。
2. 条目在本帧**有**对应输入行 → 输出的 `tile`/`box` **完全跟随当前输入行**（`name_mode` 恒为 `follow`）。
   本模块没有任何「记住旧牌名」的路径，因此不可能重演 sticky/锁名方案「锁错就永久挂着」的失败
   （主会话实测：label_mode="sticky" 稠密 P 崩到 0.27、Top1 0.39；锁名+只增不删 P 0.22）。
3. 条目在本帧**缺失**且距最后观测 ≤ `exit_grace_s` → 暂存上一次的 `tile`/`box` 继续显示（不闪没）。
4. 缺失超过 `exit_grace_s` → 真正从输出摘除，并忘记该条目；若之后再出现，按「新条目」重新入列。
5. 顺序：条目按**首次入列顺序**排列（既有相对顺序不变、新条目只追加尾部、迟滞保活项留在原位，
   绝不插到别人前面）。
6. 反重复：被保活的条目若其位置本帧已被**另一个身份**的输入行占据（中心距 ≤ `handover_px`），
   说明牌位已易主 → 旧条目立即退位（不叠加成两条重复行），真新牌不被阻断。
7. `enabled=False` 时 `step()` 原样返回输入的浅拷贝（一键回退，零副作用）。
8. `enter_min_frames` 默认 1：新条目立即进（不延迟真新牌）。设为 ≥2 可用来压掉单帧误检，
   但代价是真新牌晚出现，属于副作用需单列评估，不作为默认。

纯 Python、无全局状态、单实例对应单视频流；不依赖 cv2/numpy/ONNX，可离线回放与单测。
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping

__all__ = ["DeadExitHysteresis"]


def _box_center(box: Any) -> tuple[float, float] | None:
    try:
        if box is None or len(box) < 4:
            return None
        return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)
    except (TypeError, ValueError):
        return None


class _Item:
    __slots__ = ("key", "tile", "box", "seq", "first_t", "last_seen_t", "appear", "included",
                 "order", "out_index", "tpl", "last_state")

    def __init__(self, key: Any, tile: str, box: Any, seq: Any, t: float, tpl: dict | None = None) -> None:
        self.key = key
        self.tile = tile
        self.box = box
        self.seq = seq
        self.first_t = t
        self.last_seen_t = t
        self.appear = 1
        self.included = False
        self.order = -1
        self.out_index = 0
        self.tpl = tpl or {}
        self.last_state = str((tpl or {}).get("track_state") or (tpl or {}).get("status") or "")


class DeadExitHysteresis:
    """死牌视图消失迟滞（只延迟摘除，不锁牌名、不挡新牌）。"""

    def __init__(
        self,
        exit_grace_s: float = 0.45,
        enter_min_frames: int = 1,
        enabled: bool = True,
        handover_px: float = 45.0,
        pos_key_cell_px: float = 25.0,
        hold_min_hits: int = 1,
        hold_states: tuple[str, ...] | None = None,
    ) -> None:
        self.exit_grace_s = max(0.0, float(exit_grace_s))
        self.enter_min_frames = max(1, int(enter_min_frames))
        self.enabled = bool(enabled)
        self.handover_px = max(0.0, float(handover_px))
        self.pos_key_cell_px = max(1.0, float(pos_key_cell_px))
        # 保活收紧（可选）：只保「至少观测过 hold_min_hits 帧」且「最后一次观测状态在白名单内」的条目，
        # 避免把单帧幽灵/已被判定外推位置的行强行留在牌河（那正是精确率下降的来源）。
        self.hold_min_hits = max(1, int(hold_min_hits))
        self.hold_states = tuple(hold_states) if hold_states else None
        self._items: dict[Any, _Item] = {}
        self._order_next = 0
        self._last_t: float | None = None
        self._stats = {
            "calls": 0, "present": 0, "held": 0, "removed_after_grace": 0,
            "entered": 0, "handover_retired": 0, "enter_delayed": 0, "untracked_rows": 0,
        }

    # ------------------------------------------------------------------ helpers
    def _key_of(self, row: Mapping[str, Any]) -> Any:
        tid = row.get("track_id")
        if isinstance(tid, (int, float)) and int(tid) > 0:
            return ("tid", int(tid))
        seq = row.get("seq")
        if isinstance(seq, (int, float)) and int(seq) > 0:
            return ("seq", int(seq))
        c = _box_center(row.get("box"))
        if c is not None:
            cell = self.pos_key_cell_px
            return ("pos", round(c[0] / cell), round(c[1] / cell))
        return None

    def _copy(self, row: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(row)
        return out

    # --------------------------------------------------------------------- api
    def reset(self) -> None:
        self._items.clear()
        self._order_next = 0
        self._last_t = None
        for k in self._stats:
            self._stats[k] = 0

    def stats(self) -> dict[str, Any]:
        return dict(self._stats)

    def step(self, t: float, rows: list[dict]) -> list[dict]:
        """吃进本帧「视图链已过滤后」的行，返回防闪屏后的行列表（浅拷贝，不改输入对象）。"""
        if not self.enabled:
            return [dict(r) for r in (rows or ())]

        try:
            now = float(t)
        except (TypeError, ValueError):
            now = self._last_t if self._last_t is not None else 0.0
        if self._last_t is not None and now < self._last_t - 1e-6:
            # 时间回退（拖进度条/重开）：迟滞状态失效，直接重来，绝不拿旧保活糊新画面
            self._items.clear()
            self._order_next = 0
        self._last_t = now
        self._stats["calls"] += 1

        present: dict[Any, dict[str, Any]] = {}
        passthrough: list[dict[str, Any]] = []
        for r in rows or ():
            if not isinstance(r, Mapping):
                continue
            key = self._key_of(r)
            if key is None:
                passthrough.append(self._copy(r))   # 无法定身份的行：原样透出，绝不吞
                self._stats["untracked_rows"] += 1
                continue
            if key in present:
                # 同一帧同身份重复行：保留置信更高的那条作为证据来源
                old = present[key]
                if float(r.get("conf") or 0.0) > float(old.get("conf") or 0.0):
                    present[key] = self._copy(r)
                continue
            present[key] = self._copy(r)

        # 1) 在场的条目：牌名/位置一律跟随当前输入（不锁名）
        for key, row in present.items():
            self._stats["present"] += 1
            item = self._items.get(key)
            if item is None:
                item = _Item(key, str(row.get("tile") or ""), list(row.get("box") or []), row.get("seq"), now, row)
                self._items[key] = item
            else:
                item.tile = str(row.get("tile") or "")
                item.box = list(row.get("box") or [])
                item.seq = row.get("seq", item.seq)
                item.last_seen_t = now
                item.appear += 1
                item.tpl = row
                item.last_state = str(row.get("track_state") or row.get("status") or "")
            if not item.included:
                if item.appear >= self.enter_min_frames:
                    item.included = True
                    item.order = self._order_next
                    self._order_next += 1
                    self._stats["entered"] += 1
                else:
                    self._stats["enter_delayed"] += 1

        # 2) 缺席的条目：宽限期内保活（用最后一次观测的牌名与位置），超期或不满足保活收紧条件则摘除
        grace = self.exit_grace_s
        for key in [k for k in list(self._items.keys()) if k not in present]:
            item = self._items[key]
            if now - item.last_seen_t <= grace and item.appear >= self.hold_min_hits:
                if self.hold_states is None or str(item.last_state or "") in self.hold_states:
                    self._stats["held"] += 1
                    continue
            del self._items[key]
            self._stats["removed_after_grace"] += 1

        # 3) 在场行按视图链给定的原顺序输出（因此 grace=0 时严格等价直通），并记录输出位置
        out: list[dict[str, Any]] = []
        held_items: list[_Item] = []
        for key, row in present.items():
            item = self._items[key]
            if not item.included:
                continue   # enter_min_frames 门槛未到：本帧先不显示，下一帧继续累计
            out.append(row)
            item.out_index = len(out) - 1
        for key, item in self._items.items():
            if key in present or not item.included:
                continue
            held_items.append(item)

        # 4) 反重复：保活项的位置若已被别的在场行占据，则旧身份退位（不叠成两条，也不挡真新牌）
        if held_items and self.handover_px > 0:
            centers = [_box_center(r.get("box")) for r in out]
            keep: list[_Item] = []
            for item in held_items:
                hc = _box_center(item.box)
                occupied = hc is not None and any(
                    pc is not None
                    and abs(pc[0] - hc[0]) <= self.handover_px
                    and abs(pc[1] - hc[1]) <= self.handover_px
                    for pc in centers
                )
                if occupied:
                    self._items.pop(item.key, None)
                    self._stats["handover_retired"] += 1
                else:
                    keep.append(item)
            held_items = keep

        # 5) 保活行插回它上一次所在的位置（升序插入，索引随插入自然后移；不会插到别人前面）
        for item in sorted(held_items, key=lambda it: it.out_index):
            row = dict(item.tpl)          # 保留原行全部字段（det_conf/status/source/seq…）
            row.update({
                "tile": item.tile,
                "box": list(item.box),
                "first_t": item.first_t,
                "held": True,             # 视图层诊断标记：本帧未实测，靠迟滞保活
                "held_age_s": round(now - item.last_seen_t, 3),
            })
            out.insert(max(0, min(item.out_index, len(out))), row)

        # 6) 无法定身份的行放最后（绝不吞数据），然后刷新每条身份的输出位置
        out.extend(passthrough)
        pos_by_key: dict[Any, int] = {}
        for i, r in enumerate(out):
            k = self._key_of(r)
            if k is not None and k not in pos_by_key:
                pos_by_key[k] = i
        for key, item in self._items.items():
            if key in pos_by_key:
                item.out_index = pos_by_key[key]
        return out
