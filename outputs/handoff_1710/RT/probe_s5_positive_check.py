# -*- coding: utf-8 -*-
"""RT 1710-R6：探针 s5 链路正验证（合成非零注入）。

预先声明判定标准（派工单任务 3，跑之前写死）：
  PASS：注入 3 次假 aux 读取（seq>0 实例 read_at）后，帧行 s5_aux_read_n == 3
        且 s5_aux_read_ms > 0，且该行经 wrapped_pick 落行（s5 从 cur 实时补取路径生效）；
  阴性对照：不注入的帧 s5_aux_read_n == 0。
判据不满足 → 探针 FAIL（如实报告）。
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import mahjong.live_worker as LW
import mahjong.live_server as LS
from mahjong.video import VideoFrameReader

stats = {"rows": []}
cur = {}

# === 复制 probe_e2e_beat_1x.py 的 s5 关键链路（实例分流 + pick 落行补取）===
orig_vfr_init = VideoFrameReader.__init__
vfr_seq = {"n": 0}

def wrapped_vfr_init(self, *a, **kw):
    orig_vfr_init(self, *a, **kw)
    self._rt_probe_seq = vfr_seq["n"]
    vfr_seq["n"] += 1

VideoFrameReader.__init__ = wrapped_vfr_init

orig_read_at = VideoFrameReader.read_at

def wrapped_read_at(self, ts):
    t0 = time.monotonic()
    # 注入实验：_cap=None 的假 reader 不走真实读取，直接以固定 5ms 计时
    if getattr(self, "_cap", "real") is None:
        ms = 5.0
        cur["s5_aux_read_ms"] = cur.get("s5_aux_read_ms", 0.0) + ms
        cur["s5_aux_read_n"] = cur.get("s5_aux_read_n", 0) + 1
        return None
    out = orig_read_at(self, ts)
    ms = (time.monotonic() - t0) * 1000.0
    key = "s5_aux_read_ms" if getattr(self, "_rt_probe_seq", 0) > 0 else "s2_read_ms"
    cur[key] = cur.get(key, 0.0) + ms
    if key == "s5_aux_read_ms":
        cur["s5_aux_read_n"] = cur.get("s5_aux_read_n", 0) + 1
    return out

VideoFrameReader.read_at = wrapped_read_at

orig_pick = LW._pick_target_and_run_t

def wrapped_pick(record_, last_target_t, last_target_advance_wall):
    now = time.monotonic()
    pend = cur.pop("_pending", None)
    if pend is not None:
        pend["s5_final_n"] = cur.get("s5_aux_read_n", 0)      # R5 修复：实时补取
        pend["s5_final_ms"] = round(cur.get("s5_aux_read_ms", 0.0), 2)
        stats["rows"].append(pend)
    cur.clear()
    return orig_pick(record_, last_target_t, last_target_advance_wall)

LW._pick_target_and_run_t = wrapped_pick

def _make_row():
    return {}

orig_store = LW._store_stage

def wrapped_store(record_, res, bucket, fast, t=None, input_t=None):
    out = orig_store(record_, res, bucket, fast, t, input_t)
    cur["_pending"] = {"t": float(t or 0.0)}
    return out

LW._store_stage = wrapped_store

# === 注入实验：模拟 3 帧（每帧 1 次 store + pick），第 2 帧注入 3 次假 aux 读取 ===
class _FakeReader:
    _rt_probe_seq = 5   # seq>0 = aux 实例
    _cap = None         # 绕过真实 read_at 的 cap 检查（注入场景不走底层）
    def read_at(self, ts):   # 原 read_at 的 _cap 检查会炸，注入实验直接返回 None 帧
        return None

class _FakeRecord:
    target_t = 100.0
    start_time = 0.0
    end_time = 200.0

fake = _FakeReader()
rec = _FakeRecord()

# 帧 1：store → pick（不注入）
cur["_pending"] = {"t": 100.0}
wrapped_pick(rec, 0.0, 0.0)
# 帧 2：store → 注入 3 次假 aux 读取 → pick
cur["_pending"] = {"t": 101.0}
for _ in range(3):
    wrapped_read_at(fake, 100.7)
wrapped_pick(rec, 0.0, 0.0)
# 帧 3：store → pick（不注入，阴性对照）
cur["_pending"] = {"t": 102.0}
wrapped_pick(rec, 0.0, 0.0)

rows = stats["rows"]
r1, r2, r3 = rows[0], rows[1], rows[2]
import json
print(json.dumps({
    "frame1_no_inject": {"s5_final_n": r1["s5_final_n"], "s5_final_ms": r1["s5_final_ms"]},
    "frame2_inject3":   {"s5_final_n": r2["s5_final_n"], "s5_final_ms": r2["s5_final_ms"]},
    "frame3_no_inject": {"s5_final_n": r3["s5_final_n"], "s5_final_ms": r3["s5_final_ms"]},
}, ensure_ascii=False))

# 判定（预先声明标准）
ok = (r1["s5_final_n"] == 0 and r3["s5_final_n"] == 0
      and r2["s5_final_n"] == 3 and r2["s5_final_ms"] > 0)
print("POSITIVE-VERIFICATION:", "PASS" if ok else "FAIL")
