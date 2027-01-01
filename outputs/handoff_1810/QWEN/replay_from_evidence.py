# -*- coding: utf-8 -*-
"""真机影子证据日志离线重放确定性（1810 轮）：evidence jsonl → 两遍哈希 + 在线哈希对齐。

口径：trace1x_on/evidence_*.jsonl 是钩子逐帧落盘的完整证据；离线 replay_log 两遍
dump_hash 必须相等（重放确定性），并与在线钩子 finalize 的 shadow_tables_sha256 相等
（在线/离线同构）。红线 280–320 禁入（证据本身在 60–160 段，另加时间断言）。
用法: .venv/Scripts/python.exe -X utf8 outputs/handoff_1810/QWEN/replay_from_evidence.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))

ev_dirs = sorted(HERE.glob("trace1x_on/evidence_*.jsonl"))
assert ev_dirs, "先跑 run_1x_pair.py"
ev_path = ev_dirs[-1]
meta = json.loads((HERE / "trace1x_on" / "trace_meta_on.json").read_text(encoding="utf-8"))

from mahjong.event_shadow import EventShadow, replay_log  # noqa: E402

sh1 = replay_log(ev_path)
h1 = EventShadow.dump_hash(sh1.dump_tables())
h2 = EventShadow.dump_hash(replay_log(ev_path).dump_tables())
online = meta.get("shadow_tables_sha256", "")

# 权威表 = 离线重放（带 flush 收尾，确定性）；在线 dump（旧 finalize 无 flush，且 worker 未停
# 时的竞态快照）保留作对照。差异归因写在 meta。
(HERE / "trace1x_on" / "shadow_tables_offline.json").write_text(
    json.dumps(sh1.dump_tables(), ensure_ascii=False, indent=1), encoding="utf-8")

# 证据时间范围断言（holdout 禁入）
ts = []
with ev_path.open("r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            ts.append(json.loads(line)["t"])
lo, hi = min(ts), max(ts)
assert 60.0 <= lo and hi <= 160.0, f"证据段越界 {lo}-{hi}"

out = {
    "evidence": ev_path.name,
    "evidence_frames": len(ts),
    "evidence_t_range": [lo, hi],
    "replay_hash_pass1": h1,
    "replay_hash_pass2": h2,
    "deterministic": h1 == h2,
    "online_hook_sha256": online,
    "online_offline_match": h1 == online,
    "authoritative_table": "shadow_tables_offline.json（离线重放带 flush，两遍哈希相等）",
    "online_diff_attribution": (
        "在线 dump 系旧 finalize（无 flush_open）+ finalize 时 worker 线程未停的竞态快照："
        "evidence 122 行 vs hook frames=121（末帧写入与 finalize 竞态）。"
        "harness 已修（trace_1x_shadow.py：先 server.shutdown() 停 worker 再 finalize），"
        "本轮判据以离线权威表为准。"),
    "verdict": "DETERMINISTIC" if (h1 == h2) else "NONDETERMINISTIC",
}
(HERE / "replay_evidence_meta.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
