# -*- coding: utf-8 -*-
"""B1：TableMemory 离线确定性验证（同输入 N 次重放，账本是否逐字节一致）。

- 输入固定：outputs/pkg_live/cache_dyn_40_100_s3_v5.pkl（每帧 {t, rows}）
- 构造参数：完全复用生产 _ensure_table_memory（规则 hainan_mahjong，默认全开）
- 离线禁用：reid 回查（lookup_track_fix→None）、手牌证据（cache 无 hand 行）
- 两层实验：
  1) inproc  —— 同一进程连跑 N 次（排除 hash 种子影响，测内部随机/浮点/顺序）
  2) crossproc —— 独立子进程各跑一次（生产等价环境，测跨进程可复现性）
     另加 PYTHONHASHSEED=0 对照组，检验 dict/set 迭代序是否是抖动来源
用法：python b1_determinism.py inproc   |   python b1_determinism.py once
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "outputs" / "pkg_live" / "cache_dyn_40_100_s3_v5.pkl"
VIDEO = ROOT / "data" / "uploads" / "麻将素材1.mp4"
OUT = ROOT / "outputs" / "handoff_1226" / "B_stab" / "out"
N_INPROC = 12
N_CROSS = 8


class _StubDoc:
    setup = {"dealer": "我"}

    def __init__(self, rules):
        self._rules = rules

    def effective_rules(self):
        return self._rules


def _norm_rows(rows):
    """账本快照规范化：只留可比字段，box 保留 1 位小数。"""
    out = []
    for r in rows or []:
        out.append({
            "tile": str(r.get("tile") or ""),
            "zone": str(r.get("zone") or ""),
            "first_t": round(float(r.get("first_t") or 0.0), 3),
            "box": [round(float(x), 1) for x in (r.get("box") or [])[:4]],
            "confirmed": bool(r.get("confirmed")),
            "tentative": bool(r.get("tentative")),
            "locked": bool(r.get("locked")),
        })
    return out


def _h(rows):
    return hashlib.md5(json.dumps(rows, ensure_ascii=False, sort_keys=False).encode("utf-8")).hexdigest()[:12]


def replay_once():
    """完整重放缓存序列，返回 [(frame_t, rows_hash), ...]。"""
    import mahjong.live_server as LS

    # 离线禁用 reid 回查（它需要视频抽帧+分类模型，属重活范畴）
    LS.lookup_track_fix = lambda *a, **k: None

    from mahjong.glasses import load_ruleset_config
    from mahjong.live_server import LiveSessionRecord, _ensure_table_memory

    rules = load_ruleset_config("hainan_mahjong")
    learning_dir = tempfile.mkdtemp(prefix="b1_learn_")
    try:
        rec = LiveSessionRecord(session_id="b1", video_path=str(VIDEO), start_time=40.0,
                                end_time=100.0, doc=_StubDoc(rules), mode="doc",
                                video_name=VIDEO.name, analysis=None)
        rec.learning_dir = learning_dir
        memory = _ensure_table_memory(rec)
        frames = pickle.load(open(CACHE, "rb"))
        snaps = []
        for f in frames:
            t = float(f["t"])
            memory.update(t, f.get("rows") or [], motion=None, fast=False)
            snaps.append((t, _h(_norm_rows(memory.rows())), len(memory.rows())))
        return snaps
    finally:
        shutil.rmtree(learning_dir, ignore_errors=True)


def compare(snaps_a, snaps_b):
    for (ta, ha, na), (tb, hb, nb) in zip(snaps_a, snaps_b):
        if ha != hb:
            return {"diverge_t": ta, "n_a": na, "n_b": nb}
    return None


def run_inproc():
    runs = []
    for i in range(N_INPROC):
        snaps = replay_once()
        runs.append(snaps)
        print(f"inproc#{i} final_hash={snaps[-1][1]} n={snaps[-1][2]}", flush=True)
    base = runs[0]
    diffs = []
    for i, snaps in enumerate(runs[1:], 1):
        d = compare(base, snaps)
        if d:
            diffs.append({"run": i, **d})
    result = {
        "mode": "inproc", "n": N_INPROC,
        "all_identical": not diffs,
        "divergences": diffs,
        "final_hashes": sorted({s[-1][1] for s in runs}),
        "t78_hashes": sorted({min(s, key=lambda x: abs(x[0] - 78.0))[1] for s in runs}),
    }
    (OUT / "b1_inproc.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


def run_crossproc():
    results = {"seed_random": [], "seed_fixed0": []}
    env_base = dict(os.environ)
    for i in range(N_CROSS):
        env = dict(env_base)  # 默认 PYTHONHASHSEED=random
        r = subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "once"],
                           capture_output=True, text=True, env=env, timeout=600)
        line = (r.stdout or "").strip().splitlines()
        results["seed_random"].append(line[-1] if line else f"ERR:{r.returncode}")
        print("cross random", i, results["seed_random"][-1][:120], flush=True)
    for i in range(4):
        env = dict(env_base)
        env["PYTHONHASHSEED"] = "0"
        r = subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "once"],
                           capture_output=True, text=True, env=env, timeout=600)
        line = (r.stdout or "").strip().splitlines()
        results["seed_fixed0"].append(line[-1] if line else f"ERR:{r.returncode}")
        print("cross seed0", i, results["seed_fixed0"][-1][:120], flush=True)
    (OUT / "b1_crossproc.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


def run_once():
    snaps = replay_once()
    t78 = min(snaps, key=lambda x: abs(x[0] - 78.0))
    print(json.dumps({"final": snaps[-1][1], "n_final": snaps[-1][2],
                      "t78": t78[1], "n_t78": t78[2]}, ensure_ascii=False))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "inproc"
    OUT.mkdir(parents=True, exist_ok=True)
    if mode == "inproc":
        run_inproc()
    elif mode == "cross":
        run_crossproc()
    else:
        run_once()
