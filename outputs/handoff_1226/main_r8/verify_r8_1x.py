# -*- coding: utf-8 -*-
"""主线 r8 1x 端到端验证（真实用户标记回放 + 临时 learning_dir 完全隔离写库）。

两跑（顺序，safe_lock 保护）：
  A_before: MAHJONG_HAND_BACK_GATE=0, MAHJONG_UNOWNED_INCLUDE_MARKED=0（模拟修复前）
  B_after:  生产默认（手牌绿背门开 + owner off 未归属包含 marked 行）

每跑使用干净 GameDocument + SYNC_MODE register_session（自动回放学习库 12 条用户标记），
learning_dir 指向临时复制的 corrections.db/regions（所有自动保存只写临时副本）。
逐帧按生产 _glasses_payload 的实时分支逻辑构造 auto（含 6s 内最完整手牌窗口）与 analysis_at(t)。
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs/handoff_1226"))

import mahjong.live_server as LS  # noqa: E402
import mahjong.glasses as G  # noqa: E402
from safe_lock import safe_lock  # noqa: E402
from mahjong.game_io import GameDocument  # noqa: E402
from mahjong.learning import load_mark_events  # noqa: E402
from mahjong.live import LiveAnalysisSession  # noqa: E402
from mahjong.rules import load_rules  # noqa: E402

OUT = ROOT / "outputs/handoff_1226/main_r8"
VIDEO = str((ROOT / "data/uploads/麻将素材1.mp4").resolve())
START, DUR = 38.0, 34.0


def run_once(tag: str, env_overrides: dict[str, str]) -> dict:
    # 清理可能残留的相关 env
    for k in ("MAHJONG_HAND_BACK_GATE", "MAHJONG_UNOWNED_INCLUDE_MARKED"):
        os.environ.pop(k, None)
    os.environ.update(env_overrides)

    tmp_ldir = OUT / f"_tmp_ldir_{tag}"
    if tmp_ldir.exists():
        shutil.rmtree(tmp_ldir)
    tmp_ldir.mkdir(parents=True)
    shutil.copy2(ROOT / "data/learning/corrections.db", tmp_ldir / "corrections.db")
    if (ROOT / "data/learning/regions").exists():
        shutil.copytree(ROOT / "data/learning/regions", tmp_ldir / "regions")

    rules = load_rules(str(ROOT / "config/hainan_rules.json"))
    doc = GameDocument.create_new(rules, video={"path": VIDEO, "name": "麻将素材1.mp4"})
    # 复刻 register_session 的 SYNC_MODE 标记回放（只写内存 doc，不落盘）
    for ev in load_mark_events(VIDEO, rules, learning_dir=str(tmp_ldir)):
        doc.add_event(ev)
    analysis_sess = LiveAnalysisSession(doc, start_time=START, end_time=START + DUR + 40, mode=LS.SYNC_MODE, video_name="麻将素材1.mp4")
    rec = LS.LiveSessionRecord(
        session_id=f"r8_{tag}", video_path=VIDEO, start_time=START, end_time=START + DUR + 40,
        doc=doc, mode=LS.SYNC_MODE, video_name="麻将素材1.mp4", analysis=analysis_sess,
        auto_enabled=True, auto_status="warming", target_t=START, learning_dir=str(tmp_ldir),
    )
    n_marks_in_doc = sum(1 for e in rec.doc.events if getattr(e, "confirmed", True))
    print(f"[{tag}] marks replayed into doc.events: {n_marks_in_doc}, status={rec.auto_status}", flush=True)

    w = threading.Thread(target=LS._auto_worker, args=(rec,), daemon=True)
    t0 = time.monotonic()
    w.start()
    while rec.auto_status in ("warming", "off") and time.monotonic() - t0 < 90:
        time.sleep(0.05)
    assert rec.auto_status == "running", f"engine not ready: {rec.auto_status} {rec.auto_error}"

    t_play0 = time.monotonic()
    stop_ev = threading.Event()

    def pump():
        while not stop_ev.is_set():
            rec.target_t = START + (time.monotonic() - t_play0)
            time.sleep(0.03)

    threading.Thread(target=pump, daemon=True).start()

    samples = []
    last_sig = None
    while time.monotonic() - t_play0 < DUR:
        with rec.auto_lock:
            res = dict(rec.auto_result) if rec.auto_result else None
            history = [dict(h) for h in rec.auto_history]
        if res and res.get("ok"):
            it = float(res.get("input_t") if res.get("input_t") is not None else (res.get("t") or 0.0))
            sig = (round(it, 2), len(res.get("table_history") or []))
            if sig != last_sig:
                t_view = START + (time.monotonic() - t_play0)
                # 复刻 _glasses_payload 实时分支
                auto = dict(res)
                if abs(t_view - float(res.get("t", -99.0))) <= LS.AUTO_STALE_TOL:
                    best = None
                    for h in history:
                        if abs(float(h.get("t", -99.0)) - float(res.get("t", 0.0))) <= 6.0:
                            if best is None or (len(h.get("hand_tiles") or []), h.get("hand_conf", 0.0)) > (
                                len(best.get("hand_tiles") or []), best.get("hand_conf", 0.0)
                            ):
                                best = h
                    hand_locked = bool(rec.hand_lock is not None and getattr(rec.hand_lock, "locked", False))
                    if (not hand_locked) and best and len(best.get("hand_tiles") or []) > len(auto.get("hand_tiles") or []):
                        auto["hand_tiles"] = list(best.get("hand_tiles") or [])
                        auto["hand"] = list(best.get("hand") or [])
                        auto["hand_conf"] = float(best.get("hand_conf") or 0.0)
                        auto["hand_from_t"] = best.get("t")
                    auto["hand_locked"] = hand_locked
                try:
                    analysis = rec.analysis.analysis_at(t_view)
                except Exception:
                    analysis = {}
                with contextlib.suppress(Exception):
                    vw = G.build_glasses_view(
                        rec.doc, rules, analysis, [], t_view, rec.meta(),
                        auto_result=auto, owner_enabled=False,
                    )
                    unowned = [x["tile"] for x in (vw["rivers"].get("未归属", {}).get("ordered") or [])]
                    own_view = list(vw.get("own_hand") or [])
                    le = vw.get("latest_event")
                    le_player = str((le or {}).get("player") or "") if isinstance(le, dict) else ""
                    le_text = str((le or {}).get("text") or "") if isinstance(le, dict) else ""
                    samples.append({
                        "wall_t": round(t_view, 3), "input_t": round(it, 3),
                        "hand_tiles": list(auto.get("hand_tiles") or []),
                        "hand_rows_n": len(auto.get("hand") or []),
                        "own_view": own_view, "hand_locked": bool(auto.get("hand_locked")),
                        "unowned": unowned, "n_hist": len(res.get("table_history") or []),
                        "n_marked_hist": sum(1 for r in (res.get("table_history") or []) if r.get("marked")),
                        "n_table_vis": len(res.get("table") or []),
                        "latest_player": le_player, "latest_text": le_text,
                        "table_tiles": [str(r.get("tile")) for r in (auto.get("table") or []) if not r.get("meld")],
                    })
                    last_sig = sig
        time.sleep(0.02)
    stop_ev.set()
    rec.auto_stop.set()
    w.join(timeout=8)

    # 汇总指标
    def near(lo, hi):
        return [s for s in samples if lo <= s["wall_t"] <= hi]

    early = near(39.0, 41.75)  # 纯绿背扣手期（离线逐 0.25s 核实 41.75s 前全扣着，42.0s 起玩家摊牌）
    mid = near(63.0, 69.0)     # 标记 63.499 北风绑定活跃期（截图 67.2）
    metrics = {
        "n_samples": len(samples),
        "marks_in_doc": n_marks_in_doc,
        "early_39_44_5_n": len(early),
        "early_hand_nonempty_frac": (sum(1 for s in early if s["own_view"]) / len(early)) if early else None,
        "early_example_hand": [s["own_view"] for s in early if s["own_view"]][:5],
        "mid_63_69_n": len(mid),
        "mid_unowned_nonempty_frac": (sum(1 for s in mid if s["unowned"]) / len(mid)) if mid else None,
        "mid_unowned_lt_marked_count": sum(1 for s in mid if len(s["unowned"]) < s["n_marked_hist"]),
        "latest_player_nonempty_n": sum(1 for s in samples if s["latest_player"]),
        "sample_67": next((s for s in samples if 66.8 <= s["wall_t"] <= 67.6 and s["unowned"]), None),
        "sample_40": next((s for s in samples if 40.3 <= s["wall_t"] <= 40.8), None),
    }
    (OUT / f"verify_1x_{tag}.json").write_text(
        json.dumps({"metrics": metrics, "samples": samples}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    shutil.rmtree(tmp_ldir, ignore_errors=True)
    print(f"[{tag}] metrics: {json.dumps(metrics, ensure_ascii=False)}", flush=True)
    return metrics


def main():
    res_a = run_once("A_before", {"MAHJONG_HAND_BACK_GATE": "0", "MAHJONG_UNOWNED_INCLUDE_MARKED": "0"})
    res_b = run_once("B_after", {})
    (OUT / "verify_1x_summary.json").write_text(
        json.dumps({"A_before": res_a, "B_after": res_b}, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    with safe_lock("main_r8_verify_1x", 600):
        main()
