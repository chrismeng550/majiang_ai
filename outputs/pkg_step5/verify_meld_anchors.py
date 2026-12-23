# -*- coding: utf-8 -*-
"""Step 5B-R2：用 owner_events_gt 的副露事件离线验证 _detect_melds 锚点建立情况（零 ONNX）。

- 40–100s / 280–320s：回放 replay_detection_cache.jsonl，记录过程中出现的 melds / pending_melds。
- 100–280s（120s/180s）：没有缓存帧，用 labels_v3 的该帧标注合成 3 帧稳定输入喂 TableMemory
  （确定性、无推理），验证碰/吃能否建立锚点。
输出 outputs/pkg_step5/meld_anchor_verify.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from mahjong.table_memory import TableMemory  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.tiles import BASIC_TILE_NAMES  # noqa: E402

GT = HERE / "owner_events_gt.jsonl"
CACHE = ROOT / "outputs" / "pkg_step4" / "replay_detection_cache.jsonl"
LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"
COPIES = {t: 4 for t in BASIC_TILE_NAMES}
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]


def _mem() -> TableMemory:
    return TableMemory(
        COPIES, turn_order=("我", "下家", "对家", "上家"), start_player="我",
        lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True,
        quality_weighting=True, live_tracking=True, live_turn_recovery=True,
        turn_recover_streak=2, assoc_margin=0.20, occlude_after=4,
        live_meld_turn=True, live_ambiguity_pass=True, origin_weak_mode=True,
        meld_zone_lookup=lambda b: meld_zone_of_box(b, 1920, 1080),
    )


def replay_cache() -> dict[str, list[tuple[float, dict]]]:
    recs = [json.loads(l) for l in CACHE.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = {"40-100s": [], "280-320s": []}
    for seg in out:
        mem = _mem()
        for r in recs:
            if r["seg"] != seg:
                continue
            t = float(r["t"])
            mem.update(t, r.get("rows") or [], fast=False, hand_tiles=HAND)
            out[seg].append((t, {
                "melds": [(m["player"], m["action"], m["tile"], float(m["t"]), bool(m["uncertain"]), m["source"])
                          for m in mem.melds],
                "pending": [(p["player"], p["tile"], float(p["t"]), list(p["track_ids"]))
                            for p in mem.pending_melds],
            }))
    return out


def synth_labels(t_target: float) -> list[dict]:
    """取 labels_v3 中 t_target 那一帧的所有桌面标注（排除我手牌），合成检测行。"""
    rows = [json.loads(l) for l in LABELS.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    frame_rows = [r for r in rows if abs(int(r["t_ms"]) / 1000.0 - t_target) <= 0.2 and r["zone"] != "我手牌"]
    out = []
    for r in frame_rows:
        cx, cy = float(r["cx"]), float(r["cy"])
        out.append({
            "tile": str(r["tile"]), "conf": 0.95,
            # 真实检测框约 110~140px 宽；这里按 100px 宽合成，避免空间聚类距离被框宽放大
            "box": [round(cx - 50, 1), round(cy - 25, 1), round(cx + 50, 1), round(cy + 25, 1)],
            "zone": str(r["zone"]), "det_conf": 0.9, "cls_conf": 0.9,
        })
    return out


def main() -> None:
    gt = [json.loads(l) for l in GT.read_text(encoding="utf-8").splitlines() if l.strip()]
    melds = [e for e in gt if e.get("meld")]
    cache = replay_cache()

    results = []
    for e in melds:
        t = float(e["t"])
        player, tile = e["player"], e["tile"]
        action = str(e.get("action") or "")
        hit_confirmed = None
        hit_pending = None
        if 40.0 <= t <= 100.0 or 280.0 <= t <= 320.0:
            seg = "40-100s" if t <= 100.0 else "280-320s"
            for tt, snap in cache[seg]:
                if tt < t - 1.0:
                    continue
                for m in snap["melds"]:
                    if m[0] == player and m[2] == tile and not m[4] and abs(m[3] - t) <= 12.0:
                        hit_confirmed = {"t": round(m[3], 2), "action": m[1], "source": m[5]}
                        break
                for p in snap["pending"]:
                    if p[0] == player and p[1] == tile and abs(p[2] - t) <= 12.0:
                        hit_pending = {"t": round(p[2], 2), "track_ids": p[3]}
                        break
                if hit_confirmed:
                    break
            method = "replay_cache"
        else:
            # 100-280s：合成该帧标注，喂 3 帧稳定输入
            rows = synth_labels(t)
            mem = _mem()
            for k in range(3):
                mem.update(t + k * 0.5, rows, fast=False, hand_tiles=HAND)
            for m in mem.melds:
                if m["player"] == player and m["tile"] == tile and not m["uncertain"]:
                    hit_confirmed = {"t": round(float(m["t"]), 2), "action": m["action"], "source": m["source"]}
            for p in mem.pending_melds:
                if p["player"] == player and p["tile"] == tile:
                    hit_pending = {"t": round(float(p["t"]), 2), "track_ids": p["track_ids"]}
            method = "synth_labels"
        anchor = "confirmed" if hit_confirmed else ("pending" if hit_pending else "none")
        results.append({
            "t": t, "player": player, "tile": tile, "action": action, "tiles": e.get("tiles"),
            "confidence": e.get("confidence"), "method": method,
            "anchor": anchor, "confirmed": hit_confirmed, "pending": hit_pending,
        })

    established = sum(1 for r in results if r["anchor"] != "none")
    strong = sum(1 for r in results if r["confidence"] == "high")
    strong_est = sum(1 for r in results if r["confidence"] == "high" and r["anchor"] != "none")
    out = {
        "meld_events": len(results),
        "anchor_established": established,
        "anchor_rate": round(established / max(len(results), 1), 3),
        "high_conf_events": strong,
        "high_conf_established": strong_est,
        "results": results,
    }
    (HERE / "meld_anchor_verify.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in results:
        print(f"{r['t']:7.3f} {r['player']} {r['action']:12s} {r['tile']} -> {r['anchor']:9s} "
              f"confirmed={r['confirmed']} pending={r['pending']} [{r['method']}]")
    print("established", established, "/", len(results), "high_conf", strong_est, "/", strong)


if __name__ == "__main__":
    main()
