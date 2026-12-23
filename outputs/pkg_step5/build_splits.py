# -*- coding: utf-8 -*-
"""R7-HY-A 任务3：按“整段视频 + 整场牌局（时间间隔>5min 断场）”输出 train/val/test 划分清单。

口径：
  - 原视频 + 素材2 可训：按整场牌局（相邻时间戳间隔 > GAP_S=300s 断场）切分，
    整场不拆散地分配到 train/val/test（按整场序号轮转：末场→test、倒数第二场→val、其余→train）。
  - 素材3 默认全进 test（视角鲁棒集，含过肩/斜侧机位，camera=unknown 待确认）。
  - 时间戳来源：现有标注帧（labels_v3 + batch1/2/3）与 dump_video 生成的 manifest.csv。
  - 不猜测机位、不预测标签，只做机械划分。

输出：outputs/pkg_step5/splits.json
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "pkg_step5"
AN = ROOT / "outputs" / "pkg_annot"
GAP_S = 300.0  # 5min 断场

VIDEOS = {
    "orig": "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4",
    "v2": "第一视角打麻将素材2.mp4",
    "v3": "第一视角打麻将素材3.mp4",
}
LABEL_SOURCES = [
    AN / "labels_v3.jsonl",
    AN / "review" / "batch1_labels.jsonl",
    AN / "review" / "batch2_labels.jsonl",
    AN / "review" / "batch3_labels.jsonl",
]
MANIFESTS = {
    "v2": OUT / "dump_v2_manifest.csv",
    "v3": OUT / "dump_v3_manifest.csv",
}


def timestamps_for(key: str) -> list[float]:
    ts: set[float] = set()
    if key == "orig":
        for p in LABEL_SOURCES:
            if not p.exists():
                continue
            for line in p.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("t_ms") is not None:
                    ts.add(float(r["t_ms"]) / 1000.0)
    mp = MANIFESTS.get(key)
    if mp and mp.exists():
        for r in csv.DictReader(open(mp, encoding="utf-8-sig")):
            if r.get("t_ms"):
                ts.add(float(r["t_ms"]) / 1000.0)
    return sorted(ts)


def split_games(ts: list[float], gap: float = GAP_S) -> list[dict]:
    if not ts:
        return []
    games = []
    start = prev = ts[0]
    for t in ts[1:]:
        if t - prev > gap:
            games.append({"start_s": round(start, 1), "end_s": round(prev, 1), "n_frames": 0})
            start = t
        prev = t
    games.append({"start_s": round(start, 1), "end_s": round(prev, 1), "n_frames": 0})
    # 统计每场内时间戳数（近似帧数）
    gi = 0
    for t in ts:
        while gi + 1 < len(games) and t > games[gi]["end_s"] + 1e-6:
            gi += 1
        games[gi]["n_frames"] += 1
    return games


def main() -> None:
    split = {"train": [], "val": [], "test": [], "test_viewpoint_robust": []}
    detail = {}
    trainable: list[dict] = []
    for key, vname in VIDEOS.items():
        ts = timestamps_for(key)
        games = split_games(ts)
        for gi, g in enumerate(games):
            g["game_id"] = f"{key}_g{gi:02d}"
            g["video"] = vname
            if key == "v3":
                # 素材3 默认全进 test 视角鲁棒集
                g["split"] = "test"
                g["camera"] = "unknown"
                split["test"].append(g["game_id"])
                split["test_viewpoint_robust"].append(g["game_id"])
            else:
                trainable.append(g)
        detail[key] = {"video": vname, "n_timestamps": len(ts), "n_games": len(games), "games": games}

    # 原视频 + 素材2 的可训练牌局：按整场不拆散，末场→test、倒数第二场→val、其余→train
    n = len(trainable)
    for i, g in enumerate(trainable):
        if n >= 3 and i == n - 1:
            s = "test"
        elif n >= 3 and i == n - 2:
            s = "val"
        else:
            s = "train"
        g["split"] = s
        split[s].append(g["game_id"])

    out = {
        "rule": "整段视频 + 整场牌局（相邻时间戳间隔 > 300s 断场）；原视频+素材2 可训，素材3 全进 test 视角鲁棒集",
        "gap_s": GAP_S,
        "splits": split,
        "detail": detail,
        "note": "素材3 机位字段 camera=unknown 待用户确认；不把模型预测当标签",
    }
    p = OUT / "splits.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", p)
    for k, d in detail.items():
        print(f"  {k}: timestamps={d['n_timestamps']} games={d['n_games']} "
              f"splits={[g['split'] for g in d['games']]}")


if __name__ == "__main__":
    main()
