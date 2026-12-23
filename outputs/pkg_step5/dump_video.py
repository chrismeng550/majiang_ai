# -*- coding: utf-8 -*-
"""R7-HY-A：新视频抽帧 + 检测预标注（tile 仅作预填，人工确认为准）。

复用 outputs/pkg_annot/preannotate.py 的模型调用方式（mahjong.vision_auto.get_vision_engine().
warmup() + analyze_frame(frame, rules, fast=False)），不改 mahjong/ 代码。

参数：--video --start --end --step（默认每 20s 一帧），另可指定 --out / --frames-dir / --manifest / --tag。
输出 JSONL 每行：frame,t_ms,tile,cx,cy,pts(null),zone（zone 按现有 labels 口径、
用 mahjong.table_regions 与 outputs/region_design/regions.json 判定）；
抽帧图存 --frames-dir；--manifest 可写清单（camera 列默认空，素材3 标 unknown 待用户确认）。

用法示例：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_step5/dump_video.py \
      --video "data/uploads/第一视角打麻将素材2.mp4" --start 60 --end 460 --step 20 \
      --tag v2_open --out outputs/pkg_step5/dump_v2_open.jsonl \
      --frames-dir outputs/pkg_step5/dump_v2_frames --append-manifest outputs/pkg_step5/dump_v2_manifest.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402
from mahjong import table_regions as TR  # noqa: E402

VIDEO_DIR = ROOT / "data" / "uploads"
REGIONS_JSON = ROOT / "outputs" / "region_design" / "regions.json"


def load_regions():
    data = json.loads(REGIONS_JSON.read_text(encoding="utf-8"))
    return data.get("regions") or {}


def zone_of(cx: float, cy: float, w: int, h: int, regions: dict) -> str:
    """按现有 labels 口径判 zone：使用 table_regions 的多边形判定 + MELD_ZONES。"""
    nx, ny = cx / max(1.0, float(w)), cy / max(1.0, float(h))
    # 副露带优先（table_regions.MELD_ZONES）
    mz = TR.meld_zone_at(nx, ny)
    if mz:
        return f"{mz}副露带"
    # regions.json 中的现有 labels zone 名（点在多边形内判定）
    for name, poly in regions.items():
        if TR._point_in_poly(nx, ny, poly):
            if name.endswith("_手牌区"):
                return "我手牌"
            if name.endswith("_副露带"):
                return name.replace("_", "")
            return name
    return "区域外"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="视频文件名或绝对路径")
    ap.add_argument("--start", type=float, default=0.0, help="起始秒")
    ap.add_argument("--end", type=float, default=None, help="结束秒（含）")
    ap.add_argument("--step", type=float, default=20.0, help="抽帧间隔秒")
    ap.add_argument("--out", type=Path, required=True, help="输出 jsonl")
    ap.add_argument("--frames-dir", type=Path, required=True, help="抽帧图目录")
    ap.add_argument("--tag", default="", help="帧名前缀")
    ap.add_argument("--manifest", type=Path, default=None, help="可选：写该段 manifest.csv")
    ap.add_argument("--append-manifest", type=Path, default=None, help="可选：追加到已有 manifest.csv")
    ap.add_argument("--camera", default="", help="manifest 的 camera 列值（如 unknown；留空表示未判定）")
    args = ap.parse_args()

    vp = Path(args.video)
    if not vp.is_absolute():
        vp = VIDEO_DIR / vp
    if not vp.exists():
        raise SystemExit(f"视频不存在：{vp}")
    regions = load_regions()
    from mahjong.glasses import load_ruleset_config
    from mahjong.vision_auto import get_vision_engine
    from mahjong.video import VideoFrameReader
    rules = load_ruleset_config("hainan_mahjong")
    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.frames_dir.mkdir(parents=True, exist_ok=True)
    reader = VideoFrameReader(str(vp))
    rows = []
    frames_meta = []
    try:
        first = reader.read_at(0.0)
        h, w = first.shape[:2] if first is not None else (1080, 1920)
        t = float(args.start)
        idx = 0
        while True:
            if args.end is not None and t > float(args.end) + 1e-6:
                break
            frame = reader.read_at(t)
            if frame is None:
                print(f"read_at failed at t={t}", flush=True)
                t += args.step
                continue
            t_ms = int(round(t * 1000))
            tag = args.tag or vp.stem
            fname = f"{tag}_{idx:04d}_{t_ms}ms.jpg"
            fpath = args.frames_dir / fname
            cv2.imwrite(str(fpath), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            res = eng.analyze_frame(frame, rules, fast=False)
            n = 0
            for r in (res.get("table") or []):
                b = r.get("box")
                if not b or len(b) < 4:
                    continue
                cx, cy = (float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0
                rows.append({
                    "frame": fname, "t_ms": t_ms,
                    "tile": str(r.get("tile") or ""),
                    "cx": round(cx, 1), "cy": round(cy, 1),
                    "pts": None,
                    "zone": zone_of(cx, cy, w, h, regions),
                })
                n += 1
            frames_meta.append({"frame": fname, "t_ms": t_ms, "n_pre": n, "camera": args.camera})
            print(f"frame={fname} t={t}s pre={n}", flush=True)
            idx += 1
            t += args.step
    finally:
        reader.close()

    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    man_path = args.manifest or args.append_manifest
    if man_path:
        man_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not man_path.exists() or args.manifest is not None
        with man_path.open("a" if args.append_manifest else "w", newline="", encoding="utf-8-sig") as fh:
            wcsv = csv.DictWriter(fh, fieldnames=["frame", "t_ms", "n_pre", "camera"])
            if write_header:
                wcsv.writeheader()
            wcsv.writerows(frames_meta)

    print(f"DONE video={vp.name} frames={len(frames_meta)} rows={len(rows)} out={args.out}", flush=True)


if __name__ == "__main__":
    main()
