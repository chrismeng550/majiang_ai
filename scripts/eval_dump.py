# -*- coding: utf-8 -*-
"""评测集共享地基：抽帧 → 诊断 dump → 基线复现核对。

只调用现有识别引擎（``mahjong.vision_auto``），不改任何识别逻辑；产物都写在
``outputs/eval_bench/`` 下，供类先验校准 / 朝向遮挡拆解 / 多帧投票等离线实验共用，
避免每个实验各自抽帧、各自重跑一遍得出不可比的结果。

用法（项目根目录）：
    python scripts/eval_dump.py frames                  # 按 manifest.csv 重抽 320 帧（已存在的跳过）
    python scripts/eval_dump.py dump --labeled          # 对 labels.jsonl 里出现过的帧做诊断 dump
    python scripts/eval_dump.py dump --all              # 对 manifest 全部 320 帧做诊断 dump
    python scripts/eval_dump.py dump --labeled --offsets=-500,-250,0,250,500
                                                        # 已标注帧前后各取几帧（多帧投票用）
    python scripts/eval_dump.py dump --times 61,61.25,61.5 --out outputs/eval_bench/dump/t_61.jsonl
    python scripts/eval_dump.py check                   # 由 dump 重建 preds、对 labels 评分、与基线逐行比对

dump 为 JSONL（一帧一行），字段见 ``_frame_record``；34 维概率的类别顺序见输出目录里的
``<dump 名>.meta.json`` 的 ``cls_tiles``。
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BENCH = ROOT / "outputs" / "eval_bench"
FRAMES = BENCH / "frames"
DUMP_DIR = BENCH / "dump"
LABELS = BENCH / "labels.jsonl"
MANIFEST = BENCH / "manifest.csv"
BASELINE_LABELED = BENCH / "preds_baseline_labeled.jsonl"
# 同一段视频在不同机器上文件名不同
VIDEO_CANDIDATES = ("麻将素材1.mp4", "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4")
HAND_PROB_PAD_Y = 0.04     # 手牌行补算概率时的上下外扩，与 vision_auto._hand_stage1_tensors 一致
PAIR_DIST = 45.0           # 与 outputs/eval_bench/score.py 的配对阈值一致


def find_video(explicit: Optional[str]) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise SystemExit(f"视频不存在：{path}")
        return path
    for name in VIDEO_CANDIDATES:
        path = ROOT / "data" / "uploads" / name
        if path.exists():
            return path
    raise SystemExit("找不到视频：data/uploads/ 下需要有 麻将素材1.mp4 或 BV1hrNkeCEhr 那个 mp4（或用 --video 指定）")


def load_manifest() -> list[dict[str, str]]:
    with open(MANIFEST, "r", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# 抽帧
# ---------------------------------------------------------------------------
def extract_frames(video: Path, rows: Sequence[dict[str, str]], quality: int = 90, force: bool = False) -> tuple[int, int]:
    FRAMES.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"打不开视频：{video}")
    done = skipped = 0
    # 按帧号升序seek，HEVC 顺序解码快得多
    for r in sorted(rows, key=lambda x: int(x["frame_idx"])):
        fp = FRAMES / r["filename"]
        if fp.exists() and not force:
            skipped += 1
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r["frame_idx"]))
        ok, img = cap.read()
        if not ok:
            print(f"FAIL {r['filename']} frame_idx={r['frame_idx']}", flush=True)
            continue
        cv2.imwrite(str(fp), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        done += 1
        if done % 40 == 0:
            print(f"已抽 {done} 帧", flush=True)
    cap.release()
    return done, skipped


def read_frame(video: Path, frame_idx: int) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, img = cap.read()
    cap.release()
    return img if ok else None


# ---------------------------------------------------------------------------
# dump
# ---------------------------------------------------------------------------
def _entry_from_manifest(r: dict[str, str], offset_ms: int = 0, fps: float = 29.97) -> Optional[dict[str, Any]]:
    t_ms = int(float(r["t_ms"])) + int(offset_ms)
    if t_ms < 0:
        return None
    if offset_ms == 0:
        frame_idx = int(r["frame_idx"])
    else:
        frame_idx = int(round(t_ms / 1000.0 * fps))
    return {"frame": r["filename"], "t_ms": t_ms, "frame_idx": frame_idx, "offset_ms": int(offset_ms),
            "scene": r.get("场景类别", "")}


def _frame_record(entry: dict[str, Any], img: np.ndarray, eng: Any, rules: dict[str, Any],
                  vision_auto: Any) -> dict[str, Any]:
    """跑一帧诊断识别，并给每行补上 34 维分类概率（引擎原生只给 Top3，不够做校准）。"""
    from mahjong.vision_auto import _crop_region

    t0 = time.time()
    res = eng.analyze_frame(img, rules, debug=True)
    table = [dict(r) for r in (res.get("table") or [])]
    # 桌面牌：与引擎复核时相同的 stretch 四方向裁剪，逐方向保留整条 34 维概率
    tensors: list[np.ndarray] = []
    spans: list[tuple[int, int]] = []
    for r in table:
        ts = eng._table_crop_tensors(img, r, rotations=vision_auto.TABLE_CLS_ROTATIONS)
        spans.append((len(tensors), len(tensors) + len(ts)))
        tensors.extend(ts)
    probs = eng._classify_tensors(tensors)
    for r, (a, b) in zip(table, spans):
        r["rot_probs"] = [[round(float(v), 4) for v in p] for p in probs[a:b]]
    # 手牌：按输出框裁一张 0°（等比补边、上下扩 4%），与手牌首轮分类同口径
    hand: list[dict[str, Any]] = []
    crops: list[np.ndarray] = []
    for r in (res.get("hand") or []):
        hand.append(dict(r))
        crop = _crop_region(img, r["box"], trim_x=0.0, pad_y=HAND_PROB_PAD_Y)
        crops.append(crop if crop is not None else np.zeros((224, 224, 3), dtype=np.uint8))
    for row, p in zip(hand, eng._classify_probs(crops)):
        row["probs"] = [round(float(v), 4) for v in p]
    h, w = img.shape[:2]
    return {
        "frame": entry["frame"],
        "t_ms": entry["t_ms"],
        "frame_idx": entry["frame_idx"],
        "offset_ms": entry.get("offset_ms", 0),
        "scene": entry.get("scene", ""),
        "elapsed_s": round(time.time() - t0, 2),
        "frame_w": int(w),
        "frame_h": int(h),
        "n_dets": res.get("n_dets"),
        "table_rejected": res.get("table_rejected") or {},
        "hand": hand,
        "table": table,
        "det_diag": res.get("det_diag") or [],
    }


def dump(entries: Iterable[dict[str, Any]], out_path: Path, video: Path, frames_dir: Optional[Path],
         no_yolo: bool = False) -> int:
    from mahjong import vision_auto
    from mahjong.glasses import load_ruleset_config
    from mahjong.vision_auto import CLS_ORDER, class_to_tile, get_vision_engine

    if no_yolo:
        # 仅影响本次进程：让引擎认为手牌补充模型不存在（用于与没有 yolo 模型的机器对齐基线）
        vision_auto.HAND_DETECTOR_MODEL = ROOT / "models" / "__disabled_by_flag__.onnx"
    rules = load_ruleset_config("hainan_mahjong")
    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    entries = list(entries)
    n = 0
    t_all = time.time()
    with open(out_path, "w", encoding="utf-8") as fh:
        for i, e in enumerate(entries):
            img = None
            if frames_dir is not None and e.get("offset_ms", 0) == 0:
                fp = frames_dir / e["frame"]
                if fp.exists():
                    img = cv2.imread(str(fp))
            if img is None:
                img = read_frame(video, e["frame_idx"])
            if img is None:
                print(f"FAIL 读帧 {e['frame']} offset={e.get('offset_ms', 0)}", flush=True)
                continue
            rec = _frame_record(e, img, eng, rules, vision_auto)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            if i % 10 == 0 or i == len(entries) - 1:
                print(f"[{i + 1}/{len(entries)}] {e['frame']} off={e.get('offset_ms', 0)}ms "
                      f"行 手{len(rec['hand'])}/桌{len(rec['table'])} 用时{rec['elapsed_s']}s", flush=True)
    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "git_head": git_head(),
        "video": video.name,
        "engine": "mahjong.vision_auto.GlassesVision.analyze_frame(frame, rules, debug=True)",
        "yolo_hand_detector": not no_yolo,
        "cls_tiles": [class_to_tile(n_) for n_ in CLS_ORDER],
        "table_cls_rotations": list(vision_auto.TABLE_CLS_ROTATIONS),
        "params": {
            name: getattr(vision_auto, name)
            for name in (
                "DETECT_CONF", "TABLE_MIN_CONF", "TABLE_TRUST_CONF", "TABLE_CLS_ACCEPT", "TABLE_CLS_MIN",
                "TABLE_CLS_STRONG", "TABLE_ROI", "TABLE_NMS_IOU", "TABLE_MAX_AREA_FRAC", "TABLE_FACE_MIN",
                "HAND_TTA_CONF", "HAND_CLS_MIN",
            )
        },
        "n_frames": n,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"DUMP 完成 {n} 帧 → {out_path}（{meta['elapsed_s']}s）；元数据 → {meta_path}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# check：由 dump 重建 preds → 评分 → 与基线逐行比对
# ---------------------------------------------------------------------------
def preds_from_dump(dump: Sequence[dict[str, Any]], only_frames: Optional[set[str]] = None) -> list[dict[str, Any]]:
    preds: list[dict[str, Any]] = []
    for rec in dump:
        if only_frames is not None and rec["frame"] not in only_frames:
            continue
        if rec.get("offset_ms", 0):
            continue
        for r in rec.get("table") or []:
            b = r["box"]
            preds.append({"frame": rec["frame"], "t_ms": rec["t_ms"], "tile": r.get("tile", ""),
                          "tile_pred": r.get("tile", ""), "cx": round((b[0] + b[2]) / 2.0, 1),
                          "cy": round((b[1] + b[3]) / 2.0, 1), "zone": r.get("zone", ""),
                          "score": round(float(r.get("conf") or 0.0), 3), "method": "eval_dump"})
        for r in rec.get("hand") or []:
            b = r["box"]
            preds.append({"frame": rec["frame"], "t_ms": rec["t_ms"], "tile": r.get("tile", ""),
                          "tile_pred": r.get("tile", ""), "cx": round((b[0] + b[2]) / 2.0, 1),
                          "cy": round((b[1] + b[3]) / 2.0, 1), "zone": "我手牌",
                          "score": round(float(r.get("conf") or 0.0), 3), "method": "eval_dump"})
    return preds


def compare_with_baseline(dump_preds: Sequence[dict[str, Any]], base: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """同一帧内 45px 最近邻配对，统计“行数一致 / 位置能配上 / 牌名一致”。"""
    def group(rows: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            out.setdefault(str(r["frame"]), []).append(r)
        return out

    new_g, base_g = group(dump_preds), group(base)
    frames = sorted(set(new_g) | set(base_g))
    same_count = paired = same_tile = only_new = only_base = 0
    diffs: list[dict[str, Any]] = []
    for f in frames:
        a, b = base_g.get(f, []), new_g.get(f, [])
        if len(a) == len(b):
            same_count += 1
        used: set[int] = set()
        for br in a:
            best, best_d = None, PAIR_DIST + 1.0
            for j, nr in enumerate(b):
                if j in used:
                    continue
                d = float(np.hypot(br["cx"] - nr["cx"], br["cy"] - nr["cy"]))
                if d < best_d:
                    best, best_d = j, d
            if best is None:
                only_base += 1
                continue
            used.add(best)
            paired += 1
            if str(br.get("tile_pred")) == str(b[best].get("tile_pred")):
                same_tile += 1
            elif len(diffs) < 40:
                diffs.append({"frame": f, "base": br.get("tile_pred"), "new": b[best].get("tile_pred"),
                              "cx": br["cx"], "cy": br["cy"]})
        only_new += len(b) - len(used)
    return {"frames": len(frames), "frames_same_row_count": same_count, "base_rows": len(base),
            "new_rows": len(dump_preds), "paired": paired, "same_tile": same_tile,
            "only_in_base": only_base, "only_in_new": only_new, "tile_diff_examples": diffs}


def check(dump_path: Path, labels_path: Path, baseline_path: Optional[Path], write_preds: Optional[Path]) -> int:
    sys.path.insert(0, str(BENCH))
    import score as score_mod  # outputs/eval_bench/score.py

    labels = read_jsonl(labels_path)
    dump = read_jsonl(dump_path)
    labeled = {str(r["frame"]) for r in labels}
    preds = preds_from_dump(dump, labeled)
    result = score_mod.score(labels, preds)
    s = result["summary"]
    print("== dump 重建 preds 对 labels 评分 ==")
    print(f"labels={s['labels']} preds={s['preds']} matched={s['matched']} 漏检={s['missed']} 误检={s['false_pos']}")
    print(f"Top1 = {s['correct']}/{s['known_labels']} = {s['top1'] * 100:.1f}%")
    for kind in ("orient", "occluded"):
        print(f"  按 {kind}: " + "  ".join(
            f"{k} {v['correct']}/{v['labels']}" for k, v in result["strata"][kind].items()))
    if write_preds:
        write_preds.parent.mkdir(parents=True, exist_ok=True)
        with open(write_preds, "w", encoding="utf-8") as fh:
            for r in preds:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"preds 已写出 → {write_preds}")
    if baseline_path and baseline_path.exists():
        base = read_jsonl(baseline_path)
        cmp = compare_with_baseline(preds, base)
        print("== 与基线逐行比对（同帧 45px 最近邻）==")
        print(f"基线 {baseline_path.name}：{cmp['base_rows']} 行；dump：{cmp['new_rows']} 行；帧数 {cmp['frames']}，"
              f"其中行数完全一致的帧 {cmp['frames_same_row_count']}")
        print(f"位置能配上 {cmp['paired']} 行，其中牌名一致 {cmp['same_tile']}；"
              f"只在基线 {cmp['only_in_base']} 行，只在 dump {cmp['only_in_new']} 行")
        for d in cmp["tile_diff_examples"][:15]:
            print(f"  牌名不同：{d['frame']} 基线={d['base']} dump={d['new']} @({d['cx']},{d['cy']})")
    return 0


# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="评测集共享地基：抽帧 / 诊断 dump / 基线复现核对")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("frames", help="按 manifest 重抽评测帧")
    p1.add_argument("--video", default=None)
    p1.add_argument("--quality", type=int, default=90)
    p1.add_argument("--force", action="store_true", help="已存在的帧也重抽")

    p2 = sub.add_parser("dump", help="跑诊断 dump（JSONL）")
    p2.add_argument("--video", default=None)
    p2.add_argument("--labeled", action="store_true", help="只跑 labels.jsonl 里出现过的帧")
    p2.add_argument("--all", action="store_true", help="跑 manifest 全部帧")
    p2.add_argument("--frames", default=None, help="逗号分隔的帧文件名（只跑这几帧）")
    p2.add_argument("--times", default=None, help="逗号分隔的秒数；从视频直接读帧")
    p2.add_argument("--offsets", default=None,
                    help="配合 --labeled/--all：对每个帧时间再加这些毫秒偏移各 dump 一次，如 -500,-250,0,250,500")
    p2.add_argument("--out", default=None, help="输出 jsonl；不给则自动命名到 outputs/eval_bench/dump/")
    p2.add_argument("--no-yolo", action="store_true", help="本次不加载手牌补充模型（对齐没有 yolo 的机器）")
    p2.add_argument("--from-video", action="store_true", help="不用已抽好的 frames/，一律从视频读帧")

    p3 = sub.add_parser("check", help="用 dump 重建 preds 并评分")
    p3.add_argument("--dump", default=None, help="dump jsonl；不给则用 dump/labeled.jsonl")
    p3.add_argument("--labels", type=Path, default=LABELS)
    p3.add_argument("--baseline", type=Path, default=BASELINE_LABELED, help="逐行比对用的基线 preds")
    p3.add_argument("--no-baseline", action="store_true")
    p3.add_argument("--write-preds", default=None, help="把由 dump 重建的 preds 写到这个路径")

    args = parser.parse_args(argv)
    if args.cmd == "frames":
        video = find_video(args.video)
        done, skipped = extract_frames(video, load_manifest(), quality=args.quality, force=args.force)
        print(f"抽帧完成：新抽 {done} 帧，已存在跳过 {skipped} 帧 → {FRAMES}")
        return 0
    if args.cmd == "dump":
        video = find_video(args.video)
        rows = load_manifest()
        if args.labeled:
            labeled = {str(r["frame"]) for r in read_jsonl(LABELS)}
            rows = [r for r in rows if r["filename"] in labeled]
            tag = "labeled"
        elif args.all:
            tag = "all"
        elif args.frames:
            want = {x.strip() for x in args.frames.split(",") if x.strip()}
            rows = [r for r in rows if r["filename"] in want]
            tag = "sel%d" % len(rows)
        else:
            rows = []
            tag = "times"
        fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS) or 29.97
        entries: list[dict[str, Any]] = []
        offsets = [int(float(x)) for x in args.offsets.split(",")] if args.offsets else [0]
        for r in rows:
            for off in offsets:
                e = _entry_from_manifest(r, off, fps=fps)
                if e is not None:
                    entries.append(e)
        if args.times:
            for x in args.times.split(","):
                x = x.strip()
                if not x:
                    continue
                t_ms = int(round(float(x) * 1000))
                entries.append({"frame": f"t{t_ms}ms", "t_ms": t_ms, "frame_idx": int(round(float(x) * fps)),
                                "offset_ms": 0, "scene": "time"})
        if not entries:
            raise SystemExit("没有可 dump 的帧：请用 --labeled / --all / --frames / --times 之一")
        if args.out:
            out = Path(args.out)
        else:
            off_tag = "" if offsets == [0] else "_off" + "_".join(str(o) for o in offsets)
            out = DUMP_DIR / f"{tag}{off_tag}.jsonl"
        frames_dir = None if (args.from_video or args.times) else FRAMES
        return dump(entries, out, video, frames_dir, no_yolo=args.no_yolo)
    if args.cmd == "check":
        dump_path = Path(args.dump) if args.dump else DUMP_DIR / "labeled.jsonl"
        if not dump_path.exists():
            raise SystemExit(f"dump 不存在：{dump_path}（先跑 python scripts/eval_dump.py dump --labeled）")
        return check(dump_path, args.labels, None if args.no_baseline else args.baseline,
                     Path(args.write_preds) if args.write_preds else None)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
