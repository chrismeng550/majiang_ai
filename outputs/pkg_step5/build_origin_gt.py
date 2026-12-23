# -*- coding: utf-8 -*-
"""Step 5A-R2：构建 origin 人工真值候选集与核对图（只读视频/缓存，不改业务逻辑）。

步骤：
  1. 用 replay_detection_cache.jsonl 回放 TableMemory 找「新轨迹」出牌事件（同 diagnose_origin）；
  2. 过滤：去掉段首初始化帧、副露带、非出牌区（中间出牌区 x 650–1400, y 270–800）、空牌名；
  3. 对选定事件在 t-0.45..t+0.6（8 帧，步长 0.15s）抽帧，画出该牌框，拼成核对图；
  4. 输出候选清单 outputs/pkg_step5/origin_candidates.json 与核对图 origin_sheets/。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_step5"))

OUT = ROOT / "outputs" / "pkg_step5"
SHEETS = OUT / "origin_sheets"
VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
OFFSETS = (-0.45, -0.3, -0.15, 0.0, 0.15, 0.3, 0.45, 0.6)
TILE_W = 480


def load_events():
    import diagnose_origin as D
    from mahjong.table_regions import meld_zone_of_box

    seq = D.load_cache()
    ev = D.replay_new_tracks(seq)
    out = []
    for e in ev:
        t = e["t"]
        seg = e["seg"]
        start = 40.0 if seg == "40-100s" else 280.0
        if t <= start + 1.5:
            continue
        b = e["box"]
        if len(b) < 4 or e["tile"] in ("", "?"):
            continue
        cx = (b[0] + b[2]) / 2.0
        cy = (b[1] + b[3]) / 2.0
        # 真实牌河（labels_v3 中间出牌区）：x 680–1336, y 297–503；留少量边距
        if not (650 <= cx <= 1360 and 280 <= cy <= 580):
            continue
        if meld_zone_of_box(b, 1920, 1080):
            continue
        e = dict(e)
        e["cx"], e["cy"] = round(cx, 1), round(cy, 1)
        out.append(e)
    out.sort(key=lambda x: (x["seg"], x["t"], x["box"][0]))
    for i, e in enumerate(out):
        e["eid"] = f"E{i:03d}"
    return out


def pick_subset(events, n_first=30, n_second=30):
    """按时间均匀抽样，保证两段覆盖。"""
    picked = []
    for seg, n in (("40-100s", n_first), ("280-320s", n_second)):
        es = [e for e in events if e["seg"] == seg]
        if len(es) <= n:
            picked.extend(es)
            continue
        idx = [round(i * (len(es) - 1) / (n - 1)) for i in range(n)]
        seen = set()
        for i in idx:
            if i not in seen:
                seen.add(i)
                picked.append(es[i])
    return picked


def _event_tiles(reader, cache, e, font, tile_w=460, half_w=300.0, half_h=190.0):
    import cv2
    from PIL import Image, ImageDraw

    tiles = []
    for off in OFFSETS:
        tt = round(e["t"] + off, 3)
        key = round(tt, 2)
        if key not in cache:
            try:
                f = reader.read_at(tt)
            except Exception:
                f = None
            cache[key] = f
        f = cache[key]
        if f is None:
            img = Image.new("RGB", (tile_w, 290), (30, 30, 30))
        else:
            h, w = f.shape[:2]
            bx1, by1, bx2, by2 = [float(v) for v in e["box"][:4]]
            bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
            cx1 = int(max(0, min(w - 2 * half_w, bcx - half_w)))
            cy1 = int(max(0, min(h - 2 * half_h, bcy - half_h)))
            cx2, cy2 = int(min(w, cx1 + 2 * half_w)), int(min(h, cy1 + 2 * half_h))
            crop = f[cy1:cy2, cx1:cx2]
            s = tile_w / float(max(1, crop.shape[1]))
            g = cv2.resize(crop, (tile_w, max(1, int(round(crop.shape[0] * s)))),
                           interpolation=cv2.INTER_AREA)
            g = cv2.cvtColor(g, cv2.COLOR_BGR2RGB)
            x1, y1, x2, y2 = [int(round((v - o) * s)) for v, o in
                              ((bx1, cx1), (by1, cy1), (bx2, cx1), (by2, cy1))]
            pad = 4
            cv2.rectangle(g, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), (255, 40, 40), 3)
            img = Image.fromarray(g)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, tile_w, 24], fill=(0, 0, 0))
        d.text((4, 1), f"{e['eid']} t={tt:.2f} ({off:+.2f})", fill=(255, 255, 0), font=font)
        tiles.append(img)
    return tiles


def make_sheets(picked, events_all, pair=True, tile_w=460):
    import cv2
    from PIL import Image, ImageFont
    from mahjong.video import VideoFrameReader

    SHEETS.mkdir(parents=True, exist_ok=True)
    reader = VideoFrameReader(str(VIDEO))
    cache = {}
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
    except Exception:
        font = ImageFont.load_default()
    step = 2 if pair else 1
    for i in range(0, len(picked), step):
        group = picked[i:i + step]
        rows = []
        for e in group:
            tiles = _event_tiles(reader, cache, e, font, tile_w=tile_w)
            tw, th = tiles[0].size
            row_img = Image.new("RGB", (tw * 4, th * 2), (0, 0, 0))
            for j, img in enumerate(tiles):
                row_img.paste(img, ((j % 4) * tw, (j // 4) * th))
            rows.append(row_img)
        if len(rows) == 2:
            sheet = Image.new("RGB", (rows[0].width, rows[0].height * 2), (0, 0, 0))
            sheet.paste(rows[0], (0, 0))
            sheet.paste(rows[1], (0, rows[0].height))
        else:
            sheet = rows[0]
        name = "+".join(e["eid"] for e in group)
        sheet.save(SHEETS / f"{name}.jpg", quality=85)
    reader.close()


def main():
    events = load_events()
    picked = pick_subset(events)
    (OUT / "origin_candidates.json").write_text(
        json.dumps({"all_count": len(events), "picked": picked, "events": events},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"候选 {len(events)}，选 {len(picked)}")
    make_sheets(picked, events)
    print("核对图已生成:", SHEETS)

if __name__ == "__main__":
    main()


def make_full_sheets(picked, tile_w=640, tile_h=360, offs=(-0.45, -0.15, 0.15, 0.45), out_dir=None):
    """全帧 4 帧/事件、2 事件叠放的核对图（袖口/手臂来源可辨）。"""
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    from mahjong.video import VideoFrameReader

    out_dir = out_dir or (OUT / "origin_sheets_full")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    reader = VideoFrameReader(str(VIDEO))
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
    except Exception:
        font = ImageFont.load_default()
    for i in range(0, len(picked), 2):
        grp = picked[i:i + 2]
        rows = []
        for e in grp:
            ts = []
            for off in offs:
                tt = round(e["t"] + off, 3)
                try:
                    f = reader.read_at(tt)
                except Exception:
                    f = None
                if f is None:
                    im = Image.new("RGB", (tile_w, tile_h), (30, 30, 30))
                else:
                    g = cv2.resize(f, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
                    g = cv2.cvtColor(g, cv2.COLOR_BGR2RGB)
                    s = tile_w / 1920.0
                    x1, y1, x2, y2 = [int(round(v * s)) for v in e["box"][:4]]
                    cv2.rectangle(g, (x1 - 5, y1 - 5), (x2 + 5, y2 + 5), (255, 40, 40), 3)
                    im = Image.fromarray(g)
                d = ImageDraw.Draw(im)
                d.rectangle([0, 0, 320, 26], fill=(0, 0, 0))
                d.text((4, 1), f"{e['eid']} t={tt:.2f} ({off:+.2f})", fill=(255, 255, 0), font=font)
                ts.append(im)
            row = Image.new("RGB", (tile_w * 2, tile_h * 2))
            for j, im in enumerate(ts):
                row.paste(im, ((j % 2) * tile_w, (j // 2) * tile_h))
            rows.append(row)
        sheet = Image.new("RGB", (tile_w * 2, tile_h * 2 * len(rows)))
        for k, row in enumerate(rows):
            sheet.paste(row, (0, k * tile_h * 2))
        sheet.save(Path(out_dir) / ("+".join(e["eid"] for e in grp) + ".jpg"), quality=85)
    reader.close()
