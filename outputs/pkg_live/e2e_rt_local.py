# -*- coding: utf-8 -*-
"""本地真实 _auto_worker e2e A/B（修正了 live_rt_fix/e2e_rt_bench.py 写死的视频路径）。

用法：
  python e2e_rt_local.py <tag> <start_t> <dur> [json_env_overrides] [extra_measure]
"""
import sys, os, time, json, threading, statistics, glob
from pathlib import Path
from collections import Counter

ROOT = Path(r"D:\ai\majiang_ai")
sys.path.insert(0, str(ROOT))

tag = sys.argv[1]
start_t = float(sys.argv[2]) if len(sys.argv) > 2 else 58.0
dur = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
env_over = json.loads(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "{}" else {}
if os.environ.get("E2E_ENV_JSON"):
    env_over.update(json.loads(os.environ["E2E_ENV_JSON"]))
for k, v in env_over.items():
    os.environ[str(k)] = str(v)

from mahjong.live import build_simulated_document
from mahjong.live_server import LiveSessionRecord, _auto_worker, SIM_MODE
from mahjong.rules import load_rules
from mahjong.table_memory import tile_distance

vid = [p for p in glob.glob(str(ROOT / "data" / "uploads" / "*.mp4")) if "BV1hr" in p][0]
rules = load_rules(str(ROOT / "config" / "hainan_rules.json"))
doc = build_simulated_document(rules, 0.0, 400.0, seed=3)
rec = LiveSessionRecord(
    session_id=tag, video_path=str(Path(vid).resolve()),
    start_time=start_t, end_time=start_t + dur + 30, doc=doc, mode=SIM_MODE,
    video_name="bench.mp4", analysis=None, auto_enabled=True, auto_status="warming",
    target_t=start_t, learning_dir=None,
)
w = threading.Thread(target=_auto_worker, args=(rec,), daemon=True)
t0 = time.monotonic()
w.start()
while rec.auto_status in ("warming", "off") and time.monotonic() - t0 < 60:
    time.sleep(0.05)
if rec.auto_status != "running":
    print(f"[{tag}] 引擎未就绪: {rec.auto_status} {rec.auto_error}")
    sys.exit(2)

t_play0 = time.monotonic()
stop_poll = threading.Event()
snaps = []   # (wall_rel, target_t_at_store, res_t, hand_tiles, hist, fast, res_input_t)

def pump_target():
    while not stop_poll.is_set():
        rec.target_t = start_t + (time.monotonic() - t_play0)
        time.sleep(0.03)

pt = threading.Thread(target=pump_target, daemon=True)
pt.start()
last_sig = None
while time.monotonic() - t_play0 < dur:
    now = time.monotonic() - t_play0
    res = rec.auto_result
    if res and res.get("ok"):
        sig = (res.get("t"), res.get("input_t"), tuple(res.get("hand_tiles") or []), len(res.get("table_history") or []))
        if sig != last_sig:
            hist = [(r["tile"], r["box"]) for r in (res.get("table_history") or [])]
            snaps.append((round(now, 3), round(rec.target_t, 3), float(res.get("t") or 0.0),
                          list(res.get("hand_tiles") or []), hist, bool(res.get("fast")),
                          float(res.get("input_t") or 0.0)))
            last_sig = sig
    time.sleep(0.02)
stop_poll.set()
rec.auto_stop.set()
w.join(timeout=5)

lags_target = [s[1] - s[2] for s in snaps]   # 存储时刻的目标时间 - 画面帧时间
lags_in = [s[1] - s[6] for s in snaps]
walls = [s[0] for s in snaps]
dts = [walls[i + 1] - walls[i] for i in range(len(walls) - 1)]
n_fast = sum(1 for s in snaps if s[5])

gt_rows = [json.loads(l) for l in open(ROOT / "outputs" / "pkg_annot" / "labels_v4.jsonl", encoding="utf-8") if l.strip()]
tab_gt = {}
hand_gt = {}
for r in gt_rows:
    f = r["frame"]
    if r.get("zone") == "我手牌":
        hand_gt.setdefault(f, []).append(r)
    elif r.get("zone") == "中间出牌区":
        tab_gt.setdefault(f, []).append(r)

def frame_tms(f):
    return int(f.split("_")[1].replace("ms", "")) / 1000.0

t_rec = t_g = t_p = dup_sum = n_gt_used = 0
per_gt = []
matched_positions = []   # (gt_t, gx, gy, tile) 记录每个 GT 格点是否被对牌名匹配上 → 算“迟到多久才对上”
fixed_frames = sorted(
    (f, gl) for f, gl in tab_gt.items()
    if start_t <= frame_tms(f) <= start_t + dur and len(gl) >= 3
)
for f, glist in fixed_frames:
    tg = frame_tms(f)
    cand = [s for s in snaps if abs(s[6] - tg) <= 1.2]   # 固定 GT 集合 + 最近输入帧时刻
    s = min(cand, key=lambda x: abs(x[6] - tg)) if cand else None
    hist = s[4] if s else []
    n_gt_used += 1
    pairs = []
    for i, (tile, b) in enumerate(hist):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        for j, g in enumerate(glist):
            d = ((cx - g["cx"]) ** 2 + (cy - g["cy"]) ** 2) ** 0.5
            if d <= 45:
                pairs.append((d, i, j))
    pairs.sort()
    up, ug = set(), set()
    for d, i, j in pairs:
        if i in up or j in ug:
            continue
        up.add(i); ug.add(j)
        if hist[i][0] == glist[j]["tile"]:
            t_rec += 1
            matched_positions.append((tg, float(glist[j]["cx"]), float(glist[j]["cy"])))
    t_g += len(glist); t_p += len(hist)
    per_gt.append((round(tg, 2), len(glist), len(hist), [x[0] for x in hist]))
    for i in range(len(hist)):
        for k in range(i + 1, len(hist)):
            if hist[i][0] == hist[k][0] and tile_distance(hist[i][1], hist[k][1]) < 1.0:
                dup_sum += 1

# “慢”指标：每个 GT 格点首次被（正确牌名）命中的输入帧时刻，相对 GT 时刻的提前/滞后天数
first_hit_delay = []
for f, glist in fixed_frames:
    tg = frame_tms(f)
    for g in glist:
        delays = []
        for s in snaps:
            ft = s[6]
            if ft < tg - 1.2 or ft > tg + 3.0:
                continue
            for tile, b in s[4]:
                if tile != g["tile"]:
                    continue
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                if ((cx - g["cx"]) ** 2 + (cy - g["cy"]) ** 2) ** 0.5 <= 45:
                    delays.append(ft - tg)
                    break
        if delays:
            first_hit_delay.append(round(min(delays), 3))

hc = hg = hp = hexa = hn = 0
for f, glist in hand_gt.items():
    if len(glist) < 10:
        continue
    tg = frame_tms(f)
    if not (start_t <= tg <= start_t + dur):
        continue
    cand = [s for s in snaps if abs(s[6] - tg) <= 0.8]
    if not cand:
        continue
    tiles = cand[-1][3]
    cg, ct = Counter(x["tile"] for x in glist), Counter(tiles)
    inter = sum((cg & ct).values())
    hc += inter; hg += len(glist); hp += len(tiles); hn += 1
    if cg == ct:
        hexa += 1

out = {
    "tag": tag, "start": start_t, "dur": dur, "env": env_over,
    "updates_per_s": round(len(snaps) / dur, 2), "fast_ratio": round(n_fast / max(1, len(snaps)), 2),
    "dt_median_s": round(statistics.median(dts), 3) if dts else 0,
    "lag_target_median_s": round(statistics.median(lags_target), 3) if lags_target else 0,
    "lag_input_median_s": round(statistics.median(lags_in), 3) if lags_in else 0,
    "hist_recall": round(t_rec / max(1, t_g), 4), "hist_recall_n": f"{t_rec}/{t_g}",
    "hist_precision": round(t_rec / max(1, t_p), 4), "hist_prec_n": f"{t_rec}/{t_p}",
    "dup_pairs": dup_sum, "gt_frames_used": n_gt_used,
    "hand_tile_acc": round(hc / max(1, hg), 4), "hand_exact": f"{hexa}/{hn}",
    "first_hit_delay_median_s": round(statistics.median(first_hit_delay), 3) if first_hit_delay else None,
    "gt_grid_n": len(fixed_frames), "gt_first_hit_n": len(first_hit_delay),
}
print("RESULT_JSON " + json.dumps(out, ensure_ascii=False))
for row in per_gt[-6:]:
    print("  t=%.2f gt_n=%d hist_n=%d hist=%s" % row)
