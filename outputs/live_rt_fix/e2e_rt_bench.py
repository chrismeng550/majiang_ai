import sys, os, time, json, threading, statistics
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mahjong.live import build_simulated_document
from mahjong.live_server import LiveSessionRecord, _auto_worker, SIM_MODE
from mahjong.rules import load_rules
from mahjong.table_memory import tile_distance

def run_case(tag, env_map, start_t=41.0, dur=42.0):
    for k, v in env_map.items():
        os.environ[k] = v
    rules = load_rules("config/hainan_rules.json")
    doc = build_simulated_document(rules, 0.0, 400.0, seed=3)
    rec = LiveSessionRecord(
        session_id=tag, video_path=str(Path("data/uploads/麻将素材1.mp4").resolve()),
        start_time=start_t, end_time=start_t + dur + 30, doc=doc, mode=SIM_MODE,
        video_name="bench.mp4", analysis=None, auto_enabled=True, auto_status="warming",
        target_t=start_t, learning_dir=None,
    )
    w = threading.Thread(target=_auto_worker, args=(rec,), daemon=True)
    t0 = time.monotonic()
    w.start()
    # 等预热完成（auto_status == running）
    while rec.auto_status in ("warming", "off") and time.monotonic() - t0 < 30:
        time.sleep(0.05)
    if rec.auto_status != "running":
        print(f"[{tag}] 引擎未就绪: {rec.auto_status} {rec.auto_error}")
        return None
    t_play0 = time.monotonic()
    stop_poll = threading.Event()
    snaps = []  # (wall_rel, play_t, res_t, hand_tiles, hist_rows)
    def pump_target():
        while not stop_poll.is_set():
            rec.target_t = start_t + (time.monotonic() - t_play0)
            time.sleep(0.05)
    pt = threading.Thread(target=pump_target, daemon=True)
    pt.start()
    last_sig = None
    while time.monotonic() - t_play0 < dur:
        now = time.monotonic() - t_play0
        res = rec.auto_result
        if res and res.get("ok"):
            sig = (res.get("input_t") or res.get("t"), tuple(res.get("hand_tiles") or []), len(res.get("table") or []), len(res.get("table_history") or []))
            if sig != last_sig:
                hist = list(rec.table_memory.history_rows()) if rec.table_memory else []
                snaps.append((round(now, 3), round(rec.target_t, 3), float(res.get("input_t") or res.get("t") or 0.0),
                              list(res.get("hand_tiles") or []), [(r["tile"], r["box"]) for r in hist],
                              float(res.get("t") or 0.0)))
                last_sig = sig
        time.sleep(0.03)
    stop_poll.set()
    rec.auto_stop.set()
    w.join(timeout=5)
    play_t = start_t + (time.monotonic() - t_play0)
    # 分析
    lags = [pt_t - rtd for (_, pt_t, _, _, _, rtd) in snaps]
    walls = [s[0] for s in snaps]
    dts = [walls[i+1]-walls[i] for i in range(len(walls)-1)]
    # GT
    gt_rows = [json.loads(l) for l in open("outputs/pkg_annot/labels_v4.jsonl", encoding="utf-8") if l.strip()]
    tab_gt = {}
    hand_gt = {}
    for r in gt_rows:
        f = r["frame"]
        if f not in (gt_rows and {}):
            pass
        if r.get("zone") == "我手牌":
            hand_gt.setdefault(f, []).append(r)
        elif r.get("zone") == "中间出牌区":
            tab_gt.setdefault(f, []).append(r)
    def frame_tms(f):
        return int(f.split("_")[1].replace("ms", "")) / 1000.0
    # 桌面 recall / precision / 重复对（用每个 GT 时刻 ±0.6s 内最近一次快照的历史）
    t_rec = t_g = t_p = 0
    n_gt_used = 0
    dup_sum = 0
    for f, glist in tab_gt.items():
        tg = frame_tms(f)
        if not (start_t <= tg <= start_t + dur):
            continue
        cand = [s for s in snaps if abs(s[2] - tg) <= 0.9]
        if not cand:
            continue
        s = cand[-1]
        hist = s[4]
        n_gt_used += 1
        # 匹配
        pairs = []
        for i, (tile, b) in enumerate(hist):
            cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2
            for j, g in enumerate(glist):
                d = ((cx-g["cx"])**2 + (cy-g["cy"])**2) ** 0.5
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
        t_g += len(glist); t_p += len(hist)
        for i in range(len(hist)):
            for k in range(i+1, len(hist)):
                if hist[i][0] == hist[k][0] and tile_distance(hist[i][1], hist[k][1]) < 1.0:
                    dup_sum += 1
    # 手牌：完整 GT 帧（>=10 张）±0.5s 内最近快照
    hc = hg = hp = hexa = hn = 0
    for f, glist in hand_gt.items():
        if len(glist) < 10:
            continue
        tg = frame_tms(f)
        if not (start_t <= tg <= start_t + dur):
            continue
        cand = [s for s in snaps if abs(s[2] - tg) <= 0.8]
        if not cand:
            continue
        tiles = cand[-1][3]
        cg, ct = Counter(x["tile"] for x in glist), Counter(tiles)
        inter = sum((cg & ct).values())
        hc += inter; hg += len(glist); hp += len(tiles); hn += 1
        if cg == ct:
            hexa += 1
    print(f"[{tag}] 结果更新次数={len(snaps)} ({len(snaps)/dur:.2f}/s) 更新间隔中位={statistics.median(dts) if dts else 0:.2f}s "
          f"结果滞后中位={statistics.median(lags) if lags else 0:.2f}s 平均={statistics.mean(lags) if lags else 0:.2f}s")
    print(f"   桌面历史对GT: recall={t_rec}/{t_g}({t_rec/max(1,t_g)*100:.1f}%) 精确率={t_rec}/{t_p}({t_rec/max(1,t_p)*100:.1f}%) "
          f"同名近距重复对合计={dup_sum} (GT帧={n_gt_used})")
    print(f"   手牌(GT>=10): 单牌正确={hc}/{hg}({hc/max(1,hg)*100:.1f}%) 精确率={hc/max(1,hp)*100:.1f}% 整手吻合={hexa}/{hn}")

import sys as _s
which = _s.argv[1] if len(_s.argv) > 1 else "both"
BASE_NEW = {"MAHJONG_AUX_READER": "1", "MAHJONG_CLUSTER_DUP": "1",
            "MAHJONG_HAND_RECHECK_GAP": "1.2", "MAHJONG_HAND_FAST_RECHECK": "1", "MAHJONG_HIST_DEDUP": "1"}
NEW_DFLT = {**BASE_NEW}  # 默认 fast1.1/chase0.5 + fast新牌分类（代码默认）
OLD_STYLE = {**BASE_NEW, "MAHJONG_AUTO_FAST_LAG": "1.8", "MAHJONG_CHASE_LAG": "1.0"}
NO_FCLS = {**BASE_NEW, "MAHJONG_FAST_NEW_CLS": "0"}
if which == "dflt":
    run_case("默认(新)", NEW_DFLT)
elif which == "compare3":
    run_case("无fast新牌分类(仅快)", NO_FCLS)
    run_case("默认(新，含fast新牌分类)", NEW_DFLT)
elif which == "legacy":
    run_case("改前(legacy)", {"MAHJONG_AUX_READER": "0", "MAHJONG_CLUSTER_DUP": "0",
        "MAHJONG_HAND_RECHECK_GAP": "3.5", "MAHJONG_HAND_FAST_RECHECK": "0", "MAHJONG_HIST_DEDUP": "0",
        "MAHJONG_AUTO_FAST_LAG": "1.8", "MAHJONG_CHASE_LAG": "1.0"})
