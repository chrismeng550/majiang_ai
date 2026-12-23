import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mahjong.video import VideoFrameReader
from mahjong.vision_auto import get_vision_engine
from mahjong.rules import load_rules, get_tile_spec
from mahjong.table_memory import TableMemory, tile_distance

eng = va = get_vision_engine(); eng.warmup()
rules = load_rules("config/hainan_rules.json")
spec = get_tile_spec(rules)
copies = {t: int(spec.copies.get(t, 4)) for t in spec.tiles}

def run(span_lo, span_hi, dt, tag):
    mem = TableMemory(copies, live_tracking=True, lock_min_hits=2, occlude_after=4, ownership=False)
    reader = VideoFrameReader("data/uploads/麻将素材1.mp4")
    t = span_lo
    frames = 0
    stats = []
    last_hist = []
    t_start = time.perf_counter()
    t_infer_sum = 0.0
    while t <= span_hi:
        frame = reader.read_at(t)
        ti = time.perf_counter()
        res = eng.analyze_frame(frame, rules, fast=False, roi=False, debug=False)
        t_infer_sum += time.perf_counter() - ti
        mem.update(t, res.get("table") or [], hand_tiles=res.get("hand_tiles") or [])
        hist = mem.history_rows()
        # 检查同牌名、框距离近的记录对
        dups = []
        for i, a in enumerate(hist):
            for b in hist[i+1:]:
                if a["tile"] == b["tile"] and tile_distance(a["box"], b["box"]) < 1.2:
                    dups.append((a["tile"], a["track_id"], b["track_id"], round(tile_distance(a["box"], b["box"]), 2)))
        stats.append(dict(t=round(t, 2), n_hist=len(hist), n_rows=len(mem.rows()), dup_pairs=len(dups),
                          dups=dups[:4], collide_rows=sum(1 for r in mem.rows() if r.get("collision"))))
        last_hist = [(r["track_id"], r["tile"], [round(v) for v in r["box"]], r.get("t")) for r in hist]
        frames += 1
        t += dt
    dt_wall = time.perf_counter() - t_start
    print(f"[{tag}] 帧数={frames} 墙钟={dt_wall:.1f}s 平均推理={t_infer_sum/frames*1000:.0f}ms/帧 等效采样={frames/dt_wall:.2f}fps")
    for s in stats:
        if s["dup_pairs"]:
            print(f"   t={s['t']:6.2f} hist={s['n_hist']} 近距同牌重复对={s['dup_pairs']} {s['dups']}")
    max_dup = max(s["dup_pairs"] for s in stats)
    print(f"[{tag}] 最大重复对数={max_dup}，末态 history 条数={stats[-1]['n_hist']}，碰撞行数均值={sum(s['collide_rows'] for s in stats)/len(stats):.1f}")
    return stats

run(44.0, 70.0, 0.3, "dt0.3_44-70")
