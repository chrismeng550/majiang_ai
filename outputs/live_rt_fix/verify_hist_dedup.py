import sys, json, pickle, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mahjong.video import VideoFrameReader
from mahjong.vision_auto import get_vision_engine
from mahjong.rules import load_rules, get_tile_spec
from mahjong.table_memory import TableMemory, tile_distance

rules = load_rules("config/hainan_rules.json")
spec = get_tile_spec(rules)
copies = {t: int(spec.copies.get(t, 4)) for t in spec.tiles}
cache_p = Path("outputs/live_rt_fix/cache_frames_40_100.pkl")
if cache_p.exists():
    cached = pickle.loads(cache_p.read_bytes())
else:
    eng = get_vision_engine(); eng.warmup()
    reader = VideoFrameReader("data/uploads/麻将素材1.mp4")
    cached = []
    t = 40.0
    while t <= 100.0:
        t = round(t, 3)
        f = reader.read_at(t)
        res = eng.analyze_frame(f, rules, fast=False, roi=False)
        cached.append((t, res.get("table") or [], res.get("hand_tiles") or []))
        t += 0.3
    cache_p.write_bytes(pickle.dumps(cached))
print("缓存帧数:", len(cached))

def run(dedup):
    mem = TableMemory(copies, live_tracking=True, lock_min_hits=2, occlude_after=4, ownership=False,
                      hist_dedup=dedup)
    n_frames_with_dup = 0
    dup_max = 0
    hist_last = []
    tot_len = 0
    for (t, table, hand) in cached:
        mem.update(t, table, hand_tiles=hand)
        hist = mem.history_rows()
        tot_len += len(hist)
        dups = 0
        for i, a in enumerate(hist):
            for b in hist[i+1:]:
                if a["tile"] == b["tile"] and tile_distance(a["box"], b["box"]) < 1.0:
                    dups += 1
        if dups:
            n_frames_with_dup += 1
        dup_max = max(dup_max, dups)
        hist_last = [(r["track_id"], r["tile"]) for r in hist]
    return dict(含重复帧数=n_frames_with_dup, 最大重复对=dup_max, 末态条数=len(hist_last),
                平均条数=round(tot_len/len(cached), 2))

for d in (False, True):
    print(f"hist_dedup={d}:", run(d))
