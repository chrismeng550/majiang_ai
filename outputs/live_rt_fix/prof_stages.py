import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mahjong.video import VideoFrameReader
from mahjong import vision_auto as va
from mahjong.rules import load_rules, get_tile_spec

eng = va.get_vision_engine()
t0 = time.perf_counter()
ok = eng.warmup()
print(f"engine available={eng.available} warmup={ok} ({time.perf_counter()-t0:.2f}s)")
print("hand_detector loaded:", getattr(eng, "_hand_detector", None) is not None)
print("cls batch size default:", va.CLS_BATCH_SIZE)

rules = load_rules("config/hainan_rules.json")
allowed = set(get_tile_spec(rules).tiles)

# 细分计时
orig = {}
def wrap(name, label):
    orig[name] = getattr(eng, name)
    def w(*a, **kw):
        t = time.perf_counter()
        try:
            return orig[name](*a, **kw)
        finally:
            acc[label] = acc.get(label, 0.0) + (time.perf_counter() - t)
    setattr(eng, name, w)
acc = {}
wrap("_detect", "t_detect_calls")
wrap("_classify_tensors", "t_cls")
wrap("_repair_hand_rows", "t_repair")
wrap("_rescue_hand_oversize", "t_rescue")
wrap("_refine_table_rows", "t_refine")
wrap("_hand_tta_tensors", "t_tta_build")

reader = VideoFrameReader("data/uploads/麻将素材1.mp4")
ts = [45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0]
det_calls = []
orig_d = orig["_detect"]
def d_count(*a, **kw):
    r = orig_d(*a, **kw)
    det_calls.append(len(r))
    return r
eng._detect = d_count

print("t | read | full | fast | skip_hand | det_calls(ms/count) | cls_ms | hand_n | table_n")
for t in ts:
    acc.clear(); det_calls.clear()
    t0 = time.perf_counter()
    frame = reader.read_at(t)
    tr = time.perf_counter() - t0
    acc.clear(); det_calls.clear()
    t1 = time.perf_counter()
    res = eng.analyze_frame(frame, rules, fast=False)
    full = time.perf_counter() - t1
    det_info = [(round(d, 1)) for d in det_calls]
    acc_full = dict(acc)
    det_full = list(det_calls)
    t2 = time.perf_counter()
    res_fast = eng.analyze_frame(frame, rules, fast=True)
    fast_t = time.perf_counter() - t2
    t3 = time.perf_counter()
    res_skip = eng.analyze_frame(frame, rules, fast=False, skip_hand=True)
    skip_t = time.perf_counter() - t3
    print(f"{t:4.0f} | {tr*1000:4.0f} | {full*1000:5.0f}ms | {fast_t*1000:5.0f}ms | {skip_t*1000:5.0f}ms | "
          f"{list(zip(det_full, [round(x*1000) for x in []])) and ''}{[(round(0)) for _ in []]}{''} "
          f"detect_ms={round(acc_full.get('t_detect_calls',0)*1000)} n_det={det_full} cls_ms={round(acc_full.get('t_cls',0)*1000)} "
          f"repair_ms={round(acc_full.get('t_repair',0)*1000)} rescue_ms={round(acc_full.get('t_rescue',0)*1000)} "
          f"refine_ms={round(acc_full.get('t_refine',0)*1000)} | hand={len(res['hand']):2d} table={len(res['table']):2d}")
    print("     hand_tiles:", " ".join(res.get("hand_tiles") or []))
