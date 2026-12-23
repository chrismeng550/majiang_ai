import sys, json, pickle, time, copy
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mahjong.video import VideoFrameReader
from mahjong.vision_auto import get_vision_engine
from mahjong.rules import load_rules
from mahjong.table_memory import HandLock, HandStabilizer
from mahjong.tile_vote import TileVoter
from mahjong.live_server import HandEvidenceTracker, _filter_hand_rows

eng = get_vision_engine(); eng.warmup()
rules = load_rules("config/hainan_rules.json")
gt_rows = [json.loads(l) for l in open("outputs/pkg_annot/labels_v4.jsonl", encoding="utf-8") if l.strip()]
hand_gt = [r for r in gt_rows if r.get("zone") == "我手牌"]
gt_by_frame = {}
for r in hand_gt:
    gt_by_frame.setdefault(r["frame"], []).append(r)
# 只取 GT 张数 >=10 的“完整手牌”帧作真值参照
gt_items = []
for f, v in gt_by_frame.items():
    if len(v) >= 10:
        tms = int(f.split("_")[1].replace("ms", ""))
        gt_items.append((tms / 1000.0, f, [x["tile"] for x in v]))
gt_items.sort()
print("完整手牌 GT 帧(>=10张):", len(gt_items), "时间范围:", gt_items[0][0], "~", gt_items[-1][0])

def collect(span_lo, span_hi, dt):
    reader = VideoFrameReader("data/uploads/麻将素材1.mp4")
    t = span_lo
    out = []
    while t <= span_hi + 1e-6:
        t = round(t, 3)
        f = reader.read_at(t)
        # 始终算完整手牌观测（缓存），模拟时按各策略决定是否“使用”
        res = eng.analyze_frame(f, rules, fast=False, skip_hand=False, roi=False)
        out.append((t, res.get("hand") or []))
        t += dt
    return out

cache_p = Path("outputs/live_rt_fix/hand_obs_cache.pkl")
if cache_p.exists():
    cached = pickle.loads(cache_p.read_bytes())
else:
    cached = []
    for (a, b) in ((41.0, 100.0), (296.0, 312.0)):
        cached.extend(collect(a, b, 0.9))
    cache_p.write_bytes(pickle.dumps(cached))
print("缓存观测帧:", len(cached))

def run_policy(tag, recheck_gap, allow_fast_recheck, legacy, auto_fast_lag=1.8):
    hand_tracker = HandEvidenceTracker()
    hand_stab = HandStabilizer()
    hand_lock = HandLock()
    tile_voter = TileVoter()
    last_hand_full_t = -1e9
    last_t_seen = None
    outs = []
    n_relock = 0
    for (t, hand_rows_full) in cached:
        fast = (last_t_seen is not None and (t - last_t_seen) >= auto_fast_lag)
        need_hand = ((not hand_lock.locked)
                     or (allow_fast_recheck and (t - last_hand_full_t) >= recheck_gap)
                     or (not fast and (t - last_hand_full_t) >= recheck_gap)
                     or (hand_tracker.change_pending() and (t - last_hand_full_t) >= 0.6))
        skip_hand = not need_hand
        rows = copy.deepcopy(hand_rows_full) if not skip_hand else []
        if rows:
            last_hand_full_t = t
        if rows:
            tile_voter.vote(t, rows)
        hand_rows_v2 = (_filter_hand_rows(rows, hand_tracker.band(), frame_h=1080)[0] if not skip_hand else [])
        hs = hand_tracker.update(t, hand_rows_v2, observe=not skip_hand, frame_h=1080)
        if not skip_hand and hs.get("reason") == "state_reset":
            hand_lock.reset(hs.get("tiles") or [], locked=True)
            hl = {"locked": True}
        else:
            if legacy:
                lr = hand_rows_v2 if hs.get("full") else []
            else:
                lr = hand_rows_v2 if (hs.get("full") and hand_rows_v2) else None
            hl = hand_lock.update(t, lr, allow_relock=True)
        if hand_lock.locked:
            relocked = bool(hl.get("just_locked") or hl.get("relocked"))
            if hl.get("relocked"):
                n_relock += 1
            if relocked:
                hand_stab.reset(hand_lock.tiles); hand_tracker.reset(hand_lock.tiles)
            elif not skip_hand:
                _added = [str(x) for x in (hs.get("added") or [])]
                _discard = hs.get("discard")
                if hs.get("reason") == "draw_jitter":
                    for _just in [str(x) for x in (hs.get("removed") or [])]:
                        if _just in hand_lock.tiles:
                            hand_lock.apply_discard(t, _just)
                if _added and (not hs.get("removed") or _discard):
                    for _a in _added:
                        hand_lock.apply_draw(t, _a)
                if _discard and hand_lock.apply_discard(t, _discard):
                    hand_stab.reset(hand_lock.tiles); hand_tracker.reset(hand_lock.tiles)
            tiles = list(hand_lock.tiles)
        else:
            tiles = list(hs.get("tiles") or [])
        outs.append((t, tiles, [r["tile"] for r in rows] if not skip_hand else None))
        last_t_seen = t
    # 评估：GT 时刻 ±0.45s 内最近一次输出
    c = g = p = exact = n = 0
    obs_c = 0
    diffs = []
    for (tg, f, gtiles) in gt_items:
        cand = [o for o in outs if abs(o[0] - tg) <= 0.45]
        if not cand:
            continue
        ot, tiles, obs = cand[-1]
        n += 1
        cg, ct = Counter(gtiles), Counter(tiles)
        inter = sum((cg & ct).values())
        c += inter; g += len(gtiles); p += len(tiles)
        if cg == ct:
            exact += 1
        if obs is not None:
            co = sum((cg & Counter(obs)).values())
            obs_c += co
        if diffs and len(diffs) < 0 or inter < len(gtiles):
            diffs.append((round(tg, 1), len(gtiles), len(tiles), sorted(gtiles), sorted(tiles)))
    print(f"{tag:28s}: GT帧={n} 正确牌数={c}/{g}({c/g*100:.1f}%) 精确率={c/max(1,p)*100:.1f}% 整手吻合={exact}/{n} 重锁={n_relock}")
    return diffs[:3]

d1 = run_policy("legacy(线上现状)", 3.5, False, True)
d2 = run_policy("fixed(None不清零)", 3.5, False, False)
d3 = run_policy("fixed+gap2.0+fast复核", 2.0, True, False)
d4 = run_policy("fixed+gap1.2+fast复核", 1.2, True, False)
print("样例(legacy):", d1[:2])
print("样例(fixed+gap1.2):", d4[:2])
