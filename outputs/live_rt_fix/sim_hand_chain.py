import sys, json, time, copy
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mahjong.video import VideoFrameReader
from mahjong.vision_auto import get_vision_engine
from mahjong.rules import load_rules
from mahjong.table_memory import HandLock, HandStabilizer
from mahjong.tile_vote import TileVoter
from mahjong.live_server import HandEvidenceTracker, _filter_hand_rows, _hand_v2_enabled

eng = get_vision_engine(); eng.warmup()
rules = load_rules("config/hainan_rules.json")

gt_rows = [json.loads(l) for l in open("outputs/pkg_annot/labels_v4.jsonl", encoding="utf-8") if l.strip()]
hand_gt = [r for r in gt_rows if r.get("zone") == "我手牌"]
gt_by_t = {}
for r in hand_gt:
    gt_by_t.setdefault(round(r["t_ms"] / 1000.0, 3), []).append(r)

def gt_at(t):
    # 找 |t - t_gt| <= 0.35 的 GT（同帧重复标签去重按 t_ms）
    for tg, v in gt_by_t.items():
        if abs(tg - t) <= 0.35:
            return [x["tile"] for x in v], tg
    return None, None

def sim(span_lo, span_hi, dt, mode, recheck_gap=3.5, allow_fast_recheck=False):
    reader = VideoFrameReader("data/uploads/麻将素材1.mp4")
    hand_tracker = HandEvidenceTracker()
    hand_stab = HandStabilizer()
    hand_lock = HandLock()
    tile_voter = TileVoter()
    t = span_lo
    last_t_seen = None
    last_bucket = None
    last_hand_full_t = -1e9
    last_hand_boxes = []
    outputs = []   # (t, tiles)
    n_skip = 0
    n_relock = 0
    prev_gray = None
    while t <= span_hi + 1e-6:
        t = round(t, 3)
        frame = reader.read_at(t)
        last_t_before = last_t_seen
        # 与线上一致的 fast 判定（简化：无 chase）
        fast = (last_t_before is not None and (t - last_t_before) >= 1.8)
        need_hand = (
            (not hand_lock.locked)
            or (allow_fast_recheck and (t - last_hand_full_t) >= recheck_gap)
            or (not fast and (t - last_hand_full_t) >= recheck_gap)
            or (hand_tracker.change_pending() and (t - last_hand_full_t) >= 0.6)
        )
        skip_hand = not need_hand
        res = eng.analyze_frame(frame, rules, fast=fast, skip_hand=skip_hand,
                                hand_boxes_hint=(last_hand_boxes or None))
        if res.get("hand"):
            last_hand_boxes = [list(r["box"]) for r in res["hand"] if r.get("box")]
            if not res.get("hand_skipped"):
                last_hand_full_t = float(t)
        if res.get("hand_skipped"):
            res["hand_tiles"] = list(hand_lock.tiles) if hand_lock.locked else []
        # tile_voter（原地改 row['tile']）
        hand_rows = res.get("hand") or []
        if hand_rows:
            tile_voter.vote(t, hand_rows)
            res["hand_tiles"] = [str(r.get("tile") or "") for r in hand_rows]
        hand_skipped = bool(res.get("hand_skipped"))
        if hand_skipped:
            n_skip += 1
        hand_rows_v2 = (_filter_hand_rows(res.get("hand") or [], hand_tracker.band(), frame_h=frame.shape[0])[0]
                        if not hand_skipped else [])
        hs = hand_tracker.update(t, hand_rows_v2, observe=not hand_skipped, frame_h=frame.shape[0])
        if not hand_skipped and hs.get("reason") == "state_reset":
            hand_lock.reset(hs.get("tiles") or [], locked=True)
            hl = {"locked": True, "just_locked": False, "relocked": False}
        else:
            if mode == "legacy":
                lock_rows = hand_rows_v2 if hs.get("full") else []
            else:
                lock_rows = hand_rows_v2 if (hs.get("full") and hand_rows_v2) else None
            hl = hand_lock.update(t, lock_rows, allow_relock=True)
        if hand_lock.locked:
            relocked = bool(hl.get("just_locked") or hl.get("relocked"))
            if hl.get("relocked"):
                n_relock += 1
            if relocked:
                hand_stab.reset(hand_lock.tiles)
                hand_tracker.reset(hand_lock.tiles)
            elif not hand_skipped:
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
                    hand_stab.reset(hand_lock.tiles)
                    hand_tracker.reset(hand_lock.tiles)
            stable_tiles = list(hand_lock.tiles)
        else:
            stable_tiles = list(hs.get("tiles") or [])
            if not stable_tiles and not hand_tracker.current:
                stable_tiles = [str(x) for x in (res.get("hand_tiles") or [])]
        outputs.append((t, list(stable_tiles)))
        last_t_seen = t
        last_bucket = int(t)
        t += dt
    # 评估：GT 时间点取最近模拟输出
    c_total = g_total = p_total = 0
    exact = 0
    n_eval = 0
    bad_samples = []
    used_gt = set()
    for (ot, tiles) in outputs:
        g, tg = gt_at(ot)
        if g is None or tg in used_gt:
            continue
        # 只要该输出是该 GT 时间附近最后一次输出（更接近真实“看到”的结果）
        later = any(abs(ot2 - tg) <= 0.35 and ot2 > ot for ot2, _ in outputs)
        if later:
            continue
        used_gt.add(tg)
        n_eval += 1
        cg, ct = Counter(g), Counter(tiles)
        inter = sum((cg & ct).values())
        c_total += inter; g_total += len(g); p_total += len(tiles)
        if ct == cg:
            exact += 1
        elif len(bad_samples) < 8:
            bad_samples.append((round(tg, 1), len(g), len(tiles), sorted(g), sorted(tiles)))
    print(f"{mode:8s} dt={dt} gap={recheck_gap} fast_re={int(allow_fast_recheck)} | 评估GT帧={n_eval} "
          f"手牌一致: 正确牌数={c_total}/{g_total}({c_total/g_total*100:.1f}%) 精确率={c_total}/{p_total}({c_total/max(1,p_total)*100:.1f}%) "
          f"整手完全吻合帧={exact}/{n_eval} | 跳过手牌帧={n_skip} 重锁次数={n_relock}")
    return bad_samples

bad = []
print("=== 40–100s 模拟（当前线上节奏 dt≈1.2s）===")
bad += sim(40.0, 100.0, 1.2, "legacy")
bad += sim(40.0, 100.0, 1.2, "fixed")
bad += sim(40.0, 100.0, 1.2, "fixed", recheck_gap=1.5, allow_fast_recheck=True)
print("样例差异(legacy):")
for b in bad[:4]:
    print("  t=%s GT(%d)=%s\n       输出(%d)=%s" % (b[0], b[1], ' '.join(b[3]), b[2], ' '.join(b[4])))
