# -*- coding: utf-8 -*-
import sys, pickle, random
sys.path.insert(0, "outputs/pkg_live")
import eval_dynamic_ab as E
import dead_ledger_eval_lib as L
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.fp_filter_cand import apply_fp_filter

items = pickle.loads(open("outputs/pkg_live/cache_dyn_40_100_s3_v5.pkl", "rb").read())

def eval_seq(seq, ho=0.9):
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
                        handover_dist=ho)
    frames = []
    for it in seq:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        h = filter_dead_history_rows(h, hide_occluded=True)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        h = apply_fp_filter(h, now_t=float(t), tracks=all_tr)
        frames.append((float(t), [{"tile": str(r.get("tile") or ""), "box": list(r["box"])}
                                  for r in h if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]))
    m = L.eval_frames(frames, (40, 100))
    return m["precision"], m["recall"], m["top1"], m["correct"]

print("=== 均匀 vs 非均匀抽帧对同一账本的影响（纯离线缓存）===")
print("均匀0.3s全序列(ho=0.9):", [round(x, 4) for x in eval_seq(items, 0.9)])
print("均匀0.3s全序列(ho=0.5):", [round(x, 4) for x in eval_seq(items, 0.5)])

# 模拟非均匀间隔（相邻帧随机漏抽 1~2 帧 → 间隔在 0.3 / 0.6 / 0.9 跳变），各跑 5 个随机种子
for seed in range(5):
    rng = random.Random(seed)
    seq = []
    i = 0
    while i < len(items):
        seq.append(items[i])
        i += rng.choice([1, 1, 2, 2, 3])  # 间隔 0.3~0.9s 非均匀跳
    p, r, t1, c = eval_seq(seq, 0.5)
    print(f"非均匀(0.3~0.9s跳变) seed={seed} 帧数={len(seq)}: P={p:.3f} R={r:.3f} Top1={t1:.3f} correct={c}")
