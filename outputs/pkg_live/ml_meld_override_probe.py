# -*- coding: utf-8 -*-
"""ML 探针：验证「挡掉 t=60.7 假副露导致 R 掉 4pp」的根因是不是 _set_meld_override 轮转锚点丢失。

只读 pkl 缓存，等价复刻 _detect_melds 的 monkeypatch，只在被挡掉的那条副露上额外保留/不保留 override。
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import a_fp_filter_eval as A  # noqa: E402
import dead_ledger_eval_lib as L  # noqa: E402
import ml_meld_gate_eval as M  # noqa: E402
from mahjong.table_memory import TableMemory  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402


def probe(keep_override: bool):
    """在 recent_m0 门基础上，若 t≈60.7 下家碰白板被挡，则按 keep_override 决定是否仍设轮转锚点。"""
    base_detect = M.make_detect_melds_gated({"enabled": True, "recent_max_misses": 0, "prev_gate": False})
    injected = {"done": False}

    def detect(self, t):
        before = len(self.melds)
        base_detect(self, t)
        if keep_override and not injected["done"] and 60.0 <= t <= 61.5 and len(self.melds) == before:
            # 被挡掉的 t=60.7「下家 peng 白板」：仅补轮转锚点（不改 melds / 不划走真牌）
            self._set_meld_override("下家")
            injected["done"] = True

    TableMemory._detect_melds = detect
    ro = M.replay_cache(A.CACHE_DENSE[0], {"enabled": False})  # replay_cache 内部会重设 _detect_melds，需包在后面
    # 重新用我们的 detect 跑一次
    TableMemory._detect_melds = detect
    return ro


def main():
    # 直接复制 replay_cache 循环，但固定使用我们注入的 detect
    for keep in (False, True):
        base_detect = M.make_detect_melds_gated({"enabled": True, "recent_max_misses": 0, "prev_gate": False})
        injected = {"done": False}

        def make_detect(k):
            def detect(self, t):
                before = len(self.melds)
                base_detect(self, t)
                if k and not injected["done"] and 60.0 <= t <= 61.5 and len(self.melds) == before:
                    self._set_meld_override("下家")
                    injected["done"] = True
            return detect

        TableMemory._detect_melds = make_detect(keep)
        ro = M.replay_cache(A.CACHE_DENSE[0], {"enabled": False})
        # replay_cache 重置了 _detect_melds，需要手动替换成 make_detect 再跑一次
        TableMemory._detect_melds = make_detect(keep)
        import pickle
        from mahjong.vision_auto import _box_in_known
        from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history
        from mahjong.dead_ledger import filter_dead_history_rows
        from mahjong.fp_filter_cand import apply_fp_filter
        items = pickle.loads((LIVE / A.CACHE_DENSE[0]).read_bytes())
        mem = A.E.make_memory(
            row_box_mode="current", refresh_moved=True, strong_refresh=True,
            strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
            meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
        )
        frames = []
        for it in items:
            t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
            ids = mem.pick_recheck_ids(t, 4)
            known = mem.locked_boxes(motion, exclude_ids=ids)
            rows_in = [A.E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
            mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
            all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
            v = _drop_stale_occluded_history(mem.history_rows(), all_tr, max_misses=8)
            v = filter_dead_history_rows(v, hide_occluded=True)
            v = _filter_hand_band_history(v, [], 1920, 1080)
            v = apply_fp_filter(v, now_t=float(t), tracks=all_tr)
            frames.append((float(t), [{"tile": str(r.get("tile") or ""), "box": list(r.get("box") or [])} for r in v]))
        m = L.eval_frames(frames, A.CACHE_DENSE[1])
        print(f"keep_override={keep} injected={injected['done']} P={m['precision']:.4f} R={m['recall']:.4f} "
              f"top1={m['top1']:.4f} churn={m['churn']['removed_events']}/{m['churn']['renamed_at_pos_events']}/{m['churn']['order_inversions']}", flush=True)


if __name__ == "__main__":
    main()
