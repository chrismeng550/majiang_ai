# -*- coding: utf-8 -*-
"""分解离线回放中 _ml_r8_stale_replace_check 被各保护项拦截 / cls_skipped 拦截的比例（进程内统计）。"""
import sys, os, json
from collections import Counter
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
for p in (str(ROOT), str(ROOT / "outputs/pkg_live"), str(ROOT / "outputs/handoff_1226")):
    sys.path.insert(0, p)
from safe_lock import safe_lock
from mahjong.table_memory import TableMemory

cnt = Counter()
orig_check = TableMemory._ml_r8_stale_replace_check
orig_obs = TableMemory._observe


def wrapped_check(self, tr, d, t):
    cnt["enter_check"] += 1
    for flag in ("user_fixed", "event_frozen", "mark_key", "claimed", "meld_id", "pending_association"):
        if getattr(tr, flag, None) not in (False, None):
            cnt[f"prot_{flag}"] += 1
    if (tr.user_fixed or tr.event_frozen or tr.mark_key is not None or tr.claimed
            or tr.meld_id is not None or tr.pending_association):
        cnt["blocked_by_protection"] += 1
        return  # 与生产钩子完全一致的提前返回（后面再调用一次原逻辑仅做原因统计？不，只统计不改行为）
    orig_check(self, tr, d, t)


TableMemory._ml_r8_stale_replace_check = wrapped_check
orig_obs = TableMemory._observe
state_reasons = Counter()
import mahjong.ml_r8_stale_label_replace_cand as C
orig_s_obs = C.StaleReplaceState.observe


def s_wrap(self, track, det, t):
    dec = orig_s_obs(self, track, det, t)
    state_reasons[dec.reason] += 1
    return dec


C.StaleReplaceState.observe = s_wrap

# 复用离线 replay（含 white_fix 默认开）
sys.path.insert(0, str(ROOT / "outputs/handoff_1226/ML_r9/scripts"))
import eval_offline_r9 as R

os.environ["MAHJONG_ML_R8_STALE_REPLACE"] = "1"
os.environ.pop("MAHJONG_WHITE_FIX", None)
out = {}
with safe_lock("ML_r9_breakdown", 1800):
    for name, cache in R.CACHES.items():
        cnt.clear()
        state_reasons.clear()
        R.replay(cache)
        out[name] = {"guard_counts": dict(cnt), "state_reasons": dict(state_reasons)}
        print(name, json.dumps(out[name], ensure_ascii=False), flush=True)
(ROOT / "outputs/handoff_1226/ML_r9/ml_r9_blocked_breakdown.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
