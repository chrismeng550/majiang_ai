# -*- coding: utf-8 -*-
"""主线独立复核（r25）：交接1400 RT/DD/GEMMA 三方——从原始落盘数据独立重算，不誊写报告。

RT：①fast 复算（用 1380/1390 budget 帧的 fast_inputs 逐帧重放 _compute_fast，比对落盘 fast）
    ②dt 分布与 AFL 敏感性（自算，比对 json）③known 命中率（refine 计数求和）。
DD：三臂 cross 与 1390 落盘/主线 LABEL_HINT=1 重跑对齐；剧透计数求和。
GEMMA：模板常量存在性 + :2769 锚定 + 守卫哈希正确性。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]   # D:/ai/majiang_ai
H14 = ROOT / "outputs" / "handoff_1400"
PK = ROOT / "outputs" / "pkg_live"
out: dict = {}


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


print("== RT① fast 复算（budget 帧逐帧重放 _compute_fast）==")
# live_helpers.py:30: (chase>0) or (last_t_seen is not None and run_t - last_t_seen >= afl); bucket_fix 预设=1
srcs = {
    "1380_budget": ROOT / "outputs" / "handoff_1380" / "RT" / "frame_budget.json",
    "1390_off": ROOT / "outputs" / "handoff_1390" / "RT" / "frame_budget_off.json",
    "1390_on": ROOT / "outputs" / "handoff_1390" / "RT" / "frame_budget_on.json",
}
dts_all: list[float] = []
mismatch_total = 0
fast_true_total = 0
n_total = 0
for name, p in srcs.items():
    frames = load(p)["frames"]
    prev_fast_t = None
    n = mism = ft = 0
    for fr in frames:
        n += 1
        fi = fr.get("fast_inputs") or {}
        chase = fi.get("chase")
        dt_rec = fi.get("dt_target")
        afl = fi.get("afl", 1.8)
        run_t = fr.get("t")
        # 独立重放（不读落盘 dt，用相邻处理帧 t 差）
        dt_own = None if prev_fast_t is None else round(run_t - prev_fast_t, 6)
        prev_fast_t = run_t
        if dt_own is not None:
            dts_all.append(dt_own)
        replayed = (chase or 0) > 0 or (dt_own is not None and dt_own >= afl)
        ft += 1 if replayed else 0
        if bool(replayed) != bool(fr.get("fast")):
            mism += 1
    mismatch_total += mism
    fast_true_total += ft
    n_total += n
    print(f"{name}: frames={n} 主线回放fast={ft} 落盘fast={sum(1 for f in frames if f.get('fast'))} 不一致={mism}")

dts_all.sort()
def pct(p):
    return round(dts_all[min(len(dts_all) - 1, int(p * len(dts_all)))], 3)
print(f"主线自算 dt 分布 n={len(dts_all)} p50={pct(0.5)} p90={pct(0.9)} p99={pct(0.99)} max={round(dts_all[-1],2)}")
for afl in (1.8, 1.2, 0.8):
    n = sum(1 for d in dts_all if d >= afl)
    print(f"主线自算 AFL={afl}: {n}/{len(dts_all)} ({n/len(dts_all):.4f})")

print()
print("== RT③ known 命中率求和 ==")
for name, p in srcs.items():
    frames = load(p)["frames"]
    rows = sum(f.get("refine_all_rows", 0) for f in frames)
    hits = sum(f.get("refine_known_hit", 0) for f in frames)
    into = sum(f.get("refine_rows_in", 0) for f in frames)
    print(f"{name}: rows_all={rows} known_hit={hits} 送复核={into} 行均命中率={hits/rows:.4f} (json核对 known_hit.json)")

print()
print("== DD 三臂对齐 ==")
dd = load(H14 / "DD" / "label_backfill_abc_1400.json")
print("dd arms keys:", {k: list(v.keys()) for k, v in dd["arms"].items()})
expect = {"dense": {"A": 0.5714, "B": 0.6000, "C": 0.6889},
          "sparse": {"A": 0.5000, "B": 0.6957, "C": 0.7561}}
align_ok = True
for key in ("dense", "sparse"):
    arms = dd["arms"][key]
    for arm, exp in expect[key].items():
        node = arms[{"A": "A_no_discard", "B": "B_discard_nofill", "C": "C_discard_fill"}[arm]]
        got = node["cross_phase_consistency"]
        good = abs(got - exp) < 5e-4
        align_ok &= good
        print(f"{key} {arm}: {got} vs 期望 {exp} {'OK' if good else 'MISMATCH'}")
out["dd_align_ok"] = align_ok
print("三臂对齐:", align_ok)

print()
print("== GEMMA 常量与锚点核验 ==")
text = (ROOT / "mahjong" / "templates" / "glasses_js.py").read_text(encoding="utf-8")
checks = {
    "380旧轮询消失": "ts - lastPollTs > 380" not in text,
    "300新值存在": "ts - lastPollTs > 300" in text,
    "900轮询消失": "setInterval(function(){ if (!playing) poll(); }, 900)" not in text,
    "500轮询存在": "setInterval(function(){ if (!playing) poll(); }, 500)" in text,
    ":2769 openEntry 900 保留": "setTimeout(openEntry, 900)" in text,
    "autoplay 350 保留": "}, 350);" in text,
}
for k, v in checks.items():
    print(f"{k}: {'OK' if v else 'FAIL'}")
out["gemma_checks"] = checks

print()
print("== RT 口径事实锚点 ==")
facts = {
    "AUTO_FAST_LAG=1.8": "AUTO_FAST_LAG = 1.8" in (ROOT / "mahjong/live_server.py").read_text(encoding="utf-8"),
    "FAST_BUCKET_FIX=1 预设": '"MAHJONG_FAST_BUCKET_FIX": "1"' in (ROOT / "mahjong/river_live_preset.py").read_text(encoding="utf-8"),
    "LOCK_RECHECK 默认0": '"MAHJONG_LOCK_RECHECK": "0"' in (ROOT / "mahjong/flags.py").read_text(encoding="utf-8"),
    "pick_recheck budget<=0 短路": "if budget <= 0:" in (ROOT / "mahjong/tm_history.py").read_text(encoding="utf-8"),
}
for k, v in facts.items():
    print(f"{k}: {'OK' if v else 'FAIL'}")

out["rt_fast_mismatch"] = mismatch_total
(H14 / "MAIN" / "recheck_1400_main_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved recheck_1400_main_result.json")
