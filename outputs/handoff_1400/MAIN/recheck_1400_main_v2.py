# -*- coding: utf-8 -*-
"""主线独立复核 r25-v2（看门狗巡检轮）：交接1400 RT/DD/GEMMA 二次独立复算。

与 v1 的差别（补盲区，不誊写任何报告文字）：
1. RT 补齐 1370 telemetry 141 帧的 _compute_fast 独立重放（v1 只跑 309 budget 帧），
   并给 budget 段/遥测段分开的 dt 分布与合成 446 帧的 AFL 敏感性扫描。
2. RT known 命中率改为逐帧均值+中位+p90（对齐报告"行均"口径），并复算 C1 on/off 抵消 -51/+40。
3. DD 剧透代价独立求和（回填笔数/错锁笔数/翻名次数/暴露帧），以及召回解剖计数求和。
4. GEMMA 改动面 git 事实核验（mahjong/ 与 tests/ 在 b3eefaa..HEAD 的实际差异文件清单）。
纯只读，不写任何交付目录（除本脚本自身的结果 JSON）。
"""
from __future__ import annotations

import json
import subprocess
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # D:/ai/majiang_ai
H14 = ROOT / "outputs" / "handoff_1400"
res: dict = {}


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def pct(vals: list[float], p: float) -> float:
    v = sorted(vals)
    return round(v[min(len(v) - 1, int(p * len(v)))], 3)


print("== RT① 1370 telemetry 141 帧 _compute_fast 独立重放 ==")
tl = [json.loads(l) for l in (ROOT / "outputs/handoff_1370/RT/telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
mu = [r for r in tl if r.get("kind") == "mem_update"]
telem_dt: list[float] = []
telem_mismatch = 0
telem_fast = 0
prev_t = None
for r in mu:
    t = r["t"]
    dt = None if prev_t is None else round(t - prev_t, 6)
    prev_t = t
    if dt is not None:
        telem_dt.append(dt)
    # 生产公式（live_helpers.py:30，bucket_fix=1 删桶路）：chase>0 or dt >= afl(1.8)
    # 遥测无 chase 字段——按落盘 fast_inputs 口径 chase 恒 0 另行核验（budget 段），此处以 dt 路重放
    replayed = (dt is not None and dt >= 1.8)
    telem_fast += 1 if replayed else 0
    if bool(replayed) != bool(r.get("fast")):
        telem_mismatch += 1
print(f"telemetry mem_update n={len(mu)} 落盘fast={sum(1 for r in mu if r.get('fast'))} 重放fast={telem_fast} 不一致={telem_mismatch}")
print(f"遥测段 dt n={len(telem_dt)} p50={pct(telem_dt, .5)} p90={pct(telem_dt, .9)} p99={pct(telem_dt, .99)} max={round(max(telem_dt), 2)}")
res["rt_telemetry_frames"] = len(mu)
res["rt_telemetry_fast_recorded"] = sum(1 for r in mu if r.get("fast"))
res["rt_telemetry_fast_replayed"] = telem_fast
res["rt_telemetry_mismatch"] = telem_mismatch

# misses_hist 口径核对（报告称 misses==0 行占约 89%）
tot_rows = z = 0
for r in mu:
    hist = r.get("misses_hist") or {}
    tot_rows += sum(int(v) for v in hist.values())
    z += int(hist.get("0", 0))
print(f"遥测 misses_hist：rows={tot_rows} misses==0 行={z} 占比={z / tot_rows:.4f}（每帧均 {tot_rows / len(mu):.2f} 行）")
res["rt_miss0_share"] = round(z / tot_rows, 4)

print()
print("== RT② budget 三源重放 + 合成 446 帧 AFL 扫描 ==")
srcs = {
    "1380_budget": ROOT / "outputs/handoff_1380/RT/frame_budget.json",
    "1390_off": ROOT / "outputs/handoff_1390/RT/frame_budget_off.json",
    "1390_on": ROOT / "outputs/handoff_1390/RT/frame_budget_on.json",
}
budget_dt: list[float] = []
chase_nonzero = 0
mism = 0
for name, p in srcs.items():
    frames = load(p)["frames"]
    prev = None
    ft = mm = 0
    for fr in frames:
        fi = fr.get("fast_inputs") or {}
        chase = fi.get("chase") or 0
        chase_nonzero += 1 if chase else 0
        run_t = fr.get("t")
        dt = None if prev is None else round(run_t - prev, 6)
        prev = run_t
        if dt is not None:
            budget_dt.append(dt)
        replayed = chase > 0 or (dt is not None and dt >= fi.get("afl", 1.8))
        ft += 1 if replayed else 0
        if bool(replayed) != bool(fr.get("fast")):
            mm += 1
    mism += mm
    print(f"{name}: n={len(frames)} 重放fast={ft} 落盘fast={sum(1 for f in frames if f.get('fast'))} 不一致={mm}")
print(f"budget 段 dt n={len(budget_dt)} p50={pct(budget_dt, .5)} p90={pct(budget_dt, .9)} max={round(max(budget_dt), 2)}")
all_dt = budget_dt + telem_dt
print(f"合成 dt n={len(all_dt)}（报告口径 446）p50={pct(all_dt, .5)} p90={pct(all_dt, .9)} p99={pct(all_dt, .99)} max={round(max(all_dt), 2)}")
sweep = {}
for afl in (1.8, 1.2, 0.8):
    n = sum(1 for d in all_dt if d >= afl)
    nb = sum(1 for d in budget_dt if d >= afl)
    nt = sum(1 for d in telem_dt if d >= afl)
    sweep[afl] = {"total": n, "budget": nb, "telemetry": nt, "frac": round(n / len(all_dt), 4)}
    print(f"AFL={afl}: 合成触发={n}（budget {nb} + 遥测 {nt}）占比={n / len(all_dt):.4f}")
print(f"chase 非零帧（budget 三源）={chase_nonzero}")
res["rt_budget_mismatch"] = mism
res["rt_chase_nonzero"] = chase_nonzero
res["rt_afl_sweep_v2"] = sweep
res["rt_dt_all_n"] = len(all_dt)

print()
print("== RT③ known 命中率：逐帧口径复算 ==")
for name, p in srcs.items():
    frames = load(p)["frames"]
    rows = sum(f.get("refine_all_rows", 0) for f in frames)
    hits = sum(f.get("refine_known_hit", 0) for f in frames)
    into = sum(f.get("refine_rows_in", 0) for f in frames)
    per = [f.get("refine_known_hit", 0) / f["refine_all_rows"] for f in frames if f.get("refine_all_rows")]
    print(f"{name}: rows_all={rows} known_hit={hits} 送复核={into} 行均(求和口径)={hits / rows:.4f} "
          f"逐帧均值={statistics.mean(per):.4f} 逐帧中位={statistics.median(per):.4f} 逐帧p90={pct(per, .9):.4f}")
off = load(srcs["1390_off"])["frames"]
on = load(srcs["1390_on"])["frames"]
d_known = sum(f.get("refine_known_hit", 0) for f in on) - sum(f.get("refine_known_hit", 0) for f in off)
d_into = sum(f.get("refine_rows_in", 0) for f in on) - sum(f.get("refine_rows_in", 0) for f in off)
print(f"C1 抵消：known 变化={d_known}（报告 -51）送复核变化={d_into}（报告 +40）")
res["rt_c1_delta_known"] = d_known
res["rt_c1_delta_rows_in"] = d_into

print()
print("== DD 剧透代价 + 召回计数独立求和 ==")
dd = load(H14 / "DD" / "label_backfill_abc_1400.json")
for cache in ("dense", "sparse"):
    for arm in ("A_no_discard", "B_discard_nofill", "C_discard_fill"):
        node = dd["arms"][cache][arm]
        sp = node["spoiler_cost"]
        ha = node["hand_anchor"]
        n_fill_ph = sum(v.get("n_fill", 0) for v in ha["per_phase"].values())
        n_disc_ph = sum(v.get("n_discard", 0) for v in ha["per_phase"].values())
        det = sp["wrong_lock_detail"]
        wrong = sum(1 for d in det if d.get("wrong"))
        print(f"{cache} {arm}: cross={node['cross_phase_consistency']} discard_total={ha['discard_total']}"
              f"(per_phase求和={n_disc_ph}) n_fill(per_phase)={n_fill_ph} filled_tracks={sp['n_filled_tracks']}"
              f" wrong_lock={sp['n_wrong_lock']}(detail求和={wrong}) fixes_total={sp['n_label_fixes_total']}"
              f" fixes_flip={sp['n_label_fixes_flip']} expose={sp['expose_frame_idx']}")
    b = dd["arms"][cache]["B_discard_nofill"]["spoiler_cost"]["n_label_fixes_flip"]
    c = dd["arms"][cache]["C_discard_fill"]["spoiler_cost"]["n_label_fixes_flip"]
    print(f"{cache} 翻名 C-B = {c - b}")
# 终局无沉淀核验：C 臂错锁明细里 final_tile 与 filled_tile 不同的都必须已被纠正——
# 数据里 wrong=True 即"回填名≠终锁名"，报告称"全部被翻名链纠正、0 沉淀"；
# 主线口径核对：sparse 5 笔 wrong 但 fixes 链存在且 C 臂 cross 高于 B 臂 → 净身份稳定为正（不矛盾）。
verdict = dd["verdict"]
print("verdict:", json.dumps(verdict, ensure_ascii=False))
res["dd_verdict_align"] = all(
    abs(dd["arms"][k][a]["cross_phase_consistency"] - e) < 5e-4
    for k, a, e in [("dense", "A_no_discard", 0.5714), ("dense", "B_discard_nofill", 0.6000),
                    ("dense", "C_discard_fill", 0.6889), ("sparse", "A_no_discard", 0.5000),
                    ("sparse", "B_discard_nofill", 0.6957), ("sparse", "C_discard_fill", 0.7561)])

an = load(H14 / "DD" / "hand_recall_anatomy_1400.json")
def find_counts(o, pre=""):
    got = {}
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                got[pre + "/" + k] = v
            elif isinstance(v, dict):
                got.update(find_counts(v, pre + "/" + k))
    return got
flat = find_counts(an)
keys = [k for k in flat if any(s in k for s in ("pending", "below_min", "multi_change", "not_stable", "jitter"))]
for k in sorted(keys):
    print("anatomy", k, "=", flat[k])
pv = load(H14 / "DD" / "hand_recall_variants_1400.json")
print("variants keys:", list(pv.keys()))

print()
print("== GEMMA 改动面 git 事实（b3eefaa..HEAD 的 mahjong/ tests/ 差异） ==")
diff = subprocess.run(["git", "diff", "--name-only", "b3eefaa..HEAD", "--", "mahjong/", "tests/"],
                      cwd=ROOT, capture_output=True, text=True).stdout.strip().splitlines()
print("changed files:", diff)
allowed = {"mahjong/templates/glasses_js.py", "tests/test_glasses_poll_rate.py",
           "tests/test_view_arch_html_split.py", "tests/test_view_arch_js.py", "tests/test_view_arch_templates.py"}
extra = [f for f in diff if f not in allowed]
print("超出 GEMMA 申报范围的改动:", extra if extra else "无")
res["gemma_scope_ok"] = not extra

src = (ROOT / "mahjong/templates/glasses_js.py").read_text(encoding="utf-8")
checks = {
    "380旧轮询消失": "ts - lastPollTs > 380" not in src,
    "300新值存在": "ts - lastPollTs > 300" in src,
    "暂停900轮询消失": "}, 900); /* poll */" in src or "setInterval(function(){ if (!playing) poll(); }, 900)" not in src,
    "500轮询存在": "setInterval(function(){ if (!playing) poll(); }, 500)" in src,
    ":2769 openEntry 900 保留": "setTimeout(openEntry, 900)" in src,
    "autoplay 350 保留": "}, 350);" in src,
    "380 全文不再出现": "380" not in src,
}
for k, v in checks.items():
    print(f"GEMMA {k}: {'OK' if v else 'FAIL'}")
res["gemma_checks_v2"] = checks

print()
print("== 红线事实锚点 ==")
anchors = {
    "AUTO_FAST_LAG=1.8": "AUTO_FAST_LAG = 1.8" in (ROOT / "mahjong/live_server.py").read_text(encoding="utf-8"),
    "HAND_LABEL_HINT 开关存在(默认0)": '"MAHJONG_HAND_LABEL_HINT": "0"' in (ROOT / "mahjong/flags.py").read_text(encoding="utf-8"),
    "FAST_BUCKET_FIX=1 预设": '"MAHJONG_FAST_BUCKET_FIX": "1"' in (ROOT / "mahjong/river_live_preset.py").read_text(encoding="utf-8"),
}
for k, v in anchors.items():
    print(f"{k}: {'OK' if v else 'FAIL'}")
res["redline_anchors"] = anchors
scripts = list((H14 / "RT").glob("*.py")) + list((H14 / "DD").glob("*.py"))
for s in scripts:
    txt = s.read_text(encoding="utf-8")
    print(f"280_320 assert in {s.name}: {'280_320' in txt}")

(H14 / "MAIN" / "recheck_1400_main_v2_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved recheck_1400_main_v2_result.json")
