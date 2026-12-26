# -*- coding: utf-8 -*-
import sys, os, time, json, contextlib, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1].resolve()))
ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))

LOCK = Path("D:/AI-Projects/mahjong_ai_v1/outputs/pkg_live/_rt_locks/heavy_eval.lockdir")

@contextlib.contextmanager
def heavy_lock(role, timeout_s=1800):
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            os.mkdir(LOCK)
            (LOCK / "owner.json").write_text(json.dumps({"role": role, "pid": os.getpid(), "t0": t0}), encoding="utf-8")
            break
        except FileExistsError:
            if time.time() - t0 > timeout_s:
                raise TimeoutError("锁超时")
            time.sleep(5)
    try:
        yield
    finally:
        for f in LOCK.glob("*"):
            f.unlink()
        LOCK.rmdir()

with heavy_lock("main_miss_diag", 1800):
    from mahjong.video import VideoFrameReader
    from mahjong.vision_auto import get_vision_engine
    from mahjong.rules import load_rules, get_tile_spec
    import dead_ledger_eval_lib as L

    rules = load_rules(str(ROOT / "config/hainan_rules.json"))
    eng = get_vision_engine(); eng.warmup()
    print("providers 分类器:", eng._classifier.get_providers() if getattr(eng, "_classifier", None) else None)
    gt = L.gt_snapshots()
    gt40 = [(tg, g) for tg, g in sorted(gt.items()) if 40.0 <= tg <= 100.0]
    reader = VideoFrameReader(str(ROOT / "data/uploads/麻将素材1.mp4"))
    miss_reason = collections.Counter()
    det_miss_examples = []
    tot_gt = 0
    matched_full = 0
    matched_pre_table = 0
    fp_kept_non_gt = []
    for tg, glist in gt40:
        frame = reader.read_at(tg)
        res = eng.analyze_frame(frame, rules, fast=False, debug=True, roi=True)
        tot_gt += len(glist)
        # det_diag 里有全部原始框的去向
        dd = res.get("det_diag") or []
        # 对每个 GT 找最近原始框
        for g in glist:
            gx, gy = g.get("cx"), g.get("cy")
            if gx is None:
                continue
            # 算最近 det_diag 框中心
            best = None; bd = 1e9
            for d in dd:
                b = d["box"]
                dx = (b[0]+b[2])/2 - gx; dy = (b[1]+b[3])/2 - gy
                dist = (dx*dx + dy*dy) ** 0.5
                if dist < bd:
                    bd, best = dist, d
            # 看最终 table_rows 是否有正确牌名匹配
            m_ok = any(r["tile"] == g["tile"] and ((r["box"][0]+r["box"][2])/2 - gx)**2 + ((r["box"][1]+r["box"][3])/2 - gy)**2 <= 45**2 for r in res["table"])
            if m_ok:
                matched_full += 1
            # table 里位置匹配（不问牌名）
            p_ok = any(((r["box"][0]+r["box"][2])/2 - gx)**2 + ((r["box"][1]+r["box"][3])/2 - gy)**2 <= 45**2 for r in res["table"])
            if p_ok:
                matched_pre_table += 1
            else:
                # 漏检：归因
                if best is None or bd > 60:
                    miss_reason["无原始检测框(检测漏检)"] += 1
                    if len(det_miss_examples) < 12:
                        det_miss_examples.append((round(tg,2), g["tile"], round(gx), round(gy)))
                else:
                    rs = best.get("reject_reason") or best.get("status")
                    miss_reason[f"有框但被拒/去重({rs})"] += 1
    print(f"=== GPU analyze_frame 单帧对GT(40-100s, {len(gt40)}快照, {tot_gt}条GT) ===")
    print(f"最终 table 牌名+位置双对: {matched_full}/{tot_gt} ({matched_full/tot_gt*100:.1f}%)")
    print(f"仅位置在 table_rows 中(牌名可能错): {matched_pre_table}/{tot_gt} ({matched_pre_table/tot_gt*100:.1f}%)")
    print("位置漏检原因分布:")
    for k, v in miss_reason.most_common():
        print(f"  {v:3d}  {k}")
    print("纯无框样例(t, GT牌名, x, y):", det_miss_examples[:12])
