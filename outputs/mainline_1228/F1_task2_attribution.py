# -*- coding: utf-8 -*-
"""F1 任务 2：闪烁逐环归因（B0 稠密 + step0.9/1.2，逐帧 8 环存活 + 第一致因 + 消失时长分布）。"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import P1_replay_lib as P1  # noqa: E402
import F1_replay as FR  # noqa: E402
import F1_metrics as FM  # noqa: E402

OUT = HERE / "F1_attribution.json"


def main():
    d = P1.load_cache(P1.DENSE_NAME)
    out = {}
    for tag, items in (
        ("dense0.3", d),
        ("step0.9_ph0.0", P1.resample_with_phase(d, 0.9, 0.0)),
        ("step1.2_ph0.0", P1.resample_with_phase(d, 1.2, 0.0)),
    ):
        res = FR.run_f1_replay(items, policy="known_strip" if tag == "dense0.3" else "prod_fast_exact",
                               collect_stages=True, strict_lock=True, use_stab=False, use_bowl=True,
                               white_guard=True, recheck_n=0)
        A = FM.stage_attributor()
        for sn in res["stages"]:
            A.feed(sn["t"], sn["ids"], sn["rows"])
        summ = A.summary()
        # 案例增强：重入事件的行字段（低置信/冲突/去重线索）
        out[tag] = summ
        print(f"[{tag}] 重入={summ['n_reentry']} 永久={summ['n_permanent']}")
        print("  第一致因:", json.dumps(summ["first_cause_reentry"], ensure_ascii=False))
        print("  消失帧数分布:", summ["reentry_gap_hist"])
        print("  永久消失按致因:", json.dumps(summ["permanent_by_cause"], ensure_ascii=False))
        for ev in summ["events"][:8]:
            row = ev.get("row") or {}
            print("   ev: tid={} cause={} gap={} t_dis={:.2f} tile={} conf={} det={} cls={} settled={} state={} conflict={}".format(
                ev["tid"], ev["cause"], ev["gap"], ev["t_dis"], row.get("tile"), row.get("conf"),
                row.get("det_tile"), row.get("class_conf"), row.get("settled"), row.get("track_state"),
                row.get("conflict")))
    # 补充：dense 上各环节每帧存活行数的波动（哪些环最抖）
    res = FR.run_f1_replay(d, policy="known_strip", collect_stages=True, strict_lock=True,
                           use_stab=False, use_bowl=True, white_guard=True, recheck_n=0)
    flip = {}
    for s in ("history_rows", "drop_stale", "dead_ledger", "hand_band", "fp_filter", "meldzone", "bowl", "unowned"):
        fl = 0
        prev = None
        for sn in res["stages"]:
            ids = sn["ids"][s]
            if prev is not None:
                gone = len(prev - ids)
                fl += gone
            prev = ids
        flip[s] = fl
    out["dense_stage_departure_totals"] = flip
    print("稠密各环累计离场行次:", json.dumps(flip))
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
