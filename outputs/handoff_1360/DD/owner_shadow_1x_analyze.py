# -*- coding: utf-8 -*-
"""DD R17 分析：读真机 2 趟 owner pass JSON，按 seq 槽位算跨趟一致率/落定后改写/落定/来源分布。

落定两种口径：
  locked  = owner_locked==True（生产"判稳且保持"信号，HUD 展示门槛）
  attrib  = owner∈ZONES 且 owner_source∈{turn,turn_recovered,hand,origin,meld_takeover}（有归属判定，非 det/collision/meld_zone）
跨趟按 seq 对齐（同段同 worker，seq 应可比；seq 错位本身也是不稳定）。
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ZONES = ("我", "下家", "对家", "上家")
ATTRIB_SRC = ("turn", "turn_recovered", "hand", "origin", "meld_takeover")


def timelines(pass_json):
    tl = {}
    for t, rows in pass_json["frames"]:
        for r in rows:
            tl.setdefault(int(r["seq"]), []).append((float(t), r))
    return {s: sorted(v, key=lambda x: x[0]) for s, v in tl.items()}


def first_settle(tl, mode):
    for t, r in tl:
        if mode == "locked" and r["owner_locked"]:
            return t, r["owner"], r["owner_source"]
        if mode == "attrib" and r["owner"] in ZONES and r["owner_source"] in ATTRIB_SRC:
            return t, r["owner"], r["owner_source"]
    return None


def rewrites(tl, mode):
    fs = first_settle(tl, mode)
    if not fs:
        return 0, 0
    st, owner, _ = fs
    rw = un = 0
    for t, r in tl:
        if t < st - 1e-9:
            continue
        settled = (r["owner_locked"] if mode == "locked"
                   else (r["owner"] in ZONES and r["owner_source"] in ATTRIB_SRC))
        if not settled:
            if t > st + 1e-9:
                un += 1
            continue
        if mode == "locked" and r["owner"] != owner:
            rw += 1
        if mode == "attrib" and r["owner"] != owner:
            rw += 1
    return rw, un


def per_pass(pass_json):
    tl_all = timelines(pass_json)
    rows_all = [r for _t, rows in pass_json["frames"] for r in rows]
    src = Counter(r["owner_source"] for r in rows_all)
    n_slots = len(tl_all)
    out = {"n_frames": len(pass_json["frames"]), "n_slots": n_slots,
           "owner_source_dist_rows": dict(src),
           "origin_present_rows": sum(1 for r in rows_all if r.get("origin_conf", 0) > 0 or r.get("origin_side")),
           "origin_ambiguous_rows": sum(1 for r in rows_all if r.get("origin_ambiguous"))}
    for mode in ("locked", "attrib"):
        settled = {s: first_settle(tl, mode) for s, tl in tl_all.items()}
        settled = {s: v for s, v in settled.items() if v}
        rw = sum(1 for s in settled if rewrites(tl_all[s], mode)[0] > 0)
        un = sum(1 for s in settled if rewrites(tl_all[s], mode)[1] > 0)
        out[mode] = {
            "settle_rate": round(len(settled) / n_slots, 4) if n_slots else 0.0,
            "post_settle_rewrite_rate": round(rw / len(settled), 4) if settled else 0.0,
            "unsettled_after_rate": round(un / len(settled), 4) if settled else 0.0,
            "settle_source_dist": dict(Counter(v[2] for v in settled.values())),
        }
    return out


def cross_pass(passes, mode):
    tls = [timelines(p) for p in passes]
    ref = tls[0]
    match = tot = 0
    mism = []
    for seq, tl0 in ref.items():
        f0 = first_settle(tl0, mode)
        if not f0:
            continue
        owners = [f0[1]]
        for other in tls[1:]:
            if seq in other:
                f1 = first_settle(other[seq], mode)
                if f1:
                    owners.append(f1[1])
        if len(owners) >= 2:
            tot += 1
            ok = len(set(owners)) == 1
            match += int(ok)
            if not ok and len(mism) < 15:
                mism.append({"seq": seq, "owners": owners,
                            "tile0": tl0[0][1]["tile"]})
    return {"compared": tot, "consistency": round(match / tot, 4) if tot else None,
            "examples_mismatch": mism}


def main():
    import glob
    paths = sorted(glob.glob(str(HERE / "pass_*_owner.json")))
    passes = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    res = {"n_passes": len(passes), "per_pass": [per_pass(p) for p in passes]}
    for mode in ("locked", "attrib"):
        res[f"cross_pass_{mode}"] = cross_pass(passes, mode)
        cp = res[f"cross_pass_{mode}"]
        print(f"[cross_pass {mode}] compared={cp['compared']} consistency={cp['consistency']}")
    for i, pp in enumerate(res["per_pass"]):
        print(f"pass{i}: frames={pp['n_frames']} slots={pp['n_slots']} src_rows={pp['owner_source_dist_rows']}")
        print(f"   locked: {pp['locked']}")
        print(f"   attrib: {pp['attrib']}")
    (HERE / "owner_shadow_1x_analyze.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved owner_shadow_1x_analyze.json")


if __name__ == "__main__":
    main()
