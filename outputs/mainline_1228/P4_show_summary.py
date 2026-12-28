import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
d = json.loads((HERE / "P4_grid_results.json").read_text(encoding="utf-8"))
cmp = d["compare"]


def show(mode):
    print("==", mode)
    for tag in sorted(cmp.keys()):
        c = cmp[tag].get(mode)
        if not c:
            continue
        dd = c["paired"]["dedup_gt"]["m45"]["delta"]
        dr = c["paired"]["raw_gt"]["m45"]["delta"]
        print("  {:18s} dedup: dP={:+6.2f} dR={:+6.2f} dTop1={:+6.2f} dPosR={:+6.2f} | raw: dP={:+6.2f} dR={:+6.2f} (common={})".format(
            tag, dd["dP_pp"], dd["dR_pp"], dd["dTop1_pp"], dd["dPosR_pp"], dr["dP_pp"], dr["dR_pp"], c["n_common_snaps"]))


show("cand_nostab_fp - base_nostab")
show("cand_v4 - base_prod")
show("base_prod - base_nostab")
show("cand_v4 - base_nostab")
print()
print("== 结构指标 ==")
for tag in sorted(d["inputs"].keys()):
    row = d["inputs"][tag]
    for arm in ("base_prod", "base_nostab", "cand_nostab_fp", "cand_v4"):
        m = row.get(arm)
        if m:
            print("{:16s} {:16s} P={:.4f} R={:.4f} Top1={:.4f} churn={} banner={} created={} reincl={} rebindRef={}".format(
                tag, arm, m["P"], m["R"], m["Top1"], m["churn"], m["banner_new"], m["stab_created"],
                m["reincluded"], m["rebind_refusals"]))
print()
print("== 漏斗 ==")
for tag, f in d.get("funnel", {}).items():
    line = tag + ": "
    for arm, v in f.items():
        line += "{}={}".format(arm, v.get("ratio")) + "  "
    print(line)
