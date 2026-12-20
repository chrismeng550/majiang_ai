# -*- coding: utf-8 -*-
import json, cv2, numpy as np, sqlite3, sys, collections
sys.path.insert(0, "."); sys.path.insert(0, "outputs/template_lab")
from matcher import TemplateMatcher
M = TemplateMatcher("outputs/template_lab/templates/all_templates.npz")
cap = cv2.VideoCapture(r"data/uploads/麻将素材1.mp4"); fps = cap.get(cv2.CAP_PROP_FPS)
def grab(t):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps))); ok, img = cap.read(); return img

# ---- 测试集 1：纠错库里人工确认真值的桌面案例（去重） ----
con = sqlite3.connect("file:data/learning/corrections.db?mode=ro", uri=True); con.row_factory = sqlite3.Row
rows = [dict(r) for r in con.execute("select * from corrections where corrected!='' and bbox!='' order by t")]
groups = []
for r in rows:
    b = json.loads(r["bbox"]); placed = False
    for g in groups:
        h = g[0]; hb = json.loads(h["bbox"])
        if r["kind"] == h["kind"] and r["corrected"] == h["corrected"] and abs(r["t"] - h["t"]) <= 1.3 and \
           abs((b[0]+b[2])/2-(hb[0]+hb[2])/2) < 15 and abs((b[1]+b[3])/2-(hb[1]+hb[3])/2) < 15:
            g.append(r); placed = True; break
    if not placed: groups.append([r])
seen_tpl = {m["tile"] for m in json.load(open("outputs/template_lab/templates/all_templates.json", encoding="utf-8")) if m.get("src") == "corrections"}
res = []
for g in groups:
    r = g[0]; t = min(x["t"] for x in g); b = json.loads(r["bbox"])
    x0, y0, x1, y1 = [int(round(v)) for v in b]
    img = grab(t); crop = img[max(0,y0):y1, max(0,x0):x1]
    m = M.match(crop)
    ok = (m["tile"] == r["corrected"])
    res.append({"t": t, "true": r["corrected"], "pred": m["tile"], "ok": ok, "score": m["score"], "angle": m["angle"], "top3": m["top3"], "kind": r["kind"]})
n = len(res); hit = sum(x["ok"] for x in res)
print(f"[测试集1 纠错案例] n={n} 模板Top1={hit}/{n} = {hit/n:.0%}")
for x in res:
    print(f"  t={x['t']:7.3f} true={x['true']:<4} pred={x['pred']:<4} {'OK' if x['ok'] else 'XX'} score={x['score']:.2f} ang={x['angle']:>3} | top3={[(a,round(b,2)) for a,b,_ in x['top3']]}")
json.dump(res, open("outputs/template_lab/eval_corr.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
