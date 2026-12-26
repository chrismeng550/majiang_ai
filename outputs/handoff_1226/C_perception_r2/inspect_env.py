# -*- coding: utf-8 -*-
import sys, json, sqlite3, pickle
from pathlib import Path
ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1"); sys.path.insert(0, str(ROOT))

print("=== sklearn ===")
try:
    import sklearn; print("sklearn", sklearn.__version__)
except Exception as e:
    print("NO sklearn:", e)
try:
    import numpy as np; print("numpy", np.__version__)
except Exception as e:
    print("numpy err", e)

print("\n=== constants ===")
import mahjong.vision_auto as V
for n in ("CLS_INPUT_SIZE","EXEMPLAR_SIZE","NON_TILE_SIZE","TABLE_FACE_MIN","TABLE_TRUST_CONF"):
    print(n, "=", getattr(V, n, "N/A"))

print("\n=== cache dense pkl ===")
cp = ROOT/"outputs/pkg_live/cache_dyn_40_100_s3_v5.pkl"
with open(cp,"rb") as f:
    cache = pickle.load(f)
print("type", type(cache))
if isinstance(cache, dict):
    print("keys", list(cache.keys())[:10])
    first = next(iter(cache.values()))
    print("first entry type", type(first))
    print("first entry (trunc)", json.dumps(first, ensure_ascii=False, default=str)[:500])
elif isinstance(cache, list):
    print("len", len(cache), "first", json.dumps(cache[0], ensure_ascii=False, default=str)[:500])

print("\n=== labels_v4 ===")
lp = ROOT/"outputs/pkg_annot/labels_v4.jsonl"
rows=[json.loads(l) for l in lp.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
print("total rows", len(rows))
print("pts non-null", sum(1 for r in rows if r.get("pts")))
from collections import Counter
print("zones", Counter(str(r.get("zone")) for r in rows).most_common())
print("occluded vals", Counter(str(r.get("occluded")) for r in rows).most_common())
print("times range", min(r["t_ms"] for r in rows)/1000.0, max(r["t_ms"] for r in rows)/1000.0)
print("distinct t (s)", len({r["t_ms"] for r in rows}))
# typical table tile box size from cache rows for canonical synthesis
print("sample table row", next((json.dumps(r,ensure_ascii=False) for r in rows if str(r.get("zone"))=="中间出牌区"), None))

print("\n=== learning db ===")
db = ROOT/"data/learning/corrections.db"
conn=sqlite3.connect(str(db)); conn.row_factory=sqlite3.Row
cols=[r[1] for r in conn.execute("PRAGMA table_info(corrections)")]
print("corrections cols", cols)
for r in conn.execute("SELECT kind, COUNT(*) n FROM corrections GROUP BY kind"):
    print("  kind", r["kind"], "count", r["n"])
print("  table_hide with crop_path", conn.execute("SELECT COUNT(*) FROM corrections WHERE kind='table_hide' AND crop_path IS NOT NULL AND crop_path<>''").fetchone()[0])
print("  table with crop_path", conn.execute("SELECT COUNT(*) FROM corrections WHERE kind='table' AND crop_path IS NOT NULL AND crop_path<>''").fetchone()[0])
# crops on disk
crops=list((ROOT/"data/learning/crops").glob("*/*.jpg"))
print("  crops on disk", len(crops))
print("  sample hide rows", [dict(r) for r in conn.execute("SELECT t,kind,video_key,crop_path FROM corrections WHERE kind='table_hide' LIMIT 3")])
conn.close()
