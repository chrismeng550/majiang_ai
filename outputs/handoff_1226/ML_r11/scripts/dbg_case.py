import sys
sys.path.insert(0, "D:/AI-Projects/mahjong_ai_v1")
import os
os.environ["MAHJONG_STALE_ROW_RELEASE"] = "1"
from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES

m = TableMemory({str(t): 4 for t in BASIC_TILE_NAMES},
                turn_order=("我", "下家", "对家", "上家"), ownership=False, live_tracking=False)


def row(tile, x, conf=0.9):
    return {"box": [x, 300.0, x + 90.0, 417.0], "tile": tile, "conf": conf,
            "cls_tile": tile, "cls_conf": conf, "det_tile": tile, "det_conf": conf,
            "cls_skipped": False, "zone": "下家"}


for i in range(3):
    m.update(10.0 + i * 0.3, [row("西风", 400.0)], motion=None, fast=False)
print("phase1:", [(tr.track_id, tr.label, tr.confirmed, tr.misses, str(tr.state)) for tr in m._tracks.values()])
for i in range(6):
    m.update(11.0 + i * 0.3, [row("北风", 455.0)], motion=None, fast=False)
print("phase2:", [(tr.track_id, tr.label, tr.confirmed, tr.misses, str(tr.state), tr.ghost_stale) for tr in m._tracks.values()])
print("gone:", [(tr.track_id, tr.label) for tr in m._gone])
print("events:", m._stale_row_events)
print("history:", [(r.get("track_id"), r.get("tile")) for r in m.history_rows()])
print("fixes:", m.fixes[-6:])
