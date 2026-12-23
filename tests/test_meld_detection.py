from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES

COPIES = {tile: 4 for tile in BASIC_TILE_NAMES}
ME = "\u6211"
NEXT = "\u4e0b\u5bb6"
OPP = "\u5bf9\u5bb6"
UP = "\u4e0a\u5bb6"
WHITE = "\u767d\u677f"
HAND = [f"{i}\u4e07" for i in range(1, 10)] + ["1\u7b52", "2\u7b52", "3\u7b52", "\u7ea2\u4e2d"]


def _det(tile, x, y, zone, **extra):
    return {
        "tile": tile,
        "conf": 0.95,
        "box": [x, y, x + 80, y + 110],
        "zone": zone,
        **extra,
    }


def _update(mem, t, rows):
    return mem.update(t, rows, hand_tiles=HAND)


def _memory_with_missing_white_discard():
    mem = TableMemory(COPIES, turn_order=(ME, NEXT, OPP, UP), start_player=ME)
    discard = _det(WHITE, 100, 500, ME, origin_zone=ME, origin_conf=0.95)
    _update(mem, 1.0, [discard])
    rows = _update(mem, 2.0, [discard])
    discard_id = rows[0]["track_id"]
    mem.confirm(discard_id, tile=WHITE, zone=ME)
    _update(mem, 3.0, [])
    _update(mem, 4.0, [])
    return mem, discard_id


def test_claimed_discard_completes_two_visible_tiles_into_peng():
    """A claimed discard plus two newly visible matching tiles is a peng."""
    mem, discard_id = _memory_with_missing_white_discard()
    pair = [
        _det(WHITE, 500, 100, UP, origin_zone=UP, origin_conf=0.95),
        _det(WHITE, 580, 100, UP, origin_zone=UP, origin_conf=0.95),
    ]

    for t in range(5, 10):
        _update(mem, float(t), pair)

    assert len(mem.melds) == 1
    meld = mem.melds[0]
    assert meld["action"] == "peng"
    assert meld["tile"] == WHITE
    assert meld["player"] == UP
    assert meld["from_player"] == ME
    assert meld["from_tile"] == WHITE
    assert meld["from_track_id"] == discard_id
    assert mem.get(discard_id).claimed is True
    assert len(meld["track_ids"]) == 2
    assert all(mem.get(track_id).meld_id == meld["id"] for track_id in meld["track_ids"])


def test_missing_unrelated_discard_does_not_create_peng_from_a_pair():
    """A vanished tile of another kind is not enough evidence for a pong."""
    mem, discard_id = _memory_with_missing_white_discard()
    pair = [
        _det("5\u4e07", 500, 100, UP, origin_zone=UP, origin_conf=0.95),
        _det("5\u4e07", 580, 100, UP, origin_zone=UP, origin_conf=0.95),
    ]

    for t in range(5, 10):
        _update(mem, float(t), pair)

    assert mem.melds == []
    assert mem.get(discard_id).claimed is False


def test_meld_zone_overrides_conflicting_origin_votes():
    """三张白板都落在上家副露带：手来向证据把三张判给 我/下家/对家 时，仍应判为「上家 碰 白板」。"""
    from mahjong.table_regions import meld_zone_of_box

    mem = TableMemory(
        COPIES, turn_order=(ME, NEXT, OPP, UP), start_player=ME,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    # 1920x1080 帧里 上家_副露带 实测坐标（79.7~82.9s 白板碰的三张）
    rows = [
        {"tile": WHITE, "conf": 0.95, "box": [365, 337, 459, 436], "zone": ME, "origin_zone": ME, "origin_conf": 0.95},
        {"tile": WHITE, "conf": 0.95, "box": [408, 305, 534, 387], "zone": NEXT, "origin_zone": NEXT, "origin_conf": 0.95},
        {"tile": WHITE, "conf": 0.95, "box": [371, 280, 476, 316], "zone": OPP, "origin_zone": OPP, "origin_conf": 0.95},
    ]
    for i in range(6):
        out = mem.update(2.0 + i * 0.5, rows, hand_tiles=HAND)
    assert len(mem.melds) == 1, "三张同牌成组应识别为副露"
    meld = mem.melds[0]
    assert meld["action"] == "peng" and meld["tile"] == WHITE
    assert meld["player"] == UP and meld["source"] == "meld_zone" and meld["uncertain"] is False
    for tid in meld["track_ids"]:
        tr = mem.get(tid)
        assert tr.meld_id == meld["id"] and tr.zone == UP and tr.zone_uncertain is False
    # 副露牌不进任何人的牌河
    assert all(WHITE not in mem.counted_tiles() for _ in [0])


def test_meld_cluster_bridges_wide_span_tiles_in_same_band():
    """副露簇要做连通分量扩张：三张 2万 里第 1、2 张直接相距 >1.35 张牌，靠第 3 张串起来。

    实拍 r8p4b：本家碰 2万 的三张框中心 1186 / 974 / 1090 px（宽 136/154/126）：
    1186↔974 相距 1.38 张牌（>1.35），1186↔1090 = 0.71、1090↔974 = 0.76。
    旧实现单趟聚类：第 1 张（1186）先把 974 挡在门外、只吸收 1090，974 不会再回头看 →
    簇永远只有 2 张 → 凑不成碰 → 碰的 3 张 2万 全部漏成弃牌进历史（未归属里 2万×3~4 的根因）。
    """
    from mahjong.table_regions import meld_zone_of_box

    mem = TableMemory(
        COPIES, turn_order=(ME, NEXT, OPP, UP), start_player=ME,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
        live_tracking=True,
    )
    rows = [
        {"tile": "2万", "conf": 0.95, "box": [1118, 600, 1254, 678], "zone": ME},   # 右 1186
        {"tile": "2万", "conf": 0.92, "box": [896, 604, 1050, 669], "zone": ME},    # 左 973
        {"tile": "2万", "conf": 0.90, "box": [1027, 598, 1153, 673], "zone": ME},   # 中 1090
    ]
    for i in range(4):
        mem.update(1.0 + i * 0.5, rows, hand_tiles=HAND)
    assert len(mem.melds) == 1, "三张同牌成组应识别为本家碰 2万"
    meld = mem.melds[0]
    assert meld["action"] == "peng" and meld["tile"] == "2万" and meld["player"] == ME
    assert len(meld["track_ids"]) == 3
    # 副露牌不进弃牌历史（否则就是未归属里多出来的 2万×3）
    assert all(r["tile"] != "2万" for r in mem.history_rows())
