# -*- coding: utf-8 -*-
"""RT_arch R1+R2 守卫测试。

R1：`_exclude_meldzone_ledger_rows` 只剩一份定义（历史上曾有第二份逐字重复的覆盖定义）。
R2：LiveSessionRecord / HandEvidenceTracker / 手牌纯函数 / HAND_V2 常量搬到 live_records，
    live_server re-export 同一对象，字节码与改前备份一致，行为网格与 tracker 序列对照一致。
"""
import ast
import importlib.util
import itertools
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BAK_PATH = ROOT / "outputs/handoff_1226/RT_arch/live_server.py.bak_r1"

REC_FUNCS = ["_hand_v2_enabled", "_hand_rest_count", "_hand_tile_sort_key", "_order_tiles_by_box",
             "_stabilize_hand_display_order", "_should_run_hand", "_record_runtime_config"]
REC_CLASSES = ["LiveSessionRecord", "HandEvidenceTracker"]
REC_CONSTS = ["HAND_V2_CONFIRM_OBS", "HAND_V2_CONFIRM_LONG_S", "HAND_V2_FULL_WINDOW",
              "HAND_V2_REST_COUNTS", "HAND_V2_REST_MAP", "HAND_V2_SETTLED_OBS",
              "HAND_V2_RESET_OBS", "HAND_V2_RESET_MIN_S", "HAND_V2_LOW_WINDOW",
              "HAND_V2_LOW_RECENT", "HAND_V2_DRAW_GRACE_S", "HAND_V2_RECHECK_GAP_S"]


def _bak_mod():
    tmp = ROOT / "outputs/handoff_1226/RT_arch/_bak_live_server_records_mod.py"
    tmp.write_bytes(BAK_PATH.read_bytes())
    spec = importlib.util.spec_from_file_location("mahjong._rtarch_rec_bak", tmp)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mahjong._rtarch_rec_bak"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_r1_only_one_exclude_meldzone_definition():
    # R1 不变式（全仓唯一 def）；R7 把该函数逐字搬到 live_correct 后仍须恰有 1 个——
    # 跨 live_server + live_correct 两文件统计，且 live_server 上的名字解析到那唯一一份。
    defs = []
    for fname in ("mahjong/live_server.py", "mahjong/live_correct.py"):
        tree = ast.parse((ROOT / fname).read_text(encoding="utf-8"))
        defs += [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name == "_exclude_meldzone_ledger_rows"]
    assert len(defs) == 1
    from mahjong import live_correct as LC
    from mahjong import live_server as LS
    assert LS._exclude_meldzone_ledger_rows is LC._exclude_meldzone_ledger_rows
    # 行为与备份的第一份（唯一保留者）一致
    bak = _bak_mod()
    rows = [
        {"tile": "白板", "box": [900, 300, 980, 380]},          # 副露带内 → 滤掉
        {"tile": "1万", "box": [100, 500, 180, 580]},           # 牌河带 → 保留
        {"tile": "2万", "box": [905, 310, 985, 390], "user": True},   # 用户行 → 保留
        {"tile": "3万", "box": [910, 315, 990, 395], "meld": True},  # meld 行 → 保留(由 meld 通道显示)
        {"tile": "4万", "box": [912, 316, 992, 396], "label_source": "user"},
    ]
    assert (__import__("mahjong.live_server", fromlist=["x"])._exclude_meldzone_ledger_rows
            (rows, 1920, 1080) == bak._exclude_meldzone_ledger_rows(rows, 1920, 1080))


def test_reexport_identity():
    from mahjong import live_records as LR
    from mahjong import live_server as LS
    for n in REC_FUNCS + REC_CLASSES + REC_CONSTS:
        assert hasattr(LR, n), n
        assert getattr(LS, n) is getattr(LR, n), n


def test_isinstance_same_class():
    from mahjong import live_records as LR
    from mahjong import live_server as LS
    rec = LS.LiveSessionRecord(session_id="s", video_path="v", start_time=0.0, end_time=9.0,
                               doc=None, mode=LS.SIM_MODE, video_name="v", analysis=None)
    assert isinstance(rec, LS.LiveSessionRecord) and isinstance(rec, LR.LiveSessionRecord)
    tr = LS.HandEvidenceTracker()
    assert isinstance(tr, LR.HandEvidenceTracker)


def _norm_consts(consts):
    res = []
    for c in consts:
        if hasattr(c, "co_code"):
            res.append((type(c).__name__, c.co_code, c.co_names, c.co_varnames))
        else:
            res.append(c)
    return res


def test_moved_code_bytecode_equal_to_backup():
    bak = _bak_mod()
    from mahjong import live_server as LS
    for n in REC_FUNCS:
        a, b = getattr(bak, n).__code__, getattr(LS, n).__code__
        assert a.co_code == b.co_code and a.co_names == b.co_names, n
        assert a.co_varnames == b.co_varnames and a.co_flags == b.co_flags, n
        assert _norm_consts(a.co_consts) == _norm_consts(b.co_consts), n
        assert getattr(bak, n).__doc__ == getattr(LS, n).__doc__, n
    for n in REC_CONSTS:
        assert getattr(bak, n) == getattr(LS, n), n


def test_should_run_hand_grid_matches_backup():
    bak = _bak_mod()
    from mahjong import live_server as LS
    for pace, fast, lk, ma, t, lh, hgap, sr, vp, fr, vg in itertools.product(
            [0, 1], [0, 1], [0, 1], [0, 1], [0.0, 1.2, 2.0, 4.0], [0.0, 1.0, 3.0],
            [0.6, 1.2, 3.5], [0, 1, 2, 3], [0, 1], [0, 1], [0.5, 0.6]):
        assert LS._should_run_hand(
            pace_v2=bool(pace), fast=bool(fast), hand_locked=bool(lk), manual_active=bool(ma),
            t=t, last_hand_full_t=lh, hgap=hgap, skipped_run=sr, v2_pending=bool(vp),
            fast_recheck_allowed=bool(fr), v2_gap_s=vg,
        ) == bak._should_run_hand(
            pace_v2=bool(pace), fast=bool(fast), hand_locked=bool(lk), manual_active=bool(ma),
            t=t, last_hand_full_t=lh, hgap=hgap, skipped_run=sr, v2_pending=bool(vp),
            fast_recheck_allowed=bool(fr), v2_gap_s=vg), (pace, fast, lk, ma, t, lh, hgap, sr, vp, fr, vg)


def test_tracker_and_order_helpers_match_backup():
    bak = _bak_mod()
    from mahjong import live_server as LS
    rng = random.Random(9)
    tiles = [f"{i}万" for i in range(1, 10)] + ["5筒", "5筒", "东风", "红中"]
    for _ in range(60):
        a, b = list(tiles), list(tiles)
        rng.shuffle(a)
        rng.shuffle(b)
        rows = [{"box": [i * 90.0, 700.0, i * 90.0 + 80.0, 820.0], "tile": t} for i, t in enumerate(b)]
        assert LS._order_tiles_by_box(a, rows) == bak._order_tiles_by_box(a, rows)
        assert LS._stabilize_hand_display_order(a, b, rows) == bak._stabilize_hand_display_order(a, b, rows)
        assert LS._stabilize_hand_display_order(a, b, []) == bak._stabilize_hand_display_order(a, b, [])
    seqs = [tiles[:13], tiles[:12], list(reversed(tiles[:13])), tiles[:3], []]
    def run(cls):
        tr, out, t = cls(), [], 10.0
        for phase in range(6):
            cur = seqs[phase % len(seqs)]
            for rep in range(6):
                rr = [{"box": [i * 90.0, 700.0, i * 90.0 + 80.0, 820.0], "tile": ti,
                       "tile_raw": ti, "conf": 0.9} for i, ti in enumerate(cur)]
                out.append(tr.update(t, rr, frame_h=1080.0))
                t += 0.3
            t += 1.1
        return [(d.get("discard"), d.get("reason"), tuple(sorted(d.get("added") or [])),
                 tuple(sorted(d.get("removed") or [])), d.get("full"), bool(d.get("pending"))) for d in out]
    assert run(LS.HandEvidenceTracker) == run(bak.HandEvidenceTracker)


def test_live_server_no_longer_defines_moved_names():
    tree = ast.parse((ROOT / "mahjong/live_server.py").read_text(encoding="utf-8"))
    defs = set()
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            defs.add(n.name)
        elif isinstance(n, ast.Assign):
            defs |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    for n in REC_FUNCS + REC_CLASSES + REC_CONSTS:
        assert n not in defs, f"{n} 仍应删除（由 live_records re-export 提供）"
