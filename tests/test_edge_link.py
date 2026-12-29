# -*- coding: utf-8 -*-
"""edge_link 端边协同单测：全部使用纯 Python + numpy + 假引擎/假账本，禁止加载真实模型。"""
from __future__ import annotations

import http.client
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.edge_link import (  # noqa: E402
    BoxWorker, EdgeBoxClient, EdgeBoxHTTPServer, EdgeLinkError, FrameGate,
    HudMirror, HudVersionLog, IterableSource, LatestFrameBuffer, SourcePump,
    build_hud_message,
)
from mahjong.edge_link.server import LedgerHistoryAdapter, _call_engine  # noqa: E402
from mahjong.edge_link.protocol import normalize_row  # noqa: E402


class FakeEngine:
    """确定性假引擎：返回固定 2 行中央桌面行，不碰任何模型。"""

    def __init__(self, delay_s: float = 0.0):
        self.delay_s = delay_s
        self.calls = 0

    def analyze_frame(self, frame, rules, **kwargs):
        self.calls += 1
        if self.delay_s:
            time.sleep(self.delay_s)
        return {
            "table": [
                {"tile": "发财", "box": [900, 440, 1000, 500], "track_id": 1, "seq": 1,
                 "conf": 0.95, "det_conf": 0.96, "cls_conf": 0.95, "sharpness": 500.0, "quality": 1.0,
                 "cls_tile": "发财", "det_tile": "发财"},
                {"tile": "西风", "box": [1100, 440, 1200, 500], "track_id": 2, "seq": 2,
                 "conf": 0.95, "det_conf": 0.96, "cls_conf": 0.95, "sharpness": 500.0, "quality": 1.0,
                 "cls_tile": "西风", "det_tile": "西风"},
            ],
            "hand": [],
        }


class SimpleLedger:
    """极简账本鸭子类型实现：记录入帐候选、永不改名、永不自动删除。"""

    def __init__(self):
        self._rows = {}
        self._version = 0
        self._next_lid = 1
        self.update_calls = 0

    def update(self, t, rows, motion=None, hand_boxes=None):
        self.update_calls += 1
        self._version += 1
        added = []
        for r in rows or ():
            tile = r.get("tile")
            if tile in (None, "", "?"):
                continue
            # 按位置去重
            b = r["box"]
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            dup = any(abs((x["box"][0] + x["box"][2]) / 2 - cx) < 40 and abs((x["box"][1] + x["box"][3]) / 2 - cy) < 40
                      for x in self._rows.values())
            if not dup:
                row = {
                    "ledger_id": self._next_lid, "track_id": self._next_lid, "tile": tile,
                    "box": list(b), "seq": self._next_lid, "first_t": t, "confirmed_t": t, "t": t,
                    "status": "DEAD", "claimed": False, "meld": False, "locked": True,
                }
                self._next_lid += 1
                self._rows[row["ledger_id"]] = row
                added.append(dict(row))
        return {
            "version": self._version, "base_version": self._version - 1,
            "added": added, "claimed": [], "removed_ids": [], "updated_ids": [],
        }

    def snapshot(self):
        return [dict(r) for r in sorted(self._rows.values(), key=lambda x: x["seq"])]


def _mk_server(engine=None, ledger=None, sync=True, max_body=8 * 1024 * 1024, decode=None):
    srv = EdgeBoxHTTPServer(
        "127.0.0.1", 0,
        engine=engine or FakeEngine(), rules={}, ledger=ledger or SimpleLedger(),
        sync_process=sync, decode_jpeg=decode or (lambda b: np.zeros((64, 64, 3), dtype=np.uint8)),
        max_body_bytes=max_body,
    )
    srv.start()
    return srv


def test_01_latest_frame_buffer_latest_only_and_stale():
    buf = LatestFrameBuffer()
    for i in range(1, 11):
        buf.put(f"frame{i}", i, float(i), float(i))
    st = buf.stats()
    assert st["captured"] == 10 and st["overwrite_dropped"] == 9
    got = buf.get_latest(after_seq=-1, timeout=0.05)
    assert got is not None and got[0] == 10 and got[1] == "frame10"
    # 更小 seq 不覆盖，计 stale_dropped
    assert buf.put("old", 5, 5.0, 5.0) is False
    assert buf.stats()["stale_dropped"] == 1
    assert buf.peek_latest()[0] == 10
    # 新 seq 可被消费
    buf.put("frame11", 11, 11.0, 11.0)
    got2 = buf.get_latest(after_seq=10, timeout=0.05)
    assert got2[0] == 11 and buf.stats()["consumed"] == 2


def test_02_source_pump_iterable_close_idempotent_and_fast_stop():
    src = IterableSource([(np.zeros((8, 8, 3), dtype=np.uint8), 0.01) for _ in range(30)])
    pump = SourcePump(src)
    pump.start()
    t0 = time.monotonic()
    pump.stop(timeout=1.0)
    dt = time.monotonic() - t0
    assert dt < 1.0
    pump.close()  # 幂等不抛异常
    pump.close()
    assert pump._thread is None or not pump._thread.is_alive()


def test_03_frame_gate_static_and_change_and_max_interval():
    gate = FrameGate(diff_threshold=6.0, max_interval_s=1.0, min_interval_s=0.08)
    f0 = np.zeros((108, 192, 3), dtype=np.uint8)
    assert gate.should_send(f0, 10.0) is True
    assert gate.should_send(f0, 10.02) is False
    assert gate.should_send(f0, 10.2) is False  # 静止未超保活
    f1 = f0.copy()
    f1[40:80, 50:140] = 150  # ROI 内亮度大变
    assert gate.should_send(f1, 10.3) is True
    assert gate.should_send(f1, 10.5) is False
    assert gate.should_send(f1, 11.31) is True  # 超 max_interval_s 保活放行


def test_04_call_engine_signature_fallback():
    class StrictEngine:
        def analyze_frame(self, frame, rules, fast=False):
            return {"table": [], "fast_seen": fast}

    out = _call_engine(
        StrictEngine(), np.zeros((8, 8, 3)), {},
        {"skip_hand": True, "cluster_duplicates": True, "roi": True, "table_detect_mode": "wide_once", "fast": True},
    )
    assert out.get("fast_seen") is True


def _key_rows(rows):
    return [(r["ledger_id"], r["tile"], r["status"]) for r in sorted(rows, key=lambda r: (r["seq"], r["ledger_id"]))]


def test_05_hud_version_log_merge_and_overflow_fallback():
    r1 = {"ledger_id": 1, "track_id": 1, "tile": "发财", "box": [900, 440, 1000, 500], "seq": 1, "status": "DEAD", "t": 0.5}
    r2 = {"ledger_id": 2, "track_id": 2, "tile": "西风", "box": [1100, 440, 1200, 500], "seq": 2, "status": "DEAD", "t": 0.5}
    r_v1 = [r1, r2]
    extra = {"ledger_id": 99, "track_id": 99, "tile": "北风", "box": [1300, 440, 1400, 500], "seq": 3,
             "status": "DEAD", "t": 1.0}
    final_rows = [dict(r1, status="CLAIMED_MELD", claimed=True), r2, extra]

    log = HudVersionLog(max_history=64, snapshot_fn=lambda: final_rows)
    m1 = build_hud_message(1, base_version=0, added=r_v1)
    m2 = build_hud_message(2, base_version=1, added=[extra])
    m3 = build_hud_message(3, base_version=2, claimed=[dict(r1, status="CLAIMED_MELD", claimed=True)])
    for m in (m1, m2, m3):
        log.record(m)

    # 客户端 A：从 v1 全量快照出发，拉 since_version=1 的合并增量
    mirror_a = HudMirror()
    assert mirror_a.apply(build_hud_message(1, snapshot_rows=r_v1))
    msg_inc = log.query(1)
    assert msg_inc["delta"] is True and msg_inc["base_version"] == 1 and msg_inc["version"] == 3
    assert mirror_a.apply(msg_inc) is True

    # 客户端 B：直接拉全量快照
    mirror_b = HudMirror()
    full = log.query(-1)
    assert full["delta"] is False and full["rows"] is not None
    assert mirror_b.apply(full) is True
    assert _key_rows(mirror_a.ordered_rows()) == _key_rows(mirror_b.ordered_rows())

    # 与逐条顺序 apply 的结果也一致
    mirror_c = HudMirror()
    mirror_c.apply(build_hud_message(1, snapshot_rows=r_v1))
    assert mirror_c.apply(m2) and mirror_c.apply(m3)
    assert _key_rows(mirror_a.ordered_rows()) == _key_rows(mirror_c.ordered_rows())

    # since_version == current_version → noop
    noop = log.query(3)
    assert noop.get("noop") is True and noop["version"] == 3

    # max_history 太小 → 老版本回退全量
    small = HudVersionLog(max_history=1, snapshot_fn=lambda: final_rows)
    small.record(m2)
    small.record(m3)
    assert small.query(0)["delta"] is False
    assert small.query(1)["delta"] is False  # v2 已被挤出缓存


def test_06_hud_mirror_dead_immunity_renames_and_removals():
    m = HudMirror()
    base = {"ledger_id": 10, "track_id": 10, "tile": "西风", "box": [100, 100, 160, 160], "seq": 1,
            "status": "DEAD", "t": 1.0}
    assert m.apply(build_hud_message(1, snapshot_rows=[base])) is True
    for key in ("added", "claimed", "updated"):
        bad = dict(base, tile="白板", status="DEAD")
        msg = build_hud_message(2, base_version=m.local_version, **{key: [bad]})
        assert m.apply(msg) is True
        assert m.ordered_rows()[0]["tile"] == "西风"
    assert m.illegal_renames_total == 3

    rm_msg = build_hud_message(2, base_version=m.local_version, removed_ids=[10])
    assert m.apply(rm_msg) is True
    assert len(m.ordered_rows()) == 1
    assert m.illegal_removals_total == 1

    allow = build_hud_message(3, base_version=m.local_version, removed_ids=[10], allow_remove=True)
    assert m.apply(allow) is True and m.ordered_rows() == []


def test_07_version_gap_rejected_and_pull_hud_recovers():
    srv = _mk_server()
    try:
        client = EdgeBoxClient(srv.base_url)
        m = HudMirror()
        # 先喂一张让服务端产生版本 1
        client.push_frame_jpeg(b"jpeg-bytes")
        client.pull_hud(m)
        assert m.local_version >= 1

        # 制造与服务端断档：把本地版本设为一个已不在缓存的古老版本（或篡改）
        snap_before = [dict(r) for r in srv.worker.ledger.snapshot()]
        # 再喂一张推进服务端版本
        client.push_frame_jpeg(b"jpeg-bytes2")
        m.local_version = 999999  # > current_version → 服务端直接返回全量，或模拟断档：
        # 再测更真实的「老版本太旧」场景：用假 _get_hud 模拟前两次返回 base_version 不匹配，第三次返回全量
        m2 = HudMirror()
        m2.local_version = 1
        calls = []

        def fake_get_hud(since_version):
            calls.append(since_version)
            if since_version == 0:
                return build_hud_message(7, snapshot_rows=snap_before)
            return build_hud_message(7, base_version=5, added=snap_before)

        client2 = EdgeBoxClient(srv.base_url)
        client2._get_hud = fake_get_hud  # type: ignore[assignment]
        msg = client2.pull_hud(m2)
        assert msg["delta"] is False
        assert _key_rows(m2.ordered_rows()) == _key_rows([normalize_row(r) for r in snap_before])
        assert calls == [1, 1, 0]
    finally:
        srv.stop()


def test_08_full_snapshot_silent_removal_counted():
    m = HudMirror()
    rows = [
        {"ledger_id": i, "track_id": i, "tile": "发财", "box": [i * 100, 100, i * 100 + 50, 160], "seq": i, "status": "DEAD"}
        for i in (1, 2, 3)
    ]
    m.apply(build_hud_message(1, snapshot_rows=rows))
    assert m.illegal_removals_total == 0
    m.apply(build_hud_message(2, snapshot_rows=rows[:2]))
    assert len(m.ordered_rows()) == 2
    assert m.illegal_removals_total == 1


def test_09_ledger_history_adapter_filters_and_fields():
    class FakeMem:
        def __init__(self):
            self.updated = False

        def update(self, t, rows, **kw):
            self.updated = True

        def history_rows(self):
            return [
                {"track_id": 5, "tile": "发财", "box": [1, 2, 50, 60], "seq": 2, "meld": False, "claimed": False},
                {"track_id": 6, "tile": "?", "box": [60, 2, 110, 60], "seq": 1, "meld": False, "claimed": False},
                {"track_id": 7, "tile": "南风", "box": [120, 2, 170, 60], "seq": 3, "meld": True, "claimed": False},
                {"track_id": 8, "tile": "北风", "box": [180, 2, 230, 60], "seq": 4, "meld": False, "claimed": True},
            ]

    fm = FakeMem()
    ad = LedgerHistoryAdapter(fm)
    ret = ad.update(1.0, [{"tile": "发财", "box": [1, 2, 50, 60]}])
    snap = ad.snapshot()
    assert fm.updated is True and len(snap) == 1 and snap[0]["tile"] == "发财" and snap[0]["ledger_id"] == 5
    for k in ("ledger_id", "track_id", "tile", "box", "seq", "first_t", "confirmed_t", "t", "status", "claimed", "meld", "locked"):
        assert k in snap[0]
    assert ret["version"] >= 1


def test_10_http_sync_end_to_end():
    srv = _mk_server(sync=True)
    try:
        client = EdgeBoxClient(srv.base_url)
        r = client.push_frame_jpeg(b"fake-jpeg", frame_seq=7)
        assert r["ok"] is True and r["processed"] is True and "hud" in r
        assert client.last_pushed_hud == r["hud"]
        full = client._get_hud(0)
        assert r["hud"]["version"] == full["version"]
        m = HudMirror()
        client.pull_hud(m)
        assert len(m.ordered_rows()) >= 1
        # 未变化时再推一帧返回 noop 或同版本，mirror 拉取不闪变
        r2 = client.push_frame_jpeg(b"fake-jpeg2", frame_seq=8)
        client.pull_hud(m)
        assert m.render_text_summary().startswith("共")
    finally:
        srv.stop()


def test_11_http_async_end_to_end_latest_only():
    eng = FakeEngine(delay_s=0.05)
    ledger = SimpleLedger()
    srv = _mk_server(engine=eng, ledger=ledger, sync=False)
    try:
        client = EdgeBoxClient(srv.base_url)
        for i in range(8):
            client.push_frame_jpeg(f"f{i}".encode(), frame_seq=i)
            time.sleep(0.005)
        time.sleep(0.7)
        h = client.health()
        assert h["n_inferred"] > 0 and h["n_inferred"] < 8
        m = HudMirror()
        client.pull_hud(m)
        assert m.local_version == h["ledger_version"]
    finally:
        srv.stop()


def test_12_bad_input_returns_400_413_and_health_still_ok():
    def bad_decode(b):
        raise ValueError("bad jpeg")

    srv = _mk_server(decode=bad_decode)
    try:
        host, port = srv.address
        # 1) 超大 Content-Length → 413
        conn = http.client.HTTPConnection(host, port, timeout=3.0)
        conn.putrequest("POST", "/v1/frame")
        conn.putheader("Content-Type", "application/octet-stream")
        conn.putheader("Content-Length", str(srv.max_body_bytes + 1))
        conn.endheaders()
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        assert resp.status == 413 and body["ok"] is False
        conn.close()

        # 2) 非法 Content-Length → 400
        conn2 = http.client.HTTPConnection(host, port, timeout=3.0)
        conn2.putrequest("POST", "/v1/frame")
        conn2.putheader("Content-Length", "not-a-number")
        conn2.endheaders()
        r2 = conn2.getresponse()
        r2.read()
        assert r2.status == 400
        conn2.close()

        # 3) 解码函数抛错 → 400（连接随后仍可正常访问 health）
        client = EdgeBoxClient(srv.base_url)
        with pytest.raises(EdgeLinkError) as ei:
            client.push_frame_jpeg(b"not-a-jpeg")
        assert ei.value.status == 400
        assert client.health()["ok"] is True
    finally:
        srv.stop()


def test_13_box_worker_direct_run_updates_ledger_no_errors():
    frames = [(np.full((360, 640, 3), 20, dtype=np.uint8), 0.05) for _ in range(5)]
    pump = SourcePump(IterableSource(frames))
    ledger = SimpleLedger()
    worker = BoxWorker(pump, engine=FakeEngine(), rules={}, ledger=ledger, gate=None)
    pump.start()
    worker.start()
    time.sleep(0.45)
    worker.stop()
    pump.stop(timeout=1.0)
    assert ledger.update_calls >= 1
    assert worker.errors == 0
    assert worker.hud_log.current_version >= 1
    assert worker.lag_s >= 0.0


def test_14_script_cli_smoke_mock():
    out = subprocess.run(
        [sys.executable, "-X", "utf8", "scripts/run_edge_box.py", "--engine", "mock", "--port", "0", "--duration", "1.5"],
        # 全量并行时子进程启动可能被其它测试挤占 CPU，20s 会假超时（断言本身不放宽）
        cwd=str(ROOT), capture_output=True, text=True, timeout=60,
    )
    assert out.returncode == 0, out.stderr[-1000:]
    assert "EDGE_BOX_LISTENING" in out.stdout and "port=" in out.stdout
    assert "EDGE_BOX_SUMMARY" in out.stdout
    summary_line = [ln for ln in out.stdout.splitlines() if ln.startswith("EDGE_BOX_SUMMARY")][-1]
    summary = json.loads(summary_line.split(" ", 1)[1])
    assert summary["port"] > 0 and summary["n_inferred"] >= 1 and summary["errors"] == 0


def test_15_real_dead_ledger_with_edge_link_end_to_end():
    """用真实 DeadLedger（纯逻辑无模型）与 edge_link 联调，验证死牌四不变在镜像端同样成立。"""
    from mahjong.dead_ledger import DeadLedger

    dl = DeadLedger()
    srv = _mk_server(engine=FakeEngine(), ledger=dl, sync=True)
    try:
        client = EdgeBoxClient(srv.base_url)
        m = HudMirror()
        for i in range(5):
            client.push_frame_jpeg(b"x", frame_seq=i)
            client.pull_hud(m)
        rows1 = m.ordered_rows()
        assert len(rows1) == 2  # 发财 + 西风（位置稳定、多帧命中后入帐）
        # 再推若干帧后：seq 升序、数量不减、牌名不变
        for i in range(5, 10):
            client.push_frame_jpeg(b"y", frame_seq=i)
            client.pull_hud(m)
        rows2 = m.ordered_rows()
        assert [r["seq"] for r in rows2] == sorted(r["seq"] for r in rows2)
        assert _key_rows(rows2) == _key_rows(rows1)
        assert m.illegal_renames_total == 0 and m.illegal_removals_total == 0
        assert "共2张" in m.render_text_summary()
    finally:
        srv.stop()
