# -*- coding: utf-8 -*-
"""盒子/随身推理端：变化驱动门、引擎降级调用、账本对接、HTTP 网关（纯标准库 HTTP）。"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import parse_qs, urlparse

import numpy as np

from .frame_source import SourcePump
from .protocol import HudVersionLog, build_hud_message, normalize_row


def _default_decode_jpeg(data: bytes) -> Any:
    import cv2
    arr = np.frombuffer(data, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _call_engine(engine: Any, frame: Any, rules: Any, kwargs: Mapping[str, Any]) -> dict:
    """健壮调用 engine.analyze_frame：若引擎不支持部分新 kwargs（抛 TypeError），逐级降级到旧签名。

    降级阶梯：
      1. 原样 kwargs；
      2. 去掉宽 ROI/模式/幽灵防护等扩展 kwargs，保留 fast/skip_hand/cluster_duplicates；
      3. 只保留 fast（若有）；
      4. 最基础 engine.analyze_frame(frame, rules)。
    """
    kw = dict(kwargs or {})
    step2 = {k: v for k, v in kw.items() if k not in ("table_detect_mode", "withhold_ghost_white", "roi")}
    step3 = {k: v for k, v in kw.items() if k in ("fast", "skip_hand", "cluster_duplicates")}
    step4 = {k: v for k, v in kw.items() if k == "fast"}
    for cand in (kw, step2, step3, step4, {}):
        try:
            out = engine.analyze_frame(frame, rules, **cand)
            return out if isinstance(out, dict) else {}
        except TypeError:
            continue
    return {}


class FrameGate:
    """变化驱动送检门：纯 numpy 下采样灰度 ROI 差分，静止画面按 max_interval_s 保活。"""

    def __init__(
        self,
        roi: tuple[float, float, float, float] = (0.20, 0.18, 0.82, 0.63),
        diff_threshold: float = 6.0,
        max_interval_s: float = 1.0,
        min_interval_s: float = 0.08,
    ) -> None:
        self.roi = tuple(float(x) for x in roi)
        self.diff_threshold = float(diff_threshold)
        self.max_interval_s = float(max_interval_s)
        self.min_interval_s = float(min_interval_s)
        self._last_sample: np.ndarray | None = None
        self._last_sent_mono: float | None = None

    def _sample(self, frame: Any) -> np.ndarray:
        arr = np.asarray(frame)
        h, w = arr.shape[:2]
        x1 = int(self.roi[0] * w)
        y1 = int(self.roi[1] * h)
        x2 = max(x1 + 1, int(self.roi[2] * w))
        y2 = max(y1 + 1, int(self.roi[3] * h))
        sub = arr[y1:y2, x1:x2]
        if sub.ndim == 3 and sub.shape[2] >= 3:
            gray = 0.114 * sub[..., 0] + 0.587 * sub[..., 1] + 0.299 * sub[..., 2]
        else:
            gray = sub.astype(np.float64)
        # 下采样到约 64×36（步长整除，固定尺寸方便逐元素比较）
        sy = max(1, gray.shape[0] // 36)
        sx = max(1, gray.shape[1] // 64)
        return gray[::sy, ::sx].astype(np.float32)

    def should_send(self, frame: Any, now_mono: float) -> bool:
        samp = self._sample(frame)
        if self._last_sample is None or self._last_sent_mono is None:
            self._last_sample = samp
            self._last_sent_mono = float(now_mono)
            return True
        dt = float(now_mono) - self._last_sent_mono
        if dt < 0:
            dt = self.max_interval_s  # 时钟回拨异常按超时放行
        allow = False
        if dt >= self.max_interval_s:
            allow = True
        elif dt >= self.min_interval_s:
            # 尺寸一致才比较（尺寸变化视为大变化放行）
            if samp.shape != self._last_sample.shape:
                allow = True
            else:
                diff = float(np.mean(np.abs(samp - self._last_sample)))
                allow = diff >= self.diff_threshold
        if allow:
            self._last_sample = samp
            self._last_sent_mono = float(now_mono)
        return allow


class LedgerHistoryAdapter:
    """兼容退路：把生产 TableMemory 包成账本鸭子接口（update/snapshot）。

    注意：只作兼容退路；正式路线 A 优先注入独立的死牌账本 DeadLedger。
    """

    def __init__(self, memory: Any) -> None:
        self.memory = memory
        self._version = 0
        self._prev_rows: dict[int, dict] = {}

    def _clean_rows(self) -> list[dict]:
        rows = self.memory.history_rows()
        out = []
        for r in rows or ():
            tile = str(r.get("tile") or "")
            if tile in ("", "?") or r.get("meld") or r.get("claimed"):
                continue
            d = dict(r)
            d["ledger_id"] = int(r.get("track_id") if r.get("track_id") is not None else (r.get("seq") or len(out)))
            out.append(normalize_row(d))
        out.sort(key=lambda r: (r["seq"], r["ledger_id"]))
        return out

    def update(self, t: float, rows: Sequence[Mapping[str, Any]], motion: Any = None, hand_boxes: Any = None) -> dict:
        try:
            self.memory.update(t, list(rows), motion=motion, fast=False, hand_tiles=None, hand_discard=None)
        except TypeError:
            self.memory.update(t, list(rows))
        cur = self._clean_rows()
        cur_map = {r["ledger_id"]: r for r in cur}
        prev_map = self._prev_rows
        added = [r for lid, r in cur_map.items() if lid not in prev_map]
        updated = [
            r for lid, r in cur_map.items()
            if lid in prev_map and prev_map[lid] != r
        ]
        removed = [lid for lid in prev_map if lid not in cur_map]
        changed = bool(added or updated or removed)
        base_version = self._version
        if changed or self._version == 0:
            self._version += 1
        self._prev_rows = cur_map
        return {
            "version": self._version,
            "base_version": base_version,
            "added": added,
            "claimed": [],
            "removed_ids": removed,
            "updated": updated,
        }

    def snapshot(self) -> list[dict]:
        return [dict(r) for r in self._clean_rows()]


class BoxWorker:
    """与 HTTP 解耦的核心推理+账本循环。

    取舍说明（过期帧的处理）：
      推理结束若发现 buffer 里已有更新很多的帧（buffer_latest_capture_t - 本帧 capture_t > max_result_age_s），
      位置可能已经滞后，但仍把本帧桌面行喂给 ledger.update（死牌/新牌观测证据不能因为迟到就整段丢弃，
      账本只负责判候选与记账），同时在 HUD 消息上标记 stale=True 供客户端/诊断参考。
    """

    def __init__(
        self,
        source_pump: SourcePump | None = None,
        *,
        engine: Any,
        rules: Any,
        ledger: Any,
        gate: FrameGate | None = None,
        analyze_kwargs_fn: Callable[[int, float], dict] | None = None,
        max_result_age_s: float = 2.0,
        hud_log: HudVersionLog | None = None,
    ) -> None:
        self.source_pump = source_pump
        self.engine = engine
        self.rules = rules
        self.ledger = ledger
        self.gate = gate
        self.analyze_kwargs_fn = analyze_kwargs_fn or (
            lambda seq, cap_t: {
                "fast": False, "skip_hand": True, "cluster_duplicates": True,
                "roi": True, "table_detect_mode": "wide_once", "withhold_ghost_white": True,
            }
        )
        self.max_result_age_s = float(max_result_age_s)
        self.hud_log = hud_log if hud_log is not None else HudVersionLog(ledger=ledger, max_history=64)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._infer_lock = threading.Lock()
        self.last_consumed_seq = -1
        self.latest_processed_seq = -1
        self.latest_media_t = 0.0
        self.lag_s = 0.0
        self.n_inferred = 0
        self.n_gate_skipped = 0
        self.errors = 0
        self.ledger_version = 0
        self.last_hud_message: dict = self.hud_log.full_snapshot()

    def get_hud(self) -> dict:
        with self._lock:
            return dict(self.last_hud_message)

    def _ledger_update(self, media_t: float, table_rows: list, hand_boxes: list) -> dict:
        try:
            out = self.ledger.update(t=media_t, rows=table_rows, motion=None, hand_boxes=hand_boxes)
        except TypeError:
            out = self.ledger.update(media_t, table_rows)
        return out if isinstance(out, dict) else {}

    def process_frame(self, frame: Any, seq: int, capture_t: float, media_t: float, *, force: bool = False) -> dict:
        now_mono = time.monotonic()
        with self._lock:
            self.last_consumed_seq = max(self.last_consumed_seq, int(seq))
            self.latest_media_t = float(media_t)
        if self.gate is not None and not force:
            if not self.gate.should_send(frame, now_mono):
                with self._lock:
                    self.n_gate_skipped += 1
                return {"processed": False, "infer_ms": 0.0, "hud": self.get_hud()}

        t0 = time.perf_counter()
        try:
            kwargs = self.analyze_kwargs_fn(int(seq), float(capture_t))
        except Exception:
            kwargs = {"fast": False, "skip_hand": True, "cluster_duplicates": True}
        # 串行保护推理（HTTP 并发 POST 时同一时刻只跑一个引擎推理）
        with self._infer_lock:
            res = _call_engine(self.engine, frame, self.rules, kwargs)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        table_rows = [r for r in (res.get("table") or []) if isinstance(r, Mapping)]
        hand_boxes = [r.get("box") for r in (res.get("hand") or []) if isinstance(r, Mapping) and r.get("box")]

        stale = False
        if self.source_pump is not None:
            peek = self.source_pump.buffer.peek_latest()
            if peek is not None and (float(peek[1]) - float(capture_t)) > self.max_result_age_s:
                stale = True

        with self._lock:
            try:
                ret = self._ledger_update(float(media_t), table_rows, hand_boxes)
            except Exception:
                self.errors += 1
                raise

            snap_rows = [normalize_row(r) for r in self.ledger.snapshot()]
            snap_by_lid = {r["ledger_id"]: r for r in snap_rows}
            prev_v = self.ledger_version
            added = [normalize_row(r) for r in (ret.get("added") or ())]
            claimed = [normalize_row(r) for r in (ret.get("claimed") or ())]
            updated_raw = ret.get("updated")
            if updated_raw is not None:
                updated = [normalize_row(r) for r in updated_raw]
            else:
                updated = [snap_by_lid[int(i)] for i in (ret.get("updated_ids") or ()) if int(i) in snap_by_lid]
            removed_ids = [int(i) for i in (ret.get("removed_ids") or ())]
            has_changes = bool(added or claimed or removed_ids or updated)
            # HUD 镜像版本保持连续：有真实变化才推进 +1；无变化发 version=prev_v 的 noop，
            # 这样客户端 local_version==prev_v 时收到 noop 直接确认，不必反复全量拉快照
            # （兼容 DeadLedger 每次 update 内部计数都 +1、以及空增量版本断档的情况）。
            version = prev_v + 1 if has_changes else prev_v
            end_mono = time.monotonic()
            lag_s = max(0.0, end_mono - float(capture_t))
            msg = build_hud_message(
                version,
                base_version=prev_v,
                added=added,
                claimed=claimed,
                removed_ids=removed_ids,
                updated=updated,
                stale=stale,
                meta={"server_ms": round(time.time() * 1000.0, 2), "lag_s": round(lag_s, 4), "media_t": round(float(media_t), 4)},
            )
            # 若账本本次无变化，build_hud_message 已标 noop=True 并把 base_version 设为 version；
            # 对于首次（prev_v=0 且尚未拉过快照）调用方应走 since_version=0 全量恢复，这里保持版本一致。
            self.hud_log.record(msg)
            self.ledger_version = self.hud_log.current_version
            self.last_hud_message = msg
            self.n_inferred += 1
            self.latest_processed_seq = int(seq)
            self.lag_s = lag_s
            return {"processed": True, "infer_ms": round(infer_ms, 3), "stale": stale, "hud": msg}

    def run_once(self, timeout: float = 0.1) -> bool:
        if self.source_pump is None:
            return False
        item = self.source_pump.buffer.get_latest(after_seq=self.last_consumed_seq, timeout=timeout)
        if item is None:
            return False
        seq, frame, capture_t, media_t = item
        self.process_frame(frame, seq, capture_t, float(media_t if media_t is not None else capture_t))
        return True

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                did = self.run_once(timeout=0.1)
            except Exception:
                with self._lock:
                    self.errors += 1
                self._stop_event.wait(0.05)
                continue
            if not did:
                self._stop_event.wait(0.01)

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self.run, name="edge-box-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def health(self) -> dict:
        with self._lock:
            return {
                "ok": True,
                "latest_processed_seq": self.latest_processed_seq,
                "lag_s": round(self.lag_s, 4),
                "n_inferred": self.n_inferred,
                "n_gate_skipped": self.n_gate_skipped,
                "ledger_version": self.hud_log.current_version,
                "errors": self.errors,
            }


class _LatestSlotQueue:
    """异步 POST 模式单槽位覆盖队列：排队里未消费的帧直接被更新的覆盖（保证只处理最新帧）。"""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._item = None
        self._closed = False

    def put(self, item) -> None:
        with self._cond:
            self._item = item
            self._cond.notify()

    def get(self, timeout: float = 0.2):
        with self._cond:
            deadline = time.monotonic() + timeout
            while self._item is None and not self._closed:
                remain = deadline - time.monotonic()
                if remain <= 0:
                    return None
                self._cond.wait(remain)
            item, self._item = self._item, None
            return item

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


class EdgeBoxHTTPServer:
    """基于标准库 ThreadingHTTPServer 的盒子端 HTTP 服务。"""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        worker: BoxWorker | None = None,
        engine: Any = None,
        rules: Any = None,
        ledger: Any = None,
        decode_jpeg: Callable[[bytes], Any] | None = None,
        sync_process: bool = True,
        max_body_bytes: int = 8 * 1024 * 1024,
        gate: FrameGate | None = None,
    ) -> None:
        if worker is None:
            worker = BoxWorker(None, engine=engine, rules=rules, ledger=ledger, gate=gate)
        self.worker = worker
        self.decode_jpeg = decode_jpeg if decode_jpeg is not None else _default_decode_jpeg
        self.sync_process = bool(sync_process)
        self.max_body_bytes = int(max_body_bytes)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._slot = _LatestSlotQueue()
        self._async_stop = threading.Event()
        self._async_thread: threading.Thread | None = None
        self._seq_counter = 0
        self._t0 = time.monotonic()
        self._lock = threading.Lock()
        self._bind_host, self._bind_port = host, int(port)
        self._httpd = self._make_server()

    def _make_server(self) -> ThreadingHTTPServer:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:  # 静默访问日志，避免刷终端
                return

            def _send_json(self, code: int, payload: Mapping[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(int(code))
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_POST(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                if parsed.path != "/v1/frame":
                    self._send_json(404, {"ok": False, "error": "not_found"})
                    return
                cl_raw = self.headers.get("Content-Length")
                try:
                    cl = int(cl_raw) if cl_raw is not None else -1
                except ValueError:
                    cl = -1
                if cl < 0:
                    self._send_json(400, {"ok": False, "error": "bad_content_length"})
                    return
                if cl > outer.max_body_bytes:
                    self._send_json(413, {"ok": False, "error": "body_too_large", "max_bytes": outer.max_body_bytes})
                    return
                body = self.rfile.read(cl)
                if len(body) != cl or len(body) == 0:
                    self._send_json(400, {"ok": False, "error": "incomplete_or_empty_body"})
                    return
                try:
                    frame = outer.decode_jpeg(body)
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": f"decode_failed: {type(exc).__name__}"})
                    return
                if frame is None:
                    self._send_json(400, {"ok": False, "error": "decode_failed_none"})
                    return

                with outer._lock:
                    outer._seq_counter += 1
                    auto_seq = outer._seq_counter
                seq_hdr = self.headers.get("X-Frame-Seq")
                try:
                    seq = int(seq_hdr) if seq_hdr is not None else auto_seq
                except ValueError:
                    seq = auto_seq
                cap_hdr = self.headers.get("X-Capture-T")
                try:
                    capture_t = float(cap_hdr) if cap_hdr is not None else time.monotonic()
                except ValueError:
                    capture_t = time.monotonic()
                media_t = time.monotonic() - outer._t0

                if outer.sync_process:
                    try:
                        r = outer.worker.process_frame(frame, seq, capture_t, media_t, force=True)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"process_failed: {type(exc).__name__}"})
                        return
                    self._send_json(200, {
                        "ok": True, "frame_seq": seq, "hud": r["hud"],
                        "infer_ms": r["infer_ms"], "processed": r["processed"],
                    })
                else:
                    outer._slot.put((frame, seq, capture_t, media_t))
                    self._send_json(200, {"ok": True, "frame_seq": seq, "accepted": True, "async": True})

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                if parsed.path == "/v1/health":
                    self._send_json(200, outer.worker.health())
                    return
                if parsed.path == "/v1/hud":
                    qs = parse_qs(parsed.query)
                    raw_sv = (qs.get("since_version") or ["-1"])[0]
                    try:
                        sv = int(raw_sv)
                    except ValueError:
                        sv = -1
                    self._send_json(200, outer.worker.hud_log.query(sv))
                    return
                self._send_json(404, {"ok": False, "error": "not_found"})

        return ThreadingHTTPServer((self._bind_host, self._bind_port), Handler)

    @property
    def address(self) -> tuple[str, int]:
        return self._httpd.server_address[:2]

    @property
    def base_url(self) -> str:
        host, port = self.address
        return f"http://{host}:{port}"

    def _async_loop(self) -> None:
        while not self._async_stop.is_set():
            item = self._slot.get(timeout=0.2)
            if item is None:
                continue
            frame, seq, capture_t, media_t = item
            try:
                self.worker.process_frame(frame, seq, capture_t, media_t, force=True)
            except Exception:
                pass

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if not self.sync_process:
            self._async_stop.clear()
            self._async_thread = threading.Thread(target=self._async_loop, name="edge-http-async", daemon=True)
            self._async_thread.start()
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._async_stop.set()
        self._slot.close()
        if self._async_thread is not None and self._async_thread.is_alive():
            self._async_thread.join(timeout=1.0)
        try:
            self._httpd.shutdown()
        except Exception:
            pass
        try:
            self._httpd.server_close()
        except Exception:
            pass


class FilteredHistoryLedgerAdapter:
    """死牌视图增量账本适配器（接生产 `TableMemory`，输出与 DeadLedger 兼容的增量 delta）。

    与 `LedgerHistoryAdapter` 的区别：
      1. 复用已验证的桌面死牌视图过滤（`filter_dead_history_rows` 隐藏 occluded、`apply_fp_filter`
         过滤低置信未静止/冲突矛盾行 + 30px 近距去重），不再把原始 `history_rows()` 直接推给眼镜端；
      2. 自己按 `ledger_id = track_id` 维护「上次推送快照 vs 本次视图快照」差集：
         只有真正新增/消失/位置或牌名变化才产出 `added`/`removed_ids`/`updated_ids`；
         死牌不变时返回全空增量，`BoxWorker` 据此发送 `noop` 而不是重复推全量或重排列表；
      3. 顺序严格按 `seq` 升序，`ledger_id` 用稳定的 `track_id`（重排或重复识别不会改变 ID）。
    `external_memory=True`（默认）时 `update()` 只读取已更新的 memory，不再重复调用 `memory.update`；
    `external_memory=False` 时与 `LedgerHistoryAdapter` 一样自己驱动 memory.update，兼容独立回放。
    """

    def __init__(
        self,
        memory: Any,
        *,
        external_memory: bool = True,
        hide_occluded: bool = True,
        use_fp_filter: bool = True,
    ) -> None:
        from ..dead_ledger import filter_dead_history_rows

        self.memory = memory
        self.external_memory = bool(external_memory)
        self.hide_occluded = bool(hide_occluded)
        self.use_fp_filter = bool(use_fp_filter)
        self._clean = filter_dead_history_rows
        self._version = 0
        self._prev_rows: dict[int, dict] = {}
        self._snap: list[dict] = []

    def _clean_rows(self, now_t: float | None = None) -> list[dict]:
        from ..dead_ledger import filter_dead_history_rows
        from ..fp_filter_cand import apply_fp_filter

        raw = list(self.memory.history_rows() or ())
        all_tr = list(getattr(self.memory, "_tracks", {}).values()) + list(getattr(self.memory, "_gone", []))
        rows = self._clean(raw, hide_occluded=self.hide_occluded, hide_unnamed=True)
        if self.use_fp_filter:
            rows = apply_fp_filter(rows, now_t=now_t, tracks=all_tr)
        out: list[dict] = []
        for r in rows:
            b = r.get("box") or []
            if len(b) < 4:
                continue
            if r.get("meld") or r.get("claimed") or r.get("predeal"):
                continue
            tid = int(r.get("track_id") if r.get("track_id") is not None else (r.get("seq") or 0))
            lid = tid
            seq = int(r.get("seq") or len(out) + 1)
            ft = float(r.get("first_t") or r.get("t") or 0.0)
            ct = float(r.get("confirmed_t") or r.get("t") or ft)
            d = {
                "ledger_id": lid,
                "track_id": tid,
                "tile": str(r.get("tile") or ""),
                "box": [float(v) for v in b[:4]],
                "seq": seq,
                "first_t": ft,
                "confirmed_t": ct,
                "t": ct,
                "status": "DEAD",
                "claimed": False,
                "meld": False,
                "predeal": False,
                "marked": bool(r.get("marked", False)),
                "locked": True,
                "tentative": False,
                "user_fixed": bool(r.get("user_fixed") or r.get("user")),
                "source": "dead_ledger_view",
                "zone": "未归属",
            }
            out.append(normalize_row(d))
        out.sort(key=lambda x: (int(x["seq"]), int(x["ledger_id"])))
        return out

    @staticmethod
    def _sig(r: Mapping[str, Any]) -> tuple:
        b = r.get("box") or [0, 0, 0, 0]
        return (str(r.get("tile")), int(r.get("seq")), tuple(round(float(v), 1) for v in b[:4]))

    def update(self, t: float, rows: Sequence[Mapping[str, Any]], motion: Any = None, hand_boxes: Any = None) -> dict:
        if not self.external_memory:
            try:
                self.memory.update(t, list(rows), motion=motion, fast=False, hand_tiles=None, hand_discard=None)
            except TypeError:
                self.memory.update(t, list(rows))
        cur = self._clean_rows(now_t=float(t))
        self._snap = cur
        cur_by = {int(r["ledger_id"]): r for r in cur}
        added = [r for r in cur if int(r["ledger_id"]) not in self._prev_rows]
        removed_ids = [lid for lid in self._prev_rows if lid not in cur_by]
        updated_ids = [int(r["ledger_id"]) for r in cur
                       if int(r["ledger_id"]) in self._prev_rows
                       and self._sig(self._prev_rows[int(r["ledger_id"])]) != self._sig(r)]
        if added or removed_ids or updated_ids:
            self._version += 1
        self._prev_rows = cur_by
        return {
            "version": self._version,
            "added": added,
            "claimed": [],
            "updated_ids": updated_ids,
            "removed_ids": removed_ids,
        }

    def snapshot(self) -> list[dict]:
        return [dict(r) for r in self._snap] if self._snap else self._clean_rows()
