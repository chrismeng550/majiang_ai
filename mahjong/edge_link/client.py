# -*- coding: utf-8 -*-
"""眼镜/模拟眼镜端：本地死牌状态镜像（硬顶防改名/防误删/顺序不变）与 HTTP 客户端。"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .protocol import normalize_row


class EdgeLinkError(Exception):
    """端边通信错误：携带 HTTP status（连接层错误为 -1）与响应文本前 200 字。"""

    def __init__(self, status: int, body: str) -> None:
        self.status = int(status)
        self.body = str(body or "")[:200]
        super().__init__(f"EdgeLinkError(status={self.status}): {self.body}")


class HudMirror:
    """眼镜端本地账本镜像：只按增量更新，死牌在本地永不自动改名、永不自动删除、永不换序。"""

    def __init__(self) -> None:
        self._rows: dict[int, dict] = {}
        self.local_version = 0
        self.illegal_renames_total = 0
        self.illegal_removals_total = 0

    def ordered_rows(self) -> list[dict]:
        return sorted(self._rows.values(), key=lambda r: (int(r["seq"]), int(r["ledger_id"])))

    def _upsert_protect(self, row: Mapping[str, Any]) -> None:
        nr = normalize_row(row)
        lid = nr["ledger_id"]
        cur = self._rows.get(lid)
        if cur is None:
            self._rows[lid] = nr
            return
        old_tile = cur["tile"]
        old_seq = cur["seq"]
        old_is_dead = str(cur.get("status") or "DEAD") == "DEAD"
        cur.update(nr)
        cur["seq"] = old_seq
        if old_is_dead and str(old_tile) != str(cur.get("tile")):
            cur["tile"] = old_tile
            self.illegal_renames_total += 1

    def apply(self, msg: Mapping[str, Any]) -> bool:
        if not msg.get("delta", True):
            # 全量快照：整表替换，但先统计「之前存在的 DEAD 行在新快照里少了多少」
            new_rows = [normalize_row(r) for r in (msg.get("rows") or ())]
            new_ids = {r["ledger_id"] for r in new_rows}
            for lid, old in self._rows.items():
                if lid not in new_ids and str(old.get("status") or "DEAD") == "DEAD":
                    self.illegal_removals_total += 1
            self._rows = {r["ledger_id"]: dict(r) for r in new_rows}
            self.local_version = int(msg.get("version") or 0)
            return True

        if msg.get("noop"):
            v = int(msg.get("version") or self.local_version)
            if v == self.local_version:
                return True
            # noop 版本号不同步也视为断档，交给调用方重试/拉快照
            return False

        base_v = msg.get("base_version")
        if base_v is None or int(base_v) != self.local_version:
            return False

        for key in ("added", "claimed", "updated"):
            for r in msg.get(key) or ():
                if isinstance(r, Mapping):
                    self._upsert_protect(r)

        removed = [int(x) for x in (msg.get("removed_ids") or ())]
        if removed:
            if msg.get("allow_remove"):
                for rid in removed:
                    self._rows.pop(rid, None)
            else:
                # 协议禁止自动删死牌：默认拒绝删除并计违规
                for rid in removed:
                    if rid in self._rows:
                        self.illegal_removals_total += 1
        self.local_version = int(msg["version"])
        return True

    def tile_counts(self) -> dict[str, int]:
        cnt: Counter[str] = Counter()
        for r in self._rows.values():
            if r.get("meld") or r.get("claimed") or r.get("status") == "CLAIMED_MELD":
                continue
            t = str(r.get("tile") or "")
            if t and t != "?":
                cnt[t] += 1
        return dict(sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])))

    def render_text_summary(self) -> str:
        counts = self.tile_counts()
        total = sum(counts.values())
        detail = " ".join(f"{k}{v}" for k, v in counts.items())
        return f"共{total}张" + (f" | {detail}" if detail else "")


class EdgeBoxClient:
    def __init__(self, base_url: str, timeout: float = 2.0) -> None:
        self.base_url = str(base_url).rstrip("/")
        self.timeout = float(timeout)
        self.last_pushed_hud: dict | None = None

    def _request(self, method: str, path: str, body: bytes | None = None, headers: Mapping[str, str] | None = None) -> dict:
        req = Request(self.base_url + path, data=body, method=method, headers=dict(headers or {}))
        try:
            with urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
                return json.loads(raw.decode("utf-8"))
        except HTTPError as exc:
            raw = b""
            try:
                raw = exc.read()
            except Exception:
                pass
            raise EdgeLinkError(exc.code, raw.decode("utf-8", errors="replace")) from exc
        except (URLError, OSError, TimeoutError, ValueError) as exc:
            raise EdgeLinkError(-1, str(exc)) from exc

    def push_frame_jpeg(
        self, jpeg_bytes: bytes, frame_seq: int | None = None, capture_t: float | None = None,
    ) -> dict:
        headers = {"Content-Type": "application/octet-stream"}
        if frame_seq is not None:
            headers["X-Frame-Seq"] = str(int(frame_seq))
        if capture_t is not None:
            headers["X-Capture-T"] = f"{float(capture_t):.6f}"
        data = self._request("POST", "/v1/frame", body=bytes(jpeg_bytes), headers=headers)
        if isinstance(data, dict) and data.get("hud") is not None:
            self.last_pushed_hud = data["hud"]
        return data

    def _get_hud(self, since_version: int) -> dict:
        return self._request("GET", f"/v1/hud?since_version={int(since_version)}")

    def pull_hud(self, mirror: HudMirror) -> dict:
        sv = int(mirror.local_version)
        msg = self._get_hud(sv)
        if mirror.apply(msg):
            return msg
        # 版本接不上：重试一次增量查询，仍失败则显式拉全量快照恢复
        msg = self._get_hud(sv)
        if mirror.apply(msg):
            return msg
        msg = self._get_hud(0)
        mirror.apply(msg)
        return msg

    def health(self) -> dict:
        return self._request("GET", "/v1/health")


def encode_jpeg_bgr(frame_bgr: Any) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        raise EdgeLinkError(-1, "cv2.imencode failed")
    return buf.tobytes()
