# -*- coding: utf-8 -*-
"""GET 路由与处理器（从 live_routes.py 逐字搬出，顺序即旧 do_GET if 链）。"""
from __future__ import annotations

from . import live_server as _LS


# -------------------------------------------------------------------------- GET
# 每条路由：(名称, 匹配谓词, 处理函数)。顺序 == 旧 do_GET if 链顺序，改顺序会改匹配语义。


def handle_health(h, server, parts, qs) -> None:
    # 健康检查：纯文本 ok
    h._send_bytes(b"ok", "text/plain; charset=utf-8")


def handle_index(h, server, parts, qs) -> None:
    # 落地页：会话列表 + 玩法/视频选择
    h._send_index()


def handle_glasses_new(h, server, parts, qs) -> None:
    # 创建智能眼镜会话并 302 跳转到 /glasses/<id>
    h._create_glasses_and_redirect(qs)


def handle_glasses_page(h, server, parts, qs) -> None:
    # 眼镜 HUD 页面本体
    h._serve_glasses_page(parts[1])


def handle_api_rulesets(h, server, parts, qs) -> None:
    # 玩法列表（不含规则 config 细节）
    options = [
        {k: v for k, v in item.items() if k != "config"}
        for item in _LS.list_ruleset_options()
    ]
    h._send_json({"rulesets": options})


def handle_api_glasses(h, server, parts, qs) -> None:
    # 眼镜状态 API：?t= 轮询主接口；子路由 corrections/annotations/diag（逐字搬自旧 do_GET 内联链）
    if len(parts) >= 4 and parts[3] == "corrections":
        record = server.get_session(parts[2])
        if record is None:
            h._send_json({"error": "会话不存在"}, status=404)
        else:
            h._send_json({
                "ok": True,
                "corrections": _LS.list_corrections(
                    record.video_path, learning_dir=record.learning_dir
                ),
            })
        return
    if len(parts) >= 4 and parts[3] == "annotations":
        record = server.get_session(parts[2])
        if record is None:
            h._send_json({"error": "会话不存在"}, status=404)
        else:
            h._send_json({
                "ok": True,
                "annotations": _LS.list_annotations(
                    record.video_path, learning_dir=record.learning_dir
                ),
            })
        return
    if len(parts) >= 4 and parts[3] == "diag":
        record = server.get_session(parts[2])
        if record is None:
            h._send_json({"error": "会话不存在"}, status=404)
        else:
            try:
                n = int(_LS._q_float(qs, "n", 5))
            except (TypeError, ValueError):
                n = 5
            rec_obj = getattr(record, "diag_recorder", None)
            summary = rec_obj.summary() if rec_obj is not None else {
                "enabled": bool(record.diag_enabled),
                "path": record.diag_log_path or "", "frames": 0,
                "video": record.video_name, "session": record.session_id,
            }
            h._send_json({
                "ok": True,
                "enabled": bool(record.diag_enabled),
                "log_path": record.diag_log_path,
                "summary": summary,
                "frames": rec_obj.recent(max(1, min(50, n))) if rec_obj is not None else [],
            })
        return
    h._serve_glasses_api(parts[2], qs)
    return


def handle_live_page(h, server, parts, qs) -> None:
    # 旧版大屏页面
    h._serve_live_page(parts[1])


def handle_stream(h, server, parts, qs) -> None:
    # MJPEG 推流（顺序解码 + 按倍速节流）
    h._serve_stream(parts[1], qs)


def handle_frame(h, server, parts, qs) -> None:
    # 单帧 JPEG
    h._serve_frame(parts[1], qs)


def handle_api_analysis(h, server, parts, qs) -> None:
    # 离线分析 API（按会话 id 现算）
    h._serve_analysis(parts[2], qs)
    return


def handle_api_session(h, server, parts, qs) -> None:
    # 会话 meta（规则/手牌/模式），旧 do_GET 内联分支逐字搬入
    record = server.get_session(parts[2])
    if record is None:
        h._send_json({"error": "会话不存在"}, status=404)
    else:
        h._send_json(record.meta())
    return


def handle_export(h, server, parts, qs) -> None:
    # 导出对局文件
    h._serve_export(parts[1])


GET_ROUTES = [
    ("health", lambda p: p == ["health"], handle_health),                      # 健康检查
    ("index", lambda p: not p, handle_index),                                  # 落地页
    ("glasses_new", lambda p: p == ["glasses"], handle_glasses_new),           # 创建会话并跳转
    ("glasses_page", lambda p: p[0] == "glasses" and len(p) >= 2, handle_glasses_page),  # HUD 页
    ("api_rulesets", lambda p: p == ["api", "rulesets"], handle_api_rulesets),  # 玩法列表
    ("api_glasses", lambda p: p[0] == "api" and len(p) >= 3 and p[1] == "glasses",
     handle_api_glasses),                                                      # 眼镜状态 API（含子路由）
    ("live_page", lambda p: p[0] == "live" and len(p) >= 2, handle_live_page),  # 旧大屏页
    ("stream", lambda p: p[0] == "stream" and len(p) >= 2, handle_stream),      # MJPEG 推流
    ("frame", lambda p: p[0] == "frame" and len(p) >= 2, handle_frame),         # 单帧 JPEG
    ("api_analysis", lambda p: p[0] == "api" and len(p) >= 3 and p[1] == "analysis",
     handle_api_analysis),                                                     # 离线分析
    ("api_session", lambda p: p[0] == "api" and len(p) >= 3 and p[1] == "session",
     handle_api_session),                                                      # 会话 meta
    ("export", lambda p: p[0] == "export" and len(p) >= 2, handle_export),      # 导出
]


def dispatch_get(h, server) -> None:
    parsed = _LS.urlparse(h.path)
    parts = [p for p in parsed.path.split("/") if p]
    qs = _LS.parse_qs(parsed.query)

    for _name, _match, handle in GET_ROUTES:
        if _match(parts):
            handle(h, server, parts, qs)
            return
    h._send_json({"error": "not found", "path": parsed.path}, status=404)
