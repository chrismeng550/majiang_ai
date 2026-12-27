# -*- coding: utf-8 -*-
"""R3 装配：live_routes.py 生成 + live_server.py do_GET/do_POST 薄分派化。

原则：分支体逐字提取（tokenize 前缀化 _LS./self→h），不改任何判断/顺序/文案。
"""
import ast
import io
import re
import textwrap
import tokenize
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
BAK = ROOT / "outputs/handoff_1226/RT_arch/live_server.py.bak_r3"
CUR = ROOT / "mahjong/live_server.py"
OUT = ROOT / "mahjong/live_routes.py"

src = BAK.read_text(encoding="utf-8")
tree = ast.parse(src)
mk = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_make_handler")
cls = next(n for n in mk.body if isinstance(n, ast.ClassDef))
do_get = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "do_GET")
do_post = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "do_POST")

F = set("""_q_float list_annotations list_corrections list_ruleset_options parse_qs urlparse
ApiError MANUAL_HAND_WINDOW _ensure_table_memory _find_track_for_correction _find_track_for_item
_history_preload_enabled _manual_hand_active _patch_auto_rows_for_correction _saved_cutoff
_sync_auto_from_memory _sync_marks discard_conflict Any DiagnosticsRecorder MELD_ACTIONS
_parse_box_safe _record_runtime_config add_mark annotations_count build_event_from_payload
clear_corrections clear_recognition_data contextlib delete_annotation delete_correction delete_mark
delete_recognition_event delete_recognition_events_near diag_log_path find_mark_issues
get_recognition_event get_tile_spec json legacy_summary list_recognition_events normalize_hand_input
purge_legacy read_frame_at_time record_annotation record_hand_correction record_table_correction
update_recognition_event update_recognition_event_player""".split())


def prefix_ls(code: str) -> str:
    """tokenize 坐标级替换：保留全部原始空白/注释；自由名加 _LS.，self→h。"""
    src_lines = code.splitlines(keepends=True)

    def offs(lineno, col):
        return sum(len(l) for l in src_lines[:lineno - 1]) + col

    toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
    res = []
    prev_end = 0
    for i, tok in enumerate(toks):
        if tok.type == tokenize.ENDMARKER:
            break
        s, e = offs(tok.start[0], tok.start[1]), offs(tok.end[0], tok.end[1])
        res.append(code[prev_end:s])          # 保留 token 之间的原始空白/注释
        text = tok.string
        if tok.type == tokenize.NAME:
            prev_str = toks[i - 1].string if i else ""
            if tok.string == "self" and prev_str != ".":
                text = "h"
            elif tok.string in F and prev_str != ".":
                nxt = toks[i + 1].string if i + 1 < len(toks) else ""
                nxt2 = toks[i + 2].string if i + 2 < len(toks) else ""
                is_store = nxt == "=" and nxt2 != "="
                is_kwarg = nxt == "="
                if not (is_store or is_kwarg):
                    text = f"_LS.{tok.string}"
        res.append(text)
        prev_end = e
    res.append(code[prev_end:])
    return "".join(res)


def stmts_text(fn_node, body) -> str:
    start = body[0].lineno
    end = max(s.end_lineno for s in body)
    lines = src.splitlines()[start - 1:end]
    return textwrap.dedent("\n".join(lines)) + "\n"


# ---- POST：提取 elif 链 ----
post_branches = {}  # action -> source text
cands = [n for n in ast.walk(do_post)
         if isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
         and isinstance(n.test.left, ast.Name) and n.test.left.id == "action"]
chain = min(cands, key=lambda n: n.lineno) if cands else None
assert chain is not None
cur = chain
while isinstance(cur, ast.If):
    t = cur.test
    if (isinstance(t.left, ast.Name) and t.left.id == "action" and t.comparators
            and isinstance(t.comparators[0], ast.Constant)):
        act = t.comparators[0].value
        post_branches[act] = stmts_text(do_post, cur.body)
    cur = cur.orelse[0] if cur.orelse and isinstance(cur.orelse[0], ast.If) else None

assert set(post_branches) == {
    "hand", "correct", "hand_draw", "annotate", "annotate_delete", "event", "undo",
    "event_delete", "correction_delete", "correction_clear", "diag", "saved_mode", "saved_clear",
    "legacy_purge", "auto_ignore", "owner_mode", "marks_dedupe", "marks_clear", "auto",
}, sorted(post_branches)

# ---- GET：提取内联大分支（api/glasses 的 4 子支一体）与 api/session ----
get_blocks = {}
for st in do_get.body:
    if not isinstance(st, ast.If):
        continue
    seg = ast.unparse(st.test)
    if "parts[0]" in seg and "glasses" in seg:
        get_blocks["api_glasses"] = stmts_text(do_get, st.body)
    if seg.startswith("parts[0] == ") and "analysis" in seg:
        get_blocks["api_analysis"] = stmts_text(do_get, st.body)
assert "api_glasses" in get_blocks

HEADER = '''# -*- coding: utf-8 -*-
"""Live HTTP 传输/路由层（RT_arch R3，从 live_server._make_handler 逐字搬出）。

本层只负责「按路径分派 + 请求解析 + 响应组装」，**不含识别业务**：牌桌记忆、
自动识别线程、学习库等业务逻辑仍由 live_server 与既有模块实现，这里只调用。

等价性设计（重要）：
- 所有模块级名字统一经 ``_LS.<name>`` 在**运行时**从 live_server 命名空间解析，
  与搬运前在 live_server 全局中解析完全一致（包括测试对 live_server 属性的运行时 patch）；
- 循环 import 安全：本模块顶部只取 live_server 的模块对象（不访问属性），
  无论先 import 哪一侧都不会读到半成品属性；
- 路由分派顺序与旧 do_GET 的 if 链、do_POST 的 elif 链逐一一致（见各条目注释）。

修改这里会影响：HTTP 状态码、响应头、路由匹配顺序、404/400/500 语义。
不会影响：识别链路（那是 live_server._auto_worker 与 table_memory 的职责）。
"""
from __future__ import annotations

from . import live_server as _LS  # 运行时动态解析；勿改成 from-import 名单（会固化循环顺序）

# dispatch_post 中 handler 已自行发送响应（对应旧 elif 内的提前 return）
RESPONDED = "__live_routes_responded__"


# -------------------------------------------------------------------------- GET
# 每条路由：(名称, 匹配谓词, 处理函数)。顺序 == 旧 do_GET if 链顺序，改顺序会改匹配语义。


def handle_health(h, server, parts, qs) -> None:
    # 健康检查：纯文本 ok
'''

pieces = []

pieces.append(HEADER.rstrip() + "\n    h._send_bytes(b\"ok\", \"text/plain; charset=utf-8\")\n\n\n")

# GET 各 handler
pieces.append(textwrap.dedent('''\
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


'''))

api_g = prefix_ls(get_blocks["api_glasses"])
api_g = textwrap.indent(api_g, "    ")
pieces.append("def handle_api_glasses(h, server, parts, qs) -> None:\n"
              "    # 眼镜状态 API：?t= 轮询主接口；子路由 corrections/annotations/diag（逐字搬自旧 do_GET 内联链）\n"
              + api_g + "\n\n")

pieces.append(textwrap.dedent('''\
    def handle_live_page(h, server, parts, qs) -> None:
        # 旧版大屏页面
        h._serve_live_page(parts[1])


    def handle_stream(h, server, parts, qs) -> None:
        # MJPEG 推流（顺序解码 + 按倍速节流）
        h._serve_stream(parts[1], qs)


    def handle_frame(h, server, parts, qs) -> None:
        # 单帧 JPEG
        h._serve_frame(parts[1], qs)


'''))
api_a = prefix_ls(get_blocks["api_analysis"])
pieces.append("def handle_api_analysis(h, server, parts, qs) -> None:\n"
              "    # 离线分析 API（按会话 id 现算）\n"
              + textwrap.indent(api_a, "    ") + "\n\n")

pieces.append(textwrap.dedent('''\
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


'''))

# POST handlers
POST_DOC = {
    "hand": "保存/清空本家手牌（手动覆盖；±MANUAL_HAND_WINDOW 生效；可写学习库）",
    "correct": "桌面牌纠正（改名/忽略/改归属，落轨迹+回写已保存记录+学习样本）",
    "hand_draw": "本家摸牌事件（可先记 ?，同步 HandLock）",
    "annotate": "学习模式手动框选（牌/非牌，写牌桌记忆 + annotations 学习库）",
    "annotate_delete": "撤销一条手动标注（memory.revert）",
    "event": "录入出牌/吃碰杠/摸牌事件（冲突二次确认；同步标记/手牌锁定）",
    "undo": "撤销最近一条事件并同步学习库标记",
    "event_delete": "按时间+玩家+动作+牌名删除指定标记",
    "correction_delete": "撤销单条纠正（含样本图）",
    "correction_clear": "清空纠正记录（可按 kinds 分类清）",
    "diag": "识别诊断开关（旁路逐帧日志，不改识别）",
    "saved_mode": "回放已保存结果开关（受历史预载铁律总闸约束）",
    "saved_clear": "清空本视频已保存识别记录并重置状态",
    "legacy_purge": "清理旧版学习数据（先备份数据库）",
    "auto_ignore": "历史误检外观自动忽略开关",
    "owner_mode": "归属功能开关（权限硬顶校验；开启时重推历史归属）",
    "marks_dedupe": "删除 1 秒内重复记录的同牌标记",
    "marks_clear": "清空本视频全部标记（纠正记录保留）",
    "auto": "开启自动识别（失败=会话不存在 404 提前返回）",
}
for act in ["hand", "correct", "hand_draw", "annotate", "annotate_delete", "event", "undo",
            "event_delete", "correction_delete", "correction_clear", "diag", "saved_mode",
            "saved_clear", "legacy_purge", "auto_ignore", "owner_mode", "marks_dedupe",
            "marks_clear", "auto"]:
    body = textwrap.indent(prefix_ls(post_branches[act]), "    ")
    if act == "auto":
        body = re.sub(r"(?m)^(\s+)return$", r"\1return RESPONDED", body)
        pieces.append(f"\ndef handle_post_{act}(h, server, record, payload, t, rules):\n    # POST :{act} — {POST_DOC[act]}\n"
                      + body.rstrip("\n") + "\n    return message\n\n\n")
    else:
        pieces.append(f"\ndef handle_post_{act}(h, server, record, payload, t, rules):\n    # POST :{act} — {POST_DOC[act]}\n"
                      + body.rstrip("\n") + "\n    return message\n\n\n")

POST_HANDLERS_TABLE = """POST_HANDLERS = {
    "hand": handle_post_hand, "correct": handle_post_correct, "hand_draw": handle_post_hand_draw,
    "annotate": handle_post_annotate, "annotate_delete": handle_post_annotate_delete,
    "event": handle_post_event, "undo": handle_post_undo, "event_delete": handle_post_event_delete,
    "correction_delete": handle_post_correction_delete, "correction_clear": handle_post_correction_clear,
    "diag": handle_post_diag, "saved_mode": handle_post_saved_mode, "saved_clear": handle_post_saved_clear,
    "legacy_purge": handle_post_legacy_purge, "auto_ignore": handle_post_auto_ignore,
    "owner_mode": handle_post_owner_mode, "marks_dedupe": handle_post_marks_dedupe,
    "marks_clear": handle_post_marks_clear, "auto": handle_post_auto,
}


def dispatch_post(h, server) -> None:
    parsed = _LS.urlparse(h.path)
    parts = [p for p in parsed.path.split("/") if p]
    try:
        length = int(h.headers.get("Content-Length") or 0)
    except (TypeError, ValueError):
        length = 0
    raw = h.rfile.read(length) if length > 0 else b"{}"
    try:
        payload = _LS.json.loads(raw.decode("utf-8") or "{}")
        if not isinstance(payload, dict):
            raise ValueError("请求体必须是 JSON 对象")
    except Exception as exc:
        h._send_json({"error": f"请求 JSON 无效：{exc}"}, status=400)
        return

    if not (parts[:2] == ["api", "glasses"] and len(parts) >= 4):
        h._send_json({"error": "not found", "path": parsed.path}, status=404)
        return
    session_id, action = parts[2], parts[3]
    record = server.get_session(session_id)
    if record is None:
        h._send_json({"error": "会话不存在"}, status=404)
        return
    # 画面时间优先取 URL 上的 ?t=：“待确认”条提交的事件时间是牌落地的时刻，可能早于当前画面
    t = _LS._q_float(
        _LS.parse_qs(parsed.query), "t",
        _LS._q_float({"t": [str(payload.get("t", record.start_time))]}, "t", record.start_time),
    )
    try:
        rules = record.doc.effective_rules()
        message = ""
        handler = POST_HANDLERS.get(action)
        if handler is None:
            h._send_json({"error": f"未知操作：{action}"}, status=404)
            return
        out = handler(h, server, record, payload, t, rules)
        if out is RESPONDED:
            return
        message = out
        h._save_record(record)
        view = h._glasses_payload(record, t)
    except _LS.ApiError as exc:
        h._send_json({"error": str(exc), "code": exc.code}, status=400)
        return
    except ValueError as exc:
        h._send_json({"error": str(exc)}, status=400)
        return
    except Exception as exc:
        h._send_json({"error": f"操作失败：{exc}"}, status=500)
        return
    h._send_json({"ok": True, "message": message, "view": view})
"""
pieces.append("\n" + POST_HANDLERS_TABLE)

code = "".join(pieces)
compile(code, str(OUT), "exec")
OUT.write_text(code, encoding="utf-8")
print("live_routes.py 写出，行数", code.count("\n") + 1)
