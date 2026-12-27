# -*- coding: utf-8 -*-
"""RT_arch R3 守卫：live_routes 路由表抽取的零行为变化。

1) 路由表顺序/动作集合与旧 if 链一致；
2) do_GET/do_POST 已变薄为分派；
3) 关键：同一批 HTTP 请求打到「旧模块(bak_r3)起的服务器」与「新 live_server 起的服务器」，
   状态码 / Content-Type / 响应体逐字节一致。
"""
import ast
import http.client
import importlib.util
import json
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BAK = ROOT / "outputs/handoff_1226/RT_arch/live_server.py.bak_r3"

EXPECTED_GET_ORDER = [
    "health", "index", "glasses_new", "glasses_page", "api_rulesets", "api_glasses",
    "live_page", "stream", "frame", "api_analysis", "api_session", "export",
]
EXPECTED_POST_ACTIONS = {
    "hand", "correct", "hand_draw", "annotate", "annotate_delete", "event", "undo",
    "event_delete", "correction_delete", "correction_clear", "diag", "saved_mode",
    "saved_clear", "legacy_purge", "auto_ignore", "owner_mode", "marks_dedupe",
    "marks_clear", "auto",
}


def _load_bak_module():
    tmp = ROOT / "outputs/handoff_1226/RT_arch/_bak_live_server_routes_mod.py"
    tmp.write_bytes(BAK.read_bytes())
    spec = importlib.util.spec_from_file_location("mahjong._rtarch_routes_bak", tmp)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_routing_table_order_and_actions():
    from mahjong import live_routes as LR
    assert [name for name, _m, _f in LR.GET_ROUTES] == EXPECTED_GET_ORDER
    assert set(LR.POST_HANDLERS) == EXPECTED_POST_ACTIONS


def test_get_predicates_sample():
    from mahjong import live_routes as LR
    match = {name: m for name, m, _f in LR.GET_ROUTES}
    assert match["health"](["health"])
    assert match["index"]([])
    assert not match["index"](["x"])
    assert match["glasses_new"](["glasses"])
    assert match["glasses_page"](["glasses", "sid"])
    assert match["api_rulesets"](["api", "rulesets"])
    assert match["api_glasses"](["api", "glasses", "sid"])
    assert match["api_glasses"](["api", "glasses", "sid", "corrections"])
    assert not match["api_glasses"](["api", "glasses"])          # len>=3 才匹配（与旧 if 链一致）
    assert match["live_page"](["live", "sid"])
    assert match["api_analysis"](["api", "analysis", "sid"])
    assert match["api_session"](["api", "session", "sid"])
    assert match["export"](["export", "sid"])


def test_handler_is_thin_dispatch():
    tree = ast.parse((ROOT / "mahjong/live_server.py").read_text(encoding="utf-8"))
    mk = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_make_handler")
    cls = next(n for n in mk.body if isinstance(n, ast.ClassDef))
    for name in ("do_GET", "do_POST"):
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
        body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
        assert len(body) == 1 and "live_routes.dispatch" in ast.unparse(body[0]), name


def _serve(mod):
    srv = mod.LiveServer(host="127.0.0.1", port=0, uploads_dir=ROOT / "data/uploads",
                         games_dir=ROOT / "data/games_rtarch_test",
                         learning_dir=ROOT / "data/learning_rtarch_test")
    return srv


def _req(port, method, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {"Content-Type": "application/json"} if body is not None else {}
    conn.request(method, path, body=body, headers=headers)
    r = conn.getresponse()
    data = r.read()
    ct = r.getheader("Content-Type")
    status = r.status
    conn.close()
    return status, ct, data


REQUESTS = [
    ("GET", "/health", None),
    ("GET", "/", None),
    ("GET", "/api/rulesets", None),
    ("GET", "/glasses/nope", None),
    ("GET", "/api/glasses/nope", None),
    ("GET", "/api/glasses/nope/corrections", None),
    ("GET", "/api/glasses/nope/annotations", None),
    ("GET", "/api/glasses/nope/diag", None),
    ("GET", "/api/session/nope", None),
    ("GET", "/live/nope", None),
    ("GET", "/frame/nope", None),
    ("GET", "/stream/nope", None),
    ("GET", "/api/analysis/nope", None),
    ("GET", "/export/nope", None),
    ("GET", "/totally/unknown", None),
    ("POST", "/api/glasses/nope/hand", json.dumps({"tiles": "1万"}).encode()),
    ("POST", "/api/glasses/sid/event", b"not-json"),
    ("POST", "/api/other", b"{}"),
    ("POST", "/api/glasses/nope/whatever_action", b"{}"),
    ("POST", "/glasses", b"{}"),
]


def test_http_bytes_identical_old_vs_new():
    old = _load_bak_module()
    from mahjong import live_server as new
    s_old = _serve(old)
    s_new = _serve(new)
    try:
        for method, path, body in REQUESTS:
            a = _req(s_old.port, method, path, body)
            b = _req(s_new.port, method, path, body)
            if path in ("/", "/glasses/nope", "/live/nope"):
                # 落地页/页面类响应包含会话列表与时间等实例相关动态内容：只比对状态码与类型
                assert a[0] == b[0] and (a[1] or "").split(";")[0] == (b[1] or "").split(";")[0], (path, a[:2], b[:2])
            else:
                assert a == b, (path, a, b)
    finally:
        s_old.stop()
        s_new.stop()
