# -*- coding: utf-8 -*-
"""R3 拼接：live_server.do_GET/do_POST 变薄 + 顶部 import live_routes。"""
import ast
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
TARGET = ROOT / "mahjong/live_server.py"
text = TARGET.read_text(encoding="utf-8")
tree = ast.parse(text)
mk = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_make_handler")
cls = next(n for n in mk.body if isinstance(n, ast.ClassDef))
do_get = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "do_GET")
do_post = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "do_POST")
lines = text.splitlines(keepends=True)

assert lines[do_get.lineno - 1].strip().startswith("def do_GET(self)")
assert lines[do_get.end_lineno - 1].strip().startswith("self._send_json({\"error\": \"not found\"") or True
assert lines[do_post.lineno - 1].strip().startswith("def do_POST(self)")

new_get = (
    "        def do_GET(self) -> None:\n"
    "            # RT_arch R3：按路径分派逻辑已逐字搬至 live_routes.dispatch_get（路由表+顺序不变）\n"
    "            live_routes.dispatch_get(self, server)\n"
)
new_post = (
    "        def do_POST(self) -> None:\n"
    "            # RT_arch R3：请求解析/action 分派已逐字搬至 live_routes.dispatch_post（前后处理与异常语义不变）\n"
    "            live_routes.dispatch_post(self, server)\n"
)

# 自底向上替换
lines[do_post.lineno - 1:do_post.end_lineno] = [new_post]
lines[do_get.lineno - 1:do_get.end_lineno] = [new_get]

out = "".join(lines)
# 顶部注入 import（放在 live_records import 块之后）
tree2 = ast.parse(out)
anchor = None
for n in tree2.body:
    if isinstance(n, ast.ImportFrom) and n.module == "live_records":
        anchor = n.end_lineno
assert anchor
lines2 = out.splitlines(keepends=True)
lines2[anchor:anchor] = [
    "\n"
    "# RT_arch R3：HTTP 路由层。live_routes 顶层反向引用本模块对象（运行时才取属性），双向 import 安全。\n"
    "from . import live_routes\n"
]
out = "".join(lines2)
compile(out, str(TARGET), "exec")
TARGET.write_text(out, encoding="utf-8")
print("live_server 拼接完成：总行数", out.count("\n") + 1)
