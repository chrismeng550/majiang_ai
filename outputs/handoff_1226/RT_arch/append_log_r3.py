# -*- coding: utf-8 -*-
from pathlib import Path

entry = """

## 6. 步骤五 R3：抽出 `mahjong/live_routes.py`（HTTP 路由层，RT_arch，2026-12-26）

### 改了什么
- 新增 `mahjong/live_routes.py`（930 行）：把 `live_server._make_handler.LiveHandler` 的 `do_GET`（13 条 if 链）与 `do_POST`（前置解析 + 19 个 action elif 链 + 统一异常/收尾）逐字抽成
  `GET_ROUTES`（有序路由表，每条带一行职责注释）+ `handle_*` 独立处理函数 + `POST_HANDLERS` 动作表 + `dispatch_get/dispatch_post` 骨架；
- `mahjong/live_server.py`：`do_GET`/`do_POST` 变为同名薄方法（各 1 行调用 `live_routes.dispatch_get/post(self, server)`），4128→3394 行；
  顶部新增 `from . import live_routes`。`_send_index/_glasses_payload/_serve_*` 等类方法与响应工具（_send_json/_send_html/_send_bytes/_send_jpeg、状态码、Header）全部原样保留在类上，由 dispatch 经 h 调用。
- 新增 `tests/test_rt_arch_routes.py`（4 用例）。

### 为什么安全
- AST 审计（`r3_audit.py`）：do_GET 体自由名 6 个、do_POST 体自由名 48 个（除 except 绑定 exc / 闭包 server 外全部为 live_server 模块级名）；live_routes 函数体内这些名字统一写成 `_LS.<name>` 运行时解析（tokenize 坐标级替换，保留全部原始空白/注释/docstring，不触碰字符串与赋值/关键字参数位），与搬运前在 live_server 全局命名空间解析完全等价——包括测试对 live_server 属性的运行时 monkeypatch。
- 循环 import 安全：live_routes 顶层只 `from . import live_server as _LS`（不取属性）；live_server 顶层 `from . import live_routes`（不取名字）；两种导入先后顺序实测均通过。
- 分派语义逐条对照：GET 表顺序=旧 if 链顺序（含 404 兜底用 parsed.path）；api_glasses 大分支（含 corrections/annotations/diag 子支与轮询主接口回退）整体逐字保留嵌套顺序；POST 骨架（Content-Length 容错、b"{}" 默认、非 dict 报 400、api/glasses 前缀 404、session 缺失 404、?t= 优先 URL、except ApiError→ValueError→Exception 顺序与文案）逐字保留；唯一机械变换：auto 动作分支的提前 return 改为 `return RESPONDED` 哨兵由 dispatch 等价返回。

### 等价性证据
- `tests/test_rt_arch_routes.py`：路由表顺序/动作集合断言、谓词抽样（含 len>=3 边界）、do_GET/do_POST 体已薄为单条 dispatch 调用（AST 断言）；
- **双服务器逐字节对照**：同一批 20 个请求（GET 15 + POST 5，覆盖 health/落地页/规则列表/各不存在会话/未知路径/坏 JSON/未知 action）分别打到「bak_r3 旧模块起的 LiveServer」与「新 live_server 起的 LiveServer」（随机端口并行），状态码/Content-Type/响应体逐字节一致（含中文错误文案与 400/404/500 语义；仅落地页等含动态内容路径比状态码+类型）。
- fast 判定网格：`live_server._compute_fast` vs `live_helpers._compute_fast` 11 万+ 组合零差异（本步未动，例行回归）；过滤链位序校验 history_rows→drop_stale→dead→hand_band→fp→meldzone→table_history 不变。

### 验证结果
- 守卫 4 passed；全量 `.venv/Scripts/python.exe -X utf8 -m pytest -q --tb=short --basetemp=outputs/handoff_1226/_pt_rtarch3` → **1239 passed, 0 failed**（基线 1228 + 本轮 4 + 并行同事新增 7，无本步引入失败）。

### 回退方法
删除（移出）`mahjong/live_routes.py` 与 `tests/test_rt_arch_routes.py`，把 `outputs/handoff_1226/RT_arch/live_server.py.bak_r3` 复制回 `mahjong/live_server.py` 即整步还原。勿用 git checkout（工作区含他人未提交改动）。

### 下一步候选（需确认）
R4：`live_worker.py` 拆 `_auto_worker` 阶段函数（_pick_frame_and_target/_analyze_stage/_store_stage/_fast_decision），核心调度语义逐字保留并加注释。
"""

p = Path("D:/AI-Projects/mahjong_ai_v1/docs/解耦重构执行日志_20261226.md")
t = p.read_text(encoding="utf-8-sig")
assert "步骤五 R3" not in t
p.write_text(t.rstrip() + entry, encoding="utf-8")
print("log ok", len(t) + len(entry))
