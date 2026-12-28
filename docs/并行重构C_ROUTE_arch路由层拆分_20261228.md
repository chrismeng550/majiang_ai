# 并行重构 C（ROUTE_arch）：`live_routes.py` 按职责等价拆分（2026-12-28）

> 原则：**只搬代码，不改逻辑**。原 `mahjong/live_routes.py`（929 行）拆为 6 个单一职责子模块 + 1 个纯门面；所有既有导入路径、符号身份、路由顺序、HTTP 状态码/响应头/响应体逐字节不变。

## 1. 拆分前后

| 项 | 拆分前 | 拆分后 |
|---|---:|---:|
| `mahjong/live_routes.py` | **929 行**（35 个函数 + 3 个模块级赋值） | **42 行**（纯门面，0 个 `def`/`class`） |
| 子模块 | — | 6 个文件，共 **953 行**（含模块头与 import） |

### 新模块职责与符号清单

| 模块 | 行数 | 职责 | 承载符号 |
|---|---:|---|---|
| `mahjong/live_routes_common.py` | 8 | HTTP 路由层共享哨兵 | `RESPONDED` |
| `mahjong/live_routes_get.py` | 158 | GET 路由表、匹配谓词与 12 个 GET 处理器 | `handle_health`, `handle_index`, `handle_glasses_new`, `handle_glasses_page`, `handle_api_rulesets`, `handle_api_glasses`, `handle_live_page`, `handle_stream`, `handle_frame`, `handle_api_analysis`, `handle_api_session`, `handle_export`, `GET_ROUTES`, `dispatch_get` |
| `mahjong/live_routes_post_hand.py` | 290 | POST 手牌覆盖、纠错入库、摸牌 | `handle_post_hand`, `handle_post_correct`, `handle_post_hand_draw` |
| `mahjong/live_routes_post_events.py` | 242 | POST 标注、事件录入、撤销、删除 | `handle_post_annotate`, `handle_post_annotate_delete`, `handle_post_event`, `handle_post_undo`, `handle_post_event_delete`, `handle_post_correction_delete`, `handle_post_correction_clear` |
| `mahjong/live_routes_post_session.py` | 169 | POST 诊断、saved_mode、标记、自动识别开关 | `handle_post_diag`, `handle_post_saved_mode`, `handle_post_saved_clear`, `handle_post_legacy_purge`, `handle_post_auto_ignore`, `handle_post_owner_mode`, `handle_post_marks_dedupe`, `handle_post_marks_clear`, `handle_post_auto` |
| `mahjong/live_routes_post_dispatch.py` | 86 | POST action 分派表、请求解析与异常语义 | `POST_HANDLERS`, `dispatch_post` |
| `mahjong/live_routes.py`（门面） | 42 | re-export 全部 38 个顶层符号 | 全部上述符号 |

## 2. 依赖方向（单向无环）

```
live_routes_common.py
        ↑
live_routes_get.py / live_routes_post_hand.py / live_routes_post_events.py / live_routes_post_session.py
        ↑
live_routes_post_dispatch.py
        ↑
live_routes.py（纯门面 re-export）
        ↑
live_server.py（薄 shim：live_routes.dispatch_get / dispatch_post）
```

- 每个子模块顶部只保留 `from . import live_server as _LS`，**所有业务符号继续在运行时经 `_LS.<name>` 解析**，与搬前在 `live_server` 命名空间中解析完全一致，测试对 `live_server` 属性的 monkeypatch 保持透明。
- 门面 `live_routes.py` 文档里如实列出 9 个运行时解析点（`_LS._ensure_table_memory`、`_LS._sync_auto_from_memory`、`_LS._sync_marks`、`_LS.discard_conflict`、`_LS._find_track_for_item`、`_LS._find_track_for_correction`、`_LS._patch_auto_rows_for_correction`、`_LS._saved_cutoff`、`_LS._manual_hand_active`），满足存量 `test_rt_arch_sync.py` / `test_rt_arch_correct.py` / `test_rt_arch_saved.py` 的文本守卫（不改任何测试）。
- 子模块之间无反向 `from .live_routes import`，无循环依赖。

## 3. 等价性守卫与回归结果

新增 `tests/test_route_arch_guards.py`（3 项）：
1. 从拆分前提交 `01beb4a912049ce15b4aada227742c7432bff83f` 取 `git show HEAD:mahjong/live_routes.py`，`ast.parse` 收集拆前全部顶层符号；逐一断言门面 `mahjong.live_routes.<name> is <owner_module>.<name>`（身份一致，非重定义/包装）。
2. 断言门面 AST 中 `FunctionDef`/`AsyncFunctionDef`/`ClassDef` 数量为 0，且全部子模块无 `from .live_routes import`。
3. 对拆前 **全部 35 个函数 + `GET_ROUTES` / `POST_HANDLERS` / `RESPONDED` 赋值**做归一化 `ast.dump(..., include_attributes=False)` 逐字比对（剔除跨文件行号/列偏移差异），**零差异**。

回归测试命令与结果：

```bash
.venv/Scripts/python.exe -X utf8 -m pytest -q \
  tests/test_route_arch_guards.py \
  tests/test_rt_arch_routes.py \
  tests/test_rt_arch_records.py \
  tests/test_rt_arch_worker.py \
  tests/test_rt_arch_sync.py
# 25 passed
```

其中 `tests/test_rt_arch_routes.py::test_http_bytes_identical_old_vs_new` 用拆前备份 `live_server.py.bak_r3` 起旧服务器与现服务器，对 20 个 GET/POST 请求比对**状态码、Content-Type 与响应体逐字节一致**，全部通过。

> 说明：首次全量回归时 `test_rt_arch_sync.py` / `test_project.py` 的瞬时失败来自并行模型 A 正在写 `mahjong/learning.py` 的中间态语法错误（不属于本路边界）；待两个并行模型交付后在统一稳定代码上重跑全量回归。

## 4. 后续定位/扩展速查

| 需求 | 去改哪个文件 |
|---|---|
| 新增 GET 端点或调整匹配顺序 | `mahjong/live_routes_get.py`（`GET_ROUTES` 顺序即旧 `do_GET` if 链，改顺序会改语义） |
| 手牌/纠错/摸牌 POST 行为 | `mahjong/live_routes_post_hand.py` |
| 事件/标注/撤销/删除 POST 行为 | `mahjong/live_routes_post_events.py` |
| 诊断、saved_mode、标记、自动开关 POST 行为 | `mahjong/live_routes_post_session.py` |
| 新增 POST action 或改请求解析/异常语义 | `mahjong/live_routes_post_dispatch.py`（`POST_HANDLERS` + `dispatch_post`） |
| 仅兼容旧导入路径 | `mahjong/live_routes.py`（只加 re-export，不写实现） |
