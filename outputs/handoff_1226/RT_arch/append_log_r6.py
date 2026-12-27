# -*- coding: utf-8 -*-
from pathlib import Path

entry = r"""

## 9. 步骤八 R6：抽出 `mahjong/live_saved.py`（saved_mode 回放簇，RT_arch，2026-12-26）

### 改了什么
- 新增 `mahjong/live_saved.py`（248 行）：live_server 的 saved_mode 回放 4 个模块级函数**逐字**搬入——
  `_manual_hand_active`（手动纠正手牌生效窗口）、`_saved_cutoff`（回放截止线，首用固化到 record）、
  `_saved_effective_at`（当前时点是否走回放）、`_build_saved_auto`（事件+快照→与实时同构的 auto 结果）。
- `mahjong/live_server.py` 2961→2766 行：4 个 def 原位置留指针注释；尾部 `from . import live_saved as _live_saved`（只按模块 import）；4 个原名由 live_saved 尾部回填进 live_server globals（等效 re-export，调用点零改动）。
- 新增 `tests/test_rt_arch_saved.py`（6 用例）。

### 判据与审计（SOP-1，r6_audit.py）
- 4 个函数全部零模块全局写、零 global 声明、零模块级可变对象变异 → **无一因写全局被排除**。
  特别说明 `_saved_cutoff` 写 `record.saved_cutoff_ids`：这是**参数对象**（会话记录）上的状态，不是 live_server 模块全局，搬运前后同一对象同一写法，语义不变。
- 非内建自由名（统一 `_LS.<name>` 运行时解析）：`MANUAL_HAND_WINDOW`、`SAVED_NEAR_TOL`、`saved_max_ids`、`saved_near`、`_history_preload_enabled`（留 live_server 的通用 env 助手）、`list_recognition_events`、`latest_hand_snapshot`、`_video_size_cached`（留 live_server）、同簇 `_saved_cutoff`。
- **本簇默认参数只有 `None`**（`cutoff: Optional[tuple]=None`）——无任何 def 期名字求值，天然满足“不得 import 期求值 _LS.<常量>”的强约束（上一轮 R5 的 ORIGIN_MIN_AREA_FRAC 默认参数坑在本簇不存在）。
- 引用面核查：live_server 内 12 处调用（_auto_worker/_run/HTTP 层）全部 LOAD_GLOBAL 原槽位；live_routes 经 `_LS._saved_cutoff/_LS._manual_hand_active` 引用（回填后同对象可解析）；tests/test_no_history_preload.py 顶层 `from mahjong.live_server import _saved_effective_at`（回填发生在 live_server 执行尾部，模块 import 完成后名字可用，实测通过）。

### 装配机制（沿用 R5 已验证模式）
live_server 尾部只按模块 import live_saved；live_saved 模块尾 `_LS.X = X` 回填 4 个原名到 live_server.\_\_dict\_\_（与搬运前同一全局槽位，测试 setattr 语义不变）；双向 import 顺序均安全（R5 曾按名顶层 import 复现 ImportError，此处规避）。

### 等价性证据
- `test_ast_bodies_identical_vs_bak`：4 个函数体（含 docstring）与 `live_server.py.bak_r6` AST unparse 逐字一致（`_LS.` 归一后 unified diff 空）。
- `test_identity_and_constants`：`live_server.X is live_saved.X` 4/4 True；MANUAL_HAND_WINDOW / SAVED_NEAR_TOL 与 bak 逐值相等（开关默认值零改动）。
- `test_import_order_subprocess`：真实子进程 LS→SV 与 SV→LS 两种顺序各跑，身份断言 True。
- `test_manual_hand_active_boundaries`：未开 override/旧语义恒生效/窗口边界 ±W（含等号与 +1e-6）/非法 t 保守 True/空手牌不生效——5 类断言逐一对齐原 docstring 语义。
- `test_parity_cutoff_effective_build`：两侧各 patch 自己解析域的同名槽位（monkeypatch 自动回滚，不污染其它用例），6 组 `_saved_effective_at` 组合（回放/仅未来/无数据/数据源异常/未开 saved_mode/主开关关）+ 4 组 `_build_saved_auto`（空/全量/无快照/无 id 事件）逐字段对拍 + `_saved_cutoff` 固化与异常 (0,0) 路径，全部相等；saved_near 断言了 cutoff=(5,5) 透传。
- `test_call_sites_counts_unchanged`：AST 外部引用计数改前后一致；live_routes 两处 `_LS.` 引用在位。
- 例行：fast 网格 LS↔LH 0 差异；过滤链位序校验 OK；`_auto_worker`/`_run`/HTTP 层未触碰。

### 验证结果
- 守卫 6 passed。
- 全量第一轮出现 `test_rt_arch_saved` 5 例 + 队友 `test_perc_arch_hand::test_moved_methods_ast_verbatim_against_backup` 同时失败——**取证为队友并发改写 live_server.py 的窗口撞车**（同机并行拆分，守卫单独重跑立即 6 passed）；重跑全量 → **1293 passed, 0 failed**（基线 ≥1279 由并行同事推高到 1293，全绿；未改任何既有测试）。

### 回退方法
删除（移出）`mahjong/live_saved.py` 与 `tests/test_rt_arch_saved.py`，把 `outputs/handoff_1226/RT_arch/live_server.py.bak_r6` 复制回 `mahjong/live_server.py` 即整步还原（注意：备份取于本轮装配前，若期间他人已再改 live_server，应只还原本簇相关段落而非整文件覆盖——本次全量绿在拼接后文件上直接取得，未发生覆盖冲突）。勿用 git checkout（工作区含他人未提交改动）。

### 下一步候选（需确认）
A) `_make_handler` 内 `LiveHandler` 的类方法簇（_glasses_payload/_serve_* 等大方法再分阶段，R3 已抽走路由分派，剩余是响应组装）；
B) 消除四个拆分模块（live_routes/live_worker/live_origin/live_saved）的 `_LS` 惰性环：共享常量与 `_env_flag`/`_history_preload_enabled` 下沉 live_helpers，一次性解耦（收益：去掉回填魔法，代价：需再验一轮 monkeypatch 面）。
"""

p = Path("D:/AI-Projects/mahjong_ai_v1/docs/解耦重构执行日志_20261226.md")
t = p.read_text(encoding="utf-8-sig")
assert "步骤八 R6" not in t
p.write_text(t.rstrip() + entry, encoding="utf-8")
print("log ok")
