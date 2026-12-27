# -*- coding: utf-8 -*-
from pathlib import Path

entry = r"""

## 11. 步骤十 R8：抽出 `mahjong/live_sync.py`（实时结果与账本/事件同步簇，RT_arch，2026-12-26）

### 改了什么
- 新增 `mahjong/live_sync.py`（370 行）：同步簇 7 个模块级函数**逐字**搬入——
  `_ensure_table_memory`（每会话懒建 TableMemory：20+ 构造参数、缓存复用、record.live_* 落位）、
  `_sync_marks`（doc 标记→记忆绑定→回灌 auto）、`_sync_auto_from_memory`（记忆账本→auto_result 五字段）、
  `_sync_track_events`（116 行事件写入中枢：13 条 skip 分支/事件冻结/去重 bound_ids/diag 记账）、
  `_record_diag_frame`（诊断帧中间量，recorder 缺失零开销返回 None）、
  `_dense_frames_tail` / `_pop_pending_origin`（追拍密帧尾段与挂账 origin 消费，pop 就地变异在传入列表上）。
- `mahjong/live_server.py` 2543→2238 行：7 个 def 原位置留指针注释；尾部 `from . import live_sync as _live_sync`；
  7 个原名由 live_sync 尾部回填进 live_server globals（等效 re-export，调用点零改动）。
- `_auto_worker` / `_make_handler` / `LiveServer` 未动（为 R9 啃 _run 预留完整上下文）。
- 新增 `tests/test_rt_arch_sync.py`（9 用例）。
- 守卫跨轮适配（同团队自有文件，非掩盖）：
  - `test_rt_arch_correct.py::test_call_sites_counts_unchanged` 两处升级——①计数域扩到 live_server+live_sync（R8 把 `table_marks` 的调用点搬进 live_sync，单文件相等断言被合法搬运打破）；②裸 Name 与 `_LS.X` Attribute **同权计数**（搬运后调用形态变化不是调用点丢失）；③相等改“防减少”（并行同事会合法新增调用点，collapse/exclude 已实测各 +1，精确相等在动态工作区必脆断；减少仍能抓装配吞调用点）。
  - `test_rt_arch_sync.py` 的同类计数从一开始就用同权+防减少规则并覆盖 4 个拆分模块域。
  - 测试 harness 修正：bak 别名模块加载时注入 R5-R7 已回填名字（`_sync_marks→table_marks` 的旧路径需要它们；真实 `import mahjong.live_server` 由尾部 import 链自然满足）。

### 判据与审计（SOP-1，r8_audit.py + 模块级存在性核查）
- 7 个函数全部零模块全局写、零 `global` 声明、零模块级可变对象变异 → **无一因写全局被排除**。
  `_ensure_table_memory` 管理的“每会话状态”全部挂 record.table_memory/live_* 属性（搬运前后同一对象）；
  `_pop_pending_origin` 的 pop 变异发生在**传入的 pending 列表**上，原语义如此。
- 默认参数全部是字面量（None/''/0.0）——无 def 期名字求值；`-> _LS.TableMemory` 是**返回值注解**，
  两种 import 顺序下求值点都在 live_server 完成之后（实测双向过）。
- 外部自由名（全部经 `_LS.` 调用期解析，且核查确为 live_server 模块级 TOP 名字）：
  TableMemory / contextlib / os / math / meld_zone_of_box / get_tile_spec / save_recognition_rows /
  lookup_track_fix / env_flag_live / env_release_hits / _row_box_current / _video_size_cached /
  _record_runtime_config / _history_preload_enabled / _live_tracking_enabled / _live_turn_recovery_enabled /
  _refresh_moved_enabled / _strong_refresh_enabled / UNKNOWN_ZONE / PENDING_ORIGIN_TTL + 同簇
  _sync_auto_from_memory + R7 名 table_marks。
- **装配保险新招**：写文件前对 live_sync 全 AST 做“未解析名静态扫描”（每个函数体 Name-Load 必须可由
  本模块定义/内建/局部/`_LS.` 承载）——当场抓到 `table_marks`（AST 里不可见的回填名）与 `Mapping`
  （typing 漏 import）两个真实漏网，避免了运行期 NameError。
- 引用面：tests 8 个文件顶层 from-import / live_routes 3 处 `_LS.` / 均回填后同对象可解析。

### 等价性证据
- `test_ast_bodies_identical_vs_bak`：7 个函数体（含 docstring 与体内嵌套函数）与 `live_server.py.bak_r8`
  AST unparse 逐字一致（`_LS.` 归一后）。
- `test_identity_and_constants`：`live_server.X is live_sync.X` 7/7 True；PENDING_ORIGIN_TTL/UNKNOWN_ZONE 与 bak 逐值相等。
- `test_import_order_subprocess`：子进程 LS→SY、SY→LS 双向顺序均过。
- `test_ensure_table_memory_parity`：fake TableMemory 捕获 25+ 构造参数（scalar 全等、callable 集合一致、
  meld_zone_lookup 探针同值）、缓存复用（第二次不重建）、record.live_* 落位两侧一致。
- `test_sync_marks_and_auto_parity`：sync_ret×raises 4 组合，marks 元组/sync_marks 调用序/auto_result 终态一致。
- `test_sync_track_events_parity`：13 行轨迹矩阵覆盖全部 skip 分支与两条成功绑定（save_recognition_rows 注入序列
  [41][42] 与 save_failed 路径），返回 bound 数、写库调用序、memory.bind_event 记录、saved_keys 变异、
  diag 记账、tracked 就地变异（event_id/event_frozen/event_tile/event_zone）全一致。
- `test_record_diag_frame_parity`：无 recorder 零开销路径 + recorder 桩（log_frame 参数与返回值一致）。
- `test_tail_and_pending_parity`：_dense_frames_tail 8 组（空/单帧/0.45 等号边界/断链/坏时间戳/非 list/None）+
  _pop_pending_origin 6 组（TTL/距离/缺键/坏 box/None/连续 pop 与剩长）。
- 例行：fast 网格 LS↔LH 0 差异；过滤链位序校验 OK。

### 验证结果
- 守卫 9 passed；适配后的 R7 correct 守卫 7 passed（两文件合计 16 passed）；
- 全量两轮：第一轮 1343+1（仅上述 R7 计数断言受 R8 搬运的合法影响，修复后）→ 最终 **1344 passed, 0 failed**（≥1322 基线，全绿；未改任何他人测试）。

### 回退方法
删除（移出）`mahjong/live_sync.py` 与 `tests/test_rt_arch_sync.py`，还原 `tests/test_rt_arch_correct.py::test_call_sites_counts_unchanged` 为单文件相等版本，把 `outputs/handoff_1226/RT_arch/live_server.py.bak_r8` 复制回 `mahjong/live_server.py` 即整步还原。勿用 git checkout（工作区含他人未提交改动；队友若再改 live_server，只还原本簇相关段落）。

### 下一步候选（需确认）
A) **`_auto_worker._run` 分阶段专项**（先出计划再动：候选段=_origin 挂账回填 / 手牌锁定 / 副露接棒 / summary 组装，每段独立 AST 对拍 + 双 record 状态快照对拍）；
B) 消除六模块 `_LS` 惰性环（常量+env 助手下沉 live_helpers）；
C) LiveHandler 响应组装方法簇。
"""

p = Path("D:/AI-Projects/mahjong_ai_v1/docs/解耦重构执行日志_20261226.md")
t = p.read_text(encoding="utf-8-sig")
assert "步骤十 R8" not in t
p.write_text(t.rstrip() + entry, encoding="utf-8")
print("log ok")
