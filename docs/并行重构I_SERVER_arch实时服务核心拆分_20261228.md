# 并行重构 I（SERVER_arch）：`live_server.py` 守卫红线内等价拆分（2026-12-28）

> 原则：**只搬守卫允许移动的辅助函数，不碰任何被 AST/字符串守卫钉死的核心函数体**。`live_server.py` 2364 → 2156 行，拆出 2 个单一职责模块；所有既有导入路径、符号身份与 monkeypatch 透明性不变。

## 1. 为什么拆得比前几批保守（守卫红线）

`live_server.py` 是全场守卫最密的文件，以下部分被现有测试逐字钉死，**本轮一字未动**：
- `_auto_worker`（907 行）：`test_rt_arch_worker.py` 要求保留 `while` 循环、嵌套 `_store`/`_analyze` 薄 shim、精确字符串 `live_worker._fast_decision(...)` / `live_worker._pick_target_and_run_t(...)`、`def _run(frame: Any, t: float, rules: Any, fast: bool, roi: bool = True)` 签名、`"fast = _compute_fast("` 不得出现；`test_no_hand_time_travel.py` 要求 `record.auto_history.clear()` 与 `_back_seek` 在原函数体内；`test_strict_causal_river.py` 检查 `_env_flag("MAHJONG_HAND_DISCARD_LABEL_HINT", "0")` 在源码中。
- `_make_handler`（475 行）：`test_rt_arch_routes.py` 要求 `do_GET`/`do_POST` 为薄分派；`test_no_hand_time_travel.py` 要求 `_glasses_payload` 的 `pick_hand_history_best(history, min(float(t), res_t))` 与 `auto = dict(res)` 直接留在 `live_server.py` 源码中。
- `LiveServer`（266 行）、单例状态 `_server_lock`/`_server_instance`、以及 `live_origin`/`live_saved`/`live_correct`/`live_sync` 的尾部回填约定全部保持原位。

因此本轮只拆**自包含、无守卫锁死**的 helper 组，保证「测试全部没问题」而不削弱任何守卫。

## 2. 拆分结果

| 项 | 拆分前 | 拆分后 |
|---|---:|---:|
| `mahjong/live_server.py` | **2364 行** | **2156 行**（保留全部守卫核心 + 视觉预热可变全局 + re-export） |
| 子模块 | — | 2 个文件，共 **257 行** |

| 模块 | 行数 | 职责 | 承载符号 |
|---|---:|---|---|
| `mahjong/live_mjpeg.py` | 129 | MJPEG 推流、OpenCV 延迟加载、视频尺寸缓存 | `cv2`, `_require_cv2`, `_iter_mjpeg`, `_VIDEO_SIZE_CACHE`, `_VIDEO_SIZE_LOCK`, `_video_size_cached` |
| `mahjong/live_server_flags.py` | 128 | 实时服务本地开关/判定辅助 | `_fast_bucket_fix_enabled`, `_live_turn_recovery_enabled`, `_live_tracking_enabled`, `_lock_recheck_budget`, `_row_box_current`, `_refresh_moved_enabled`, `_strong_refresh_enabled`, `_tentative_min_conf`, `_env_flag`, `_history_preload_enabled`, `_owner_enabled_default`, `_play_dense_enabled`, `_is_new_discard_row`, `_has_new_discard_track`, `_ov_flag_tail` |

## 3. 依赖方向与 monkeypatch 透明性

```
live_mjpeg.py（仅标准库 + .video.video_info）       ← live_server.py（re-export）
live_server_flags.py（from . import live_server as _LS）← live_server.py（re-export）
```

- 两个子模块顶层都没有 `from .live_server import <value>`，不制造循环 import。
- `live_server_flags.py` 内部 3 处改为 `_LS.env_flag(...)` / `_LS._env_flag(...)` 运行时解析（与 `live_origin`/`live_worker` 等既有 RT_arch 模块完全一致的约定），确保测试对 `LS._env_flag` / `LS.env_flag` 的 monkeypatch 仍然生效。除这 3 处解析形态外，所有搬出函数归一化 AST 与拆前逐字一致。
- **可变全局状态不拆**：`_vision_warmup_lock` / `_vision_warmup_started` / `_ensure_vision_warmup` 曾尝试随 `live_mjpeg.py` 搬出，但全量回归的符号身份守卫抓到 `_ensure_vision_warmup` 会把 `live_mjpeg._vision_warmup_started` 置 `True`，而门面 `live_server._vision_warmup_started` 仍停在导入时的 `False`——属于「可变全局 re-export 值分歧」。已把这 3 个符号原样移回 `live_server.py`，从根上避免双份状态。

## 4. 等价性守卫与回归结果

新增 `tests/test_server_arch_guards.py`（5 项）：
1. `_auto_worker`、`_make_handler`、`LiveServer`、`ApiError` 归一化 AST 与拆前提交 `01beb4a912049ce15b4aada227742c7432bff83f` **逐字一致**（0 改动）。
2. 拆前全部顶层符号逐一在门面存在且身份 `is` 一致；24 个搬出符号归属新模块正确。
3. 全部搬出函数归一化 AST 与拆前逐字一致（仅 3 处 `_LS.` 运行时解析归一）。
4. 新子模块无 `from .live_server import` 值导入。
5. 冒烟：`LS._iter_mjpeg is live_mjpeg._iter_mjpeg`、`LS._env_flag is live_server_flags._env_flag`、默认开关值不变。

回归测试：

```bash
.venv/Scripts/python.exe -X utf8 -m pytest -q \
  tests/test_server_arch_guards.py \
  tests/test_rt_arch_worker.py tests/test_rt_arch_routes.py \
  tests/test_rt_arch_sync.py tests/test_rt_arch_correct.py \
  tests/test_rt_arch_saved.py tests/test_rt_arch_origin.py \
  tests/test_no_hand_time_travel.py tests/test_strict_causal_river.py \
  tests/test_dead_slot_default_off.py
# 58 passed（5 新守卫 + 53 存量守卫）
```

## 5. 后续定位/扩展速查

| 需求 | 去改哪个文件 |
|---|---|
| MJPEG 推流节奏、跳帧、OpenCV 加载、视觉预热、视频尺寸缓存 | `mahjong/live_mjpeg.py` |
| 实时服务本地开关/判定辅助（lock_recheck / row_box / owner / history_preload 等） | `mahjong/live_server_flags.py` |
| 自动识别主循环 `_auto_worker`（含 `_run` 闭包与 `_store`/`_analyze`） | `mahjong/live_server.py`（守卫锁死核心，保持原位） |
| HTTP Handler 与 `_glasses_payload` | `mahjong/live_server.py`（守卫锁死核心，保持原位） |
| 路由分派表与处理器 | `mahjong/live_routes_*.py`（第二批已拆） |

> 若未来要进一步缩小 `_auto_worker` / `_make_handler`，必须先为 `_run` 闭包和 `_glasses_payload` 建立逐帧状态快照等价测试，再在**不削弱任何现有守卫**的前提下分阶段推进；本轮在「测试全部没问题」前提下只做已证安全的部分。
