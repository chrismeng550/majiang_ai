# -*- coding: utf-8 -*-
from pathlib import Path

entry = """

## 8. 步骤七 R5：抽出 `mahjong/live_origin.py`（手来向估计/归属侧别纯函数簇，RT_arch，2026-12-26）

### 改了什么
- 新增 `mahjong/live_origin.py`（470 行）：live_server 的 13 个模块级 origin 函数**逐字**搬入——
  `_origin_hint_usable / _origin_v2_enabled / _origin_calib_enabled / _side_from_origin_vector /
  _origin_moving_skin_blobs / _origin_pick_samples / _origin_skin_blobs / _estimate_origin_enhanced /
  _origin_calib_conf / _origin_window_frames / _origin_blob_side_prior / _origin_predict_window /
  _estimate_origin_calibrated`；Step 5A-R2 校准层分区注释随块搬迁（不留孤儿注释）。
- `mahjong/live_server.py` 3332→2961 行：13 个 def 原位置各留一行指针注释；**尾部** `from . import live_origin as _live_origin`；
  13 个原名由 live_origin 模块尾 `_LS.<name> = <name>` 回填进 live_server globals（等效 re-export，调用点零改动）。
- 未搬（保持原状，本簇相邻但不符合“纯函数”判据）：`_is_new_discard_row`/`_has_new_discard_track`/`_dense_frames_tail`/`_pop_pending_origin`（操作传入可变容器、属追拍挂账链路，任务清单外）；`_ORIGIN_SIDE_TO_PLAYER` 等 10 个常量留在 live_server（函数体经 `_LS.` 运行时取）。
- 新增 `tests/test_rt_arch_origin.py`（6 用例）。

### 判据与审计（SOP-1，r5_audit.py）
- 13 个函数全部：零全局写、零 `global` 声明、零模块级可变对象就地变异（无缓存 dict/list 被写）→ 全部符合“输入 frames/参数 → 输出结果”的搬移判据，**无一因写全局被排除**。
- 自由名清单：`_env_flag`、`skin_mask`、`math`、7 个 ORIGIN_* 常量、同簇互引 → 函数体内统一 tokenize 坐标级 `_LS.<name>` 运行时解析（字符串/注释/def 名/属性位不触碰，与 R3/R4 同规范）；默认参数（仅 `ORIGIN_MIN_AREA_FRAC` 两处）保持 def 期求值绑定，与搬运前同一常量同一时机。

### 装配顺序的技术必然（为何不是任务模板的“顶部 from-import re-export”）
- 冲突点：①本簇两个函数默认参数要在 live_origin 模块期读 live_server 常量；②先 import live_origin 时其 line 26 触发 live_server 执行到尾部，此时 live_origin 函数尚未定义——若 live_server 顶层/尾部按名 `from .live_origin import (...)` 必然 AttributeError/ImportError（首版装配实测爆炸）。
- 解法：live_server 尾部只 `from . import live_origin as _live_origin`（模块对象，无属性获取）；live_origin 执行完毕前把 13 个函数对象 setattr 回 live_server.__dict__ —— 写入槽位与搬运前完全相同（LOAD_GLOBAL/monkeypatch 语义不变），且两种 import 顺序、默认参数求值全部成立。live_origin 顶部注释完整记录该约束。

### 等价性证据
- `test_ast_bodies_identical_vs_bak`：13 个函数体（含 docstring）与 `live_server.py.bak_r5` AST unparse 逐字一致（`_LS.` 归一后）。
- `test_identity_and_defaults`：`live_server.X is live_origin.X` 13/13 True；两个默认参数 == live_server.ORIGIN_MIN_AREA_FRAC；10 个阈值常量与 bak 逐值相等（本步未动任何默认值/阈值）。
- `test_import_order_subprocess`：真实子进程分别按 LS→LO、LO→LS 两种顺序 import，身份断言均 True。
- `test_parity_fixed_inputs`：49 组固定输入（空 frames/单帧/零向量/四象限/阈值边界/nan/字符串数值/None/畸形 dict/空 blob/非法类型）新旧双模块逐条对拍（返回值含嵌套 dict 相等、异常比类型），13 函数全覆盖。
- `test_env_switch_patch_transparent`：monkeypatch `live_server._env_flag` 后 `LS._origin_v2_enabled/_origin_calib_enabled` 跟随（运行时解析证明）。
- `test_call_sites_counts_unchanged`：AST 统计“被搬 def 之外”对 13 个名字的 Load 计数与改前完全一致（调用点零改动证明）。
- 例行：fast 网格 LS↔LH 0 差异；过滤链位序校验 OK；`_auto_worker`/`_run` 未触碰。

### 验证结果
- 守卫 6 passed；全量第一轮 1274 passed, 1 failed（`test_saved_mode::test_auto_worker_hybrid_keeps_running_and_resumes_realtime`，真驱动 _auto_worker 线程的时序敏感用例）；按 SOP 单独重跑 passed、整文件 12/12 passed、全量第二轮 **1275 passed, 0 failed** → 判定为高负载偶发，与本步无关（未改任何既有测试）。

### 回退方法
删除（移出）`mahjong/live_origin.py` 与 `tests/test_rt_arch_origin.py`，把 `outputs/handoff_1226/RT_arch/live_server.py.bak_r5` 复制回 `mahjong/live_server.py` 即整步还原。勿用 git checkout（工作区含他人未提交改动）。

### 下一步候选（需确认）
A) `live_saved.py`：保存/回放模式函数簇（_saved_*）继续外拆；
B) 消除 live_routes/live_worker/live_origin 的 `_LS` 惰性环（共享常量与 _env_flag 下沉 live_helpers，一次性解耦）。
"""

p = Path("D:/AI-Projects/mahjong_ai_v1/docs/解耦重构执行日志_20261226.md")
t = p.read_text(encoding="utf-8-sig")
assert "步骤七 R5" not in t
p.write_text(t.rstrip() + entry, encoding="utf-8")
print("log ok")
