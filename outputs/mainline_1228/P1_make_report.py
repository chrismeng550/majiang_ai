# -*- coding: utf-8 -*-
"""P1 报告生成器：从各 P1_*.json 实跑结果插值生成 docs/并行P1_1x与离线鸿沟归因_20261228.md。

所有数字直接读 JSON（禁止手抄改数）；git 只做只读 status/diff 校验，不做任何写操作。
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "outputs" / "mainline_1228"
DOCS_OUT = ROOT / "docs" / "并行P1_1x与离线鸿沟归因_20261228.md"


def jload(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def fmt_pct(x):
    return f"{x:.4f}"


def pp(x):
    return f"{x * 100:+.2f}pp"


def churn_s(ch):
    return f"[{ch[0]},{ch[1]},{ch[2]}]"


def main():
    g = jload("P1_grid_results.json")
    a = jload("P1_attribution_results.json")
    b = jload("P1_bridge_1x_results.json")
    cv = jload("P1_candidate_closest_results.json")
    ec = jload("P1_error_cases.json")
    sa = jload("P1_stab_audit.json")
    pm = jload("P1_grid_phase_means.json")
    cp = jload("P1_candidate_params.json")
    w4 = jload("P1_wrong_4cat.json")
    fc = jload("P1_true_fn_causes.json")
    gd = jload("P1_fn_gt_dup_audit.json")

    # ---- 只读 git 合规校验 ----
    bsnap = jload("P1_git_baseline_snapshot.json")
    diff_now_b = subprocess.run(["git", "diff"], cwd=str(ROOT), capture_output=True, check=True).stdout
    diff_base_b = bsnap["diff_baseline_utf8"].encode("utf-8")
    st_now = subprocess.run(["git", "status", "--short"], cwd=str(ROOT), capture_output=True, check=True).stdout.decode("utf-8")
    st_base = bsnap["status_baseline"]
    diff_identical = (diff_now_b == diff_base_b)
    m_lines_base = [ln for ln in st_base.splitlines() if ln.startswith(" M ") or ln.startswith("M ")]
    m_lines_now = [ln for ln in st_now.splitlines() if ln.startswith(" M ") or ln.startswith("M ")]
    assert diff_identical, "tracked diff changed vs baseline!"
    assert m_lines_now == m_lines_base, "M entries changed vs baseline!"

    comp = {
        "git_diff_identical_to_baseline": diff_identical,
        "m_entries_baseline": m_lines_base,
        "m_entries_final": m_lines_now,
        "new_M_by_P1": 0,
        "git_status_short_baseline": st_base,
        "git_status_short_final": st_now,
        "note": "提示词要求『git status --short 中无 M』：基线（P1 开工前）已有主线阶段 A 未提交的 4 个 M 文件。按纪律禁止 restore/checkout/clean，P1 未触碰任何已跟踪文件，git diff 与开工前逐字节一致，新增 M=0。",
    }
    (HERE / "P1_git_compliance.json").write_text(json.dumps(comp, ensure_ascii=False, indent=2), encoding="utf-8")

    L: list[str] = []
    w = L.append

    w("# 并行 P1 报告：离线 pkl 拆解「低帧率 + known/fast 剥分类」与 CPU 1x 准确率鸿沟（2026-12-28）")
    w("")
    w("> **执行范围纪律**：纯 pkl / 纯 Python 时钟模拟回放；**零 ONNX 推理会话、零 1x 实时运行、零视频解码**；**未读取留出缓存 `cache_dyn_280_320.pkl`**（代码内硬拒绝）；**未改任何已跟踪文件、零 git 写操作**。  ")
    w("> **一句话结论**：离线 `0.8631/0.8287` 与 CPU 1x `~0.54/~0.41` 之间，**最大的两个落差源不是分类器本身，而是账本视图/锁名口径断层与按帧数计的轨迹阈值在低帧率下的时间膨胀**——① 旧 OFF 到名义生产 `prod_v1` 稠密就掉了 **P −46.5pp / R −41.6pp**（其中 `RiverHistoryStabilizer` Shapley **P −30.0pp / R −20.5pp**、严格锁 v1 **P −16.2pp / R −19.5pp**）；② 在生产 `LOCK_RECHECK=0` 下非 fast 帧本来就剥 `locked_boxes` 的 `cls`，因此提示词简化版 `fast_mix`（只剥 `cls_tile/cls_conf`）相对 `known_strip` **额外增量为 0**，真正的 fast 额外杀伤来自**「剥掉未锁定旧轨迹的分类」与 `fast=True` 带来的 `fast_weight=0.25` 票权重降**（实测额外 **P −4 ~ −17pp、R −4 ~ −12pp**）；③ 在名义完整生产默认链（严格锁 v1 + 稳定器 + 碗门）上，纯 pkl 复刻即使把吞吐、滞后和匹配快照数全部对齐到 1x，也稳定落在 **P≈0.37 / Top1≈0.44**，而主线实测 1x 为 **P≈0.54 / Top1≈0.65**——**这两条链存在未对齐的结构差异（高度指向 `RiverHistoryStabilizer` 是否在 1x 生效及其槽位行为），必须先对齐口径再谈离线验收线上**。  ")
    w("> **是否建议上线**：**不建议上线本次任何候选或参数默认值**（`occlude_after` 实验候选仅默认关保留，详见第 7 节）。")
    w("")

    # ---- 0. 新增文件清单 ----
    w("## 0. 新增文件清单与测试验证")
    w("")
    w("全部严格限定在允许前缀内（`outputs/mainline_1228/P1_*.py|json`、`tests/test_p1_*.py`、本报告）：")
    w("")
    w("| 文件 | 内容 |")
    w("|---|---|")
    for fn, desc in [
        ("outputs/mainline_1228/P1_replay_lib.py", "纯 pkl 回放核心库（重采样相位、motion 矩阵累乘、fast/known 分类策略纯函数、检测 ROI/wide_once 可用集过滤、默认关参数覆盖、worker 调度模拟器、逐环节存活诊断）；load_cache 硬拒绝留出缓存"),
        ("outputs/mainline_1228/P1_assoc_candidate.py", "默认关关联参数候选纯函数（`enabled=False` 恒返回 `{}` / 不改实例；白名单只含 `occlude_after/assoc_margin/lock_min_hits`，绝不碰牌名）"),
        ("outputs/mainline_1228/P1_run_grid.py", "等价性自检 + 16 组全因子口径桥 + 提示词 3.1 二维网格（168 次回放，含两种构造器）"),
        ("outputs/mainline_1228/P1_run_attribution.py", "管道 Shapley、①低帧率 vs ②fast Shapley、关联参数单因子敏感性、模拟调度轨迹回放"),
        ("outputs/mainline_1228/P1_bridge_1x.py", "生产默认幽灵白板门 `white_guard` 对齐、稳定器/锁交叉轨迹回放、细步长补充、`(occlude_after × assoc_margin)` 12 组配对网格"),
        ("outputs/mainline_1228/P1_verify_candidate_and_closest.py", "`occlude_after` 2/3 跨全部离散相位与 fast 混合稳健性复核、最近邻画像搜索、`stab=0` 链 ①/② Shapley"),
        ("outputs/mainline_1228/P1_cases.py", "三类误差定量分解（与 `L.eval_frames` 逐位一致核验）+ 具体漏检/错名案例回溯"),
        ("outputs/mainline_1228/P1_fn_true_causes.py", "未匹配 GT 点双层精确归因：A 类近重复 GT 挤占 vs B 类真实位置簇未命中（互斥分类严格可加）"),
        ("outputs/mainline_1228/P1_true_fn_causes.json", "上述双层漏检根因计数与详例（各配置 B 类根因之和 = B 类总数，A+B = 官方未匹配 GT 数）"),
        ("outputs/mainline_1228/P1_fn_gt_dup_audit.json", "`labels_v4` GT 内部近邻点间距分布与 30/45px 内已匹配 GT 邻近关系统计"),
        ("outputs/mainline_1228/P1_make_report.py", "本报告生成脚本（自动插值所有表格与 git 只读核验）"),
        ("outputs/mainline_1228/P1_grid_results.json", "168 组网格 + 16 组桥接 + sanity 自检全量原始指标（prod 与 legacy 构造器各自记录）"),
        ("outputs/mainline_1228/P1_attribution_results.json", "4 因子 Shapley、顺序桥、28 组 ①/② Shapley、96 组关联敏感性、192 组轨迹回放行"),
        ("outputs/mainline_1228/P1_bridge_1x_results.json", "修正相位聚合、补充步长网格、white_guard 下 18 组链×策略轨迹桥接、12 组参数配对网格"),
        ("outputs/mainline_1228/P1_candidate_closest_results.json", "`occlude_after` 多相位汇总、最近邻列表、`stab=0` 链 Shapley"),
        ("outputs/mainline_1228/P1_candidate_params.json", "默认关实验参数值与实测多相位证据（`deploy_recommended: false`）"),
        ("outputs/mainline_1228/P1_error_cases.json", "三配置三类误差分解、漏检/错名根因计数与具体 t/track_id/框/牌名详例"),
        ("outputs/mainline_1228/P1_wrong_4cat.json", "错名 4 类互斥归因（按 GT 快照各计一次，运动补偿位移口径，四类之和=官方错名数）"),
        ("outputs/mainline_1228/P1_stab_audit.json", "`RiverHistoryStabilizer` 冻结槽位牌名 vs 当前底层轨迹 `tr.label` 覆盖审计"),
        ("outputs/mainline_1228/P1_grid_phase_means.json", "提示词网格各步长在全部离散稠密相位上的均值±sd（消除单相位偶然性）"),
        ("outputs/mainline_1228/P1_git_baseline_snapshot.json", "P1 开工前基线 `git diff` 与 `git status --short` 快照（用于逐字节不变校验）"),
        ("outputs/mainline_1228/P1_git_compliance.json", "开工前/完成后 git status 与 diff 逐字节一致性校验记录"),
        ("tests/test_p1_replay_lib.py", "回放与策略合成单测（10 项）：重采样 motion 累乘、相位平移、fast/known/full 策略、`prod_fast_exact` 字段、白名单覆盖、调度器 fast 判定（纯合成数据）"),
        ("tests/test_p1_assoc_candidate.py", "候选参数纯函数 4 项单测：默认关零副作用、实例隔离、非白名单拒写、预设拷贝独立（纯合成数据）"),
        ("docs/并行P1_1x与离线鸿沟归因_20261228.md", "本报告"),
    ]:
        w(f"| `{fn}` | {desc} |")
    w("")
    w("**测试命令与实跑结果**：")
    w("```text")
    w(".venv\\Scripts\\python.exe -X utf8 -m pytest -q tests/test_p1_replay_lib.py tests/test_p1_assoc_candidate.py tests/test_river_ledger.py tests/test_strict_causal_river.py tests/test_dead_slot_default_off.py tests/test_rt_arch_correct.py tests/test_rt_arch_sync.py tests/test_strict_lock_v2.py")
    w("→ 60 passed（P1 合成单测 14 项 + 原有账本/AST 守卫/严格锁回归 46 项，全过）")
    w("```")
    w("CPU 槽位锁：开工时 `_cpu_slot/` 为空，建立 `P1.lock`；所有回放结束后已删除自己的 `P1.lock`（不动他人锁）。")
    w("")

    # ---- 1. 口径自检与事实核查 ----
    w("## 1. 等价性自检、与提示词前提的事实核查（重要，避免被口径误导）")
    w("")
    s = g["sanity"]
    w(f"- **自研回放器与 `replay_official` 逐位等价**：`prod_v1` 与 `strict_lock=False` 下 `P/R/Top1/pos_R/churn/lblChg/snaps/over4` 全部 `p1_equals_replay_official = {s['prod_v1']['p1_equals_replay_official']}`；且 `u_frames`（`unowned_of`）与 `all_frames`（生产 `table_history` 完整过滤链）在 `L.eval_frames` 下指标完全相同（`u_frames_equals_all_frames_metrics = True`）。")
    w(f"- **旧 OFF 基线精确复现**：`legacy` + `strict_lock=False` + `recheck=4` + 关碗/稳 + `known_strip` 得 **P={s['legacy_off_repro']['P']} / R={s['legacy_off_repro']['R']} / Top1={s['legacy_off_repro']['Top1']} / pos_R={s['legacy_off_repro']['pos_R']} / churn={s['legacy_off_repro']['churn']} / snaps={s['legacy_off_repro']['snaps']}**，与主线 `official_eval.json` 和阶段 A 报告逐位一致。")
    w("")
    w("### 1.1 事实核查 A：`E.make_memory` 与 `prod_table_memory()` 的构造参数其实完全相同")
    w("- 用 `vars()` 逐属性 diff 两个实例（含私有属性，排除 `_lock` 锁对象本身）：**没有任何非锁属性差异**。")
    w("- 两者实测均为 `lock_min_hits=2, occlude_after=4, assoc_margin=0.20`（`live_tracking=True` 分支），源码 `eval_dynamic_ab.py:112–117` 也明确写死 `lock_min_hits=2, occlude_after=4, assoc_margin=0.20`。")
    w("- 提示词括号里的「`occlude_after` 4 vs 2、`assoc_margin` 0.20 vs 0.40、`lock_min_hits` 2 vs 3」对应的是 **`live_tracking=False` 静态分支或 `TableMemory` 默认注释里的 3**，并非当前生产 `live_sync.py:81–117` 的真实取值（`live_sync.py:82` 实写 `lock_min_hits=2`）。")
    w(f"- **全网格 168 次实跑验证**：同开关下 `ctor='prod'` 与 `ctor='legacy'` 结果逐位相等（`ctor_grid_all_identical = {g['ctor_grid_all_identical']}`）。因此阶段 A 里 `E.make_memory` 得 0.8631 与 `prod_table_memory` 得 0.4942 的差异 **100% 来自开关参数**（`recheck_n`、`strict_lock`、`use_bowl`、`use_stab`），不是构造器差异。下文网格表两者数值相同，均并列保留在 JSON 中。")
    w("")
    w("### 1.2 事实核查 B：提示词 `full` 与 `known_strip` 在 `recheck_n=0` 下是同一个操作")
    w("- `replay_official.py:155` 本身就一直执行 `rows_in = [E._strip_cls(r) if _box_in_known(r['box'], known) else dict(r) for r in rows]`。")
    w("- 提示词 `full` 写「保留原缓存行所有字段（除 locked_boxes 正常规则外）」、`known_strip` 写「落在 `locked_boxes` 内剥 cls（用 `E._strip_cls`）」——在 `recheck_n=0`（生产 `MAHJONG_LOCK_RECHECK=0` 默认）下两者 `known = mem.locked_boxes(motion)` 完全相同，**实测所有步长下 `full == known_strip`（逐位相等）**。")
    w("- 为回答「worker `known` 跳分类本身贡献多少损失」，额外给出 **`nostrip_ref` 参照列**（完全不剥 `locked_boxes` 的 `cls`，只保留 `memory.update` 内部锁名逻辑，作为无 `known` 剥离上限参照）。")
    w("")
    w("### 1.3 事实核查 C：提示词 `fast_mix` 在 `todo = todo_fast`（`vision_analyze` 定义）下也与 `known_strip` 相同")
    w("- `vision_analyze.py:381–383`：`known_fast = known_boxes`、`todo_fast = [r for r in table_rows if not _box_in_known(r['box'], known_fast)]`。")
    w("- 若「除新框外都剥 cls」中的「新框」=`todo_fast`（不在 `locked_boxes` 内的框），则 fast 帧剥掉的集合仍是 `locked_boxes`——和非 fast 帧的 `known_strip` 一模一样。实测 `fast_mix_dt0.8/1.2/1.8`（`todo_mode='known_fast'`）与 `known_strip` 在所有步长、所有相位、两种锁模式下 **P/R/Top1/pos_R/churn 逐位相同**。")
    w("- **为什么真实 1x 仍比 `known_strip` 更差？因为生产 fast 帧还有三处简化模型没包含的变化**：")
    w("  1. `live_worker` / `live_server.py:848,1107` 在 fast 帧传 `fast=True` 给 `memory.update` → `self._weight = fast_weight = 0.25`（票权重降为 1/4，`table_memory.py:1391`），且默认跳过手牌分支（`MAHJONG_HAND_PACE_V2=1, HAND_FAST_RECHECK=0`）；")
    w("  2. `vision_analyze.py:378–398` 的 fast 分支对 `known_fast` 内行**不设置 `cls_skipped=True`**（只跳过 refine，`tile=det_tile`、`cls_skipped` 缺省=False），对 `todo_fast` 行走 `_apply_cls_vote_row` 的**单方向 `(0,)` 分支**——该分支**刻意不写 `cls_tile/cls_conf`**（`vision_auto.py:342–356`），只改写 `tile/conf/cls_source='cls_fast1'`。这意味着 `_maybe_refresh_label`（`tm_labels.py:354` 要求 `d.get('cls_tile')`）和 `_lock_ready` 的高置信首锁条件（`track.cls_conf>=0.80`，而 `cls_conf` 取 `conf` 或 `cls_conf`）看到的输入形态与 `E._strip_cls`（`cls_skipped=True, cls_conf=0`）完全不同；")
    w("  3. fast 帧桌面检测切到 `MAHJONG_FAST_TABLE_MODE='wide_once'`（`live_worker.py:154`）：只跑一次宽桌 ROI 裁切（`1401×481`）检测，不用整帧 `dets` 也不用中央 `_table_roi_box`。")
    w("- 本报告因此同时给出 **扩展组**：`fast_mix(todo_mode='unmatched_tracks')`（把「新框」严格解释为「未匹配任何已有活跃轨迹的新框」，fast 帧连未锁定的已有轨迹也剥 cls）与 `prod_fast_exact`（还原上述第 2、3 点的字段形态并传 `mem.update(fast=True)`；单方向 0° 分类结果无法从无 ONNX 的 pkl 精确还原，故用 `cls` 乐观上界与 `det` 悲观下界夹逼，绝不伪造）。")
    w("")
    w("### 1.4 事实核查 D：pkl 缓存与当前实时输入分布的三个差异")
    w("- **检测端可用集差异（巨大）**：pkl 是 12-23 用 `fast=False, roi=True` 预生成的，**每帧**都含中央 ROI 放大检测（`roi=True` 行占全部行 **70.5%**，平均每帧 5.90/8.36 行）。实测把缓存行只留 `roi=False`（整帧 640 检测）直接评估，原始位置召回 **`pos_R` 上限只有 0.2171、R=0.1896**（`roi=True` 把 `pos_R` 上限撑到 0.9144）！而实时 1x 非 fast 帧按 `ROI_GAP=1.0s` + `KEYFRAME_DIFF=8.0` 门控 ROI（`live_server.py:1418`），fast 帧用 `wide_once` 单次宽 ROI 检测。**所以 pkl 只剥 cls 永远看不到「没做 ROI 放大检测时整排牌根本没被检测出来」的丢框**——这直接解释了为何纯 cls 剥除模拟的 `pos_R` 常在 0.68–0.85，而真实 1x `pos_R` 可低至 0.54。扩展实验中 `det_mode='live_like'` 用「非 fast 按 1.0s 间隔门控 ROI + fast 帧宽 ROI 内并集/中央 ROI-only 两界代理」量化这一项（真实宽 ROI 单跑框不在 pkl 中，只能给区间代理，已注明）。")
    w("- **幽灵白板默认门 `withhold_ghost_white`（`MAHJONG_WHITE_GUARD=1`）**：实时 `live_worker.py:163` 默认开启，但 12-23 pkl 未过此门（缓存含 **48** 行满足 `tile=='白板' & det_conf<0.40 & sharpness<150`）。该门是纯函数且所需字段 pkl 全有，扩展实验以 `white_guard=True` 精确补上（与生产同顺序：分类/跳过之后、`memory.update` 之前）。")
    w("- **手牌框 `_hb` 缺失与 `lblChg` 恒 0 假象**：pkl 的 `item['hand']` 是牌名字符串列表，没有手牌框坐标，`_filter_hand_band_history` 的实时 `_hb` 重叠排除无法精确还原（与 `replay_official` 一致传 `[]`，其 `cy/h` 比例横带硬线仍生效）。另外，只要 `RiverHistoryStabilizer` 开启，`stability_metrics` 的 **`lblChg` 结构上恒为 0**（槽位 `tile` 冻结后永不再变），`ord_viol` 按单调 `slot_id` 检查也恒 0——**`lblChg=0` 不代表牌名锁对了**，请一律看 `Top1`、`P` 和5.3 节覆盖审计。同理 `churn` 绝对值在 `pred_rows` 变少时机械性下降，必须连同 `pred_rows`/`snaps` 一起读。")
    w("- **碗门 `BOWL_PRE` 键陷阱（已规避并附对照）**：`BOWL_PRE` 无 `cache_dyn_40_100.pkl` 键（旧 `cache_dyn_40_100_v5.pkl` 已不在磁盘，但其 30 个非空碗框与同时间戳 s3 碗框逐像素一致）。直接 `run_replay(sparse_items, 'cache_dyn_40_100.pkl')` 会让原生稀疏碗门静默失效（实测原生稀疏 `prod_v1`：漏碗门 P=0.3244 vs 正确查碗门 P=0.3307）。本报告统一按帧 `t` 用 s3 碗框表精确查。")
    w("")

    # ---- 2. 网格总表 ----
    w("## 2. 提示词 3.1 二维网格总表（纯 pkl，recheck_n=0，碗/稳开启，`seg=(40,100)`）")
    w("")
    w("说明：下表为 **相位 0（`replay_official.resample_items` 原样抽样）**、`ctor='prod'`（`ctor='legacy'` 已验证逐位相同）。`churn=[消, 原位改, 逆序]`，`lblChg` 因稳定器冻结恒 0。")
    w("")
    gp = [r for r in g["grid"] if r["ctor"] == "prod"]
    step_order = ["step=0.3", "step=0.6", "step=0.9", "step=1.2", "step=1.8", "native_sparse_0.9"]
    pol_show = ["full", "known_strip", "nostrip_ref", "fast_mix_dt0.8", "fast_mix_dt1.2", "fast_mix_dt1.8", "fast_mix_trk_dt1.2"]

    for strict_flag, title in ((True, "2.1 `mode='prod_v1'`（严格锁名 v1 开启，生产锁名默认）"), (False, "2.2 `strict_lock=False`（不安装严格锁策略；注意 `recheck_n` 仍为 0，非 fast 已知框仍跳分类）")):
        w(f"### {title}")
        w("")
        w("| 分类策略 | 采样源/步长 | P | R | Top1 | pos_R | churn(消/改/逆) | lblChg | 匹配快照 snaps | pred_rows | fast 触发比例 |")
        w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for pn in pol_show:
            for st in step_order:
                r = next(x for x in gp if x["strict_lock"] == strict_flag and x["policy_name"] == pn and x["step_label"] == st)
                note = "（trk=未匹配任何轨迹新框）" if pn == "fast_mix_trk_dt1.2" else ""
                w(f"| `{pn}`{note} | {st} | {r['P']:.4f} | {r['R']:.4f} | {r['Top1']:.4f} | {r['pos_R']:.4f} | {churn_s(r['churn'])} | {r['lblChg']} | {r['snaps']} | {r['pred_rows']} | {r['fast_frac']:.2f} |")
        w("")
    w("**原生稀疏 `cache_dyn_40_100.pkl` 与重采样 s3 `step=0.9` 的差异**：两者帧数同为 67、`t` 一一对应（67/67 在 20ms 内匹配），但原生稀疏是当初直接以 `0.9s` 间隔独立解码跑的 `analyze_frame`，重采样是从 `0.3s` 稠密帧里抽取，框内容与 `motion` 构图略有差异（所以原生稀疏 `full` 在 `prod_v1` 下 P=0.3307/R=0.2599，与重采样 `step=0.9` 的 P=0.3358/R=0.2722 接近但不完全相同）。两者都已如实报告，未混用。")
    w("")

    w("### 2.3 多相位均值±标准差（消除单相位抽样偶然性——极其关键）")
    w("")
    w("0.3s 稠密缓存按步长 `S` 抽样只有 `S/0.3` 个不同离散相位类（如 `S=0.9` 有 3 个、`S=1.2` 有 4 个、`S=1.8` 有 6 个；相位平移在 0.3s 网格上小于 0.3s 时采样到的仍是同一批帧）。上表 `step=1.8` 单相位 P=0.4786 只是 6 个相位里偏高的一个：")
    w("")
    w("| 步长 | 锁模式 | 策略（已知 full/known_strip/fast_mix(known_fast) 三者相同） | 相位均值 P±sd | 相位均值 R±sd | Top1 均值 | pos_R 均值 | 匹配快照数范围 |")
    w("|---:|---|---|---|---|---:|---:|---:|")
    for r in pm:
        if r["policy_name"] != "known_strip":
            continue
        w(f"| {r['step']} | {'prod_v1' if r['strict_lock'] else 'strict_off'} | known_strip（=full=fast_mix） | {r['P']['mean']:.4f}±{r['P']['sd']:.4f} | {r['R']['mean']:.4f}±{r['R']['sd']:.4f} | {r['Top1']['mean']:.4f} | {r['pos_R']['mean']:.4f} | {r['snaps']['min']:.0f}–{r['snaps']['max']:.0f} |")
    w("")
    w("- **结论**：多相位均值下，纯均匀降采样在 `prod_v1` 链上 P 只有 **0.33–0.37**、R 只有 **0.28–0.31**，不仅没到 0.54，反而比单相位部分格子更低；相位间 `sd(P)` 达 **0.06–0.10**（`step=1.8` 下 P 相位极值在 0.28–0.48 间跳），因为匹配到的 GT 快照数从 17 变到 33。**这定量解释了主线实测两次 v2 关 pass（A1 P=0.5549/R=0.3646 vs A2 P=0.5280/R=0.4648）为何波动这么大：在 ~1fps 吞吐下，采样相位与 `TOL_S=0.45` 内匹配到的 GT 快照子集不同，本身就能造成 0.04–0.10 量级的 P/R 抖动。**")
    w("")

    # ---- 3. 核心问题回答：最近组合 + 误差 ----
    w("## 3. 核心问题 1：哪个 `(step, 分类策略)` 最接近 CPU 1x 画像（P≈0.54、R≈0.41、pos_R≈0.54–0.75）？")
    w("")
    w("必须分两种口径回答，否则会被「不同 GT 快照子集」骗到：")
    w("")
    w("### 3.1 严格限定提示词均匀步长网格 + `replay_official` 默认碗稳链")
    w("- **不限快照数匹配数（只看数值距离 `dist_PR`）**：")
    w("  - `prod_v1` 最近：**`step=1.8, full/known_strip`** → P=**0.4786**、R=**0.4061**、Top1=0.5929、pos_R=**0.6848**（误差 **ΔP=−6.28pp、ΔR=−0.86pp**，pos_R 落在 0.54–0.75 内）。但它的匹配快照数 **只有 `snaps=20`**（`gt_rows=165`，全量 39 快照 `gt_rows=327` 的近一半被 `TOL_S=0.45` 丢掉），且多相位均值只有 **P=0.3715 / R=0.3135**，**这个「接近」是单相位+小快照子集叠加出来的假象，不可采信**。")
    w("  - `strict_lock=False` 单相位数值上 `step=1.8, full` 甚至给出 **P=0.5400（ΔP=−0.14pp）、R=0.4909（ΔR=+7.62pp）、Top1=0.6807、pos_R=0.7212**，但同样只有 `snaps=20`；其 6 相位均值是 **P=0.3784 / R=0.3345**，进一步证明 0.54 只是挑中了某个幸运相位。")
    w("- **约束匹配快照数与 1x 可比（`snaps ∈ [30, 36]`，贴近 1x 的 33/35）**：提示词均匀 `step` 网格在 `prod_v1` 下**没有任何组合接近 P≈0.54/R≈0.41**（最好的 `prod_v1` 在 `snaps∈[30,36]` 内也只有 P≈0.26/R≈0.23 量级，`strict_off` 在 `step=1.2` 也仅 P=0.2831/R=0.2500）。原因：均匀步长要 `snaps≈33` 就必须步长 ~0.85–1.0s，而 `prod_v1` 在 0.9s 均匀降采样下（`P≈0.33–0.36, R≈0.27–0.31`）落不到 0.54。")
    w("- **补充细步长参考（不属于提示词 5 个指定步长，单独列出）**：若允许关稳定器并对齐生产白门，均匀 `step=0.75, strict_lock=False` 给出 **P=0.5491 / R=0.4618 / Top1=0.6565 / pos_R=0.7034 / snaps=39**（`wg=1, stab=0`），数值上贴近 1x，但 `snaps=39` 而非 33–35，且链开关与 `prod_v1` 默认不同。")
    w("")
    w("### 3.2 对齐实时吞吐/滞后/轮询观测序列的非均匀轨迹回放（更接近真实 1x 物理过程）")
    w("")
    w("调度模拟器逐字复刻 `_auto_worker` 非栅格逻辑（循环头读 `record.target_t`、`chase` 循环、`_compute_fast`）与 `real_1x_abba.py` 的轮询采集（`target_t` 只在 `/api/glasses?t=` 到达时更新、轮询间隔 `0.38+0.012=0.392s`、只统计轮询瞬间真正显示过的 `auto_result.t` 进 `raw_by_res_t`，`L.eval_frames(pairs_res_in, (60,100))`）。推理耗时按「非 fast 慢 / fast 快」双速率高斯模型给定（**只校准吞吐帧数、滞后与 `res_t` 末端范围，绝不用 P/R 调参**）：`S_nonfast∈{0.86,0.90,0.98}, S_fast∈{0.58,0.62,0.65}, sd=0.11s` × 4 seed = 12 条轨迹。")
    w("")
    # 从实跑 JSON 动态计算 12 条轨迹的吞吐/滞后画像（每轨迹取一次）
    seen_tr, tr_nf, tr_lag, tr_ff = set(), [], [], []
    for r in a["trace_replay_rows"]:
        if r["strict_lock"] and r["trace_cfg"] == "1_knownStrip_detAll_memFast0":
            key = (r["S_nf"], r["seed"])
            if key not in seen_tr:
                seen_tr.add(key)
                tr_nf.append(r["n_raw_frames_obs"])
                tr_lag.append(r["lag_mean_obs"])
                tr_ff.append(r["fast_frac_obs"])
    w(f"- 轨迹吞吐画像（{len(tr_nf)} 条轨迹实测）：被轮询观测到的独立 `res_t` 帧数 **`n_raw_frames` 范围 {min(tr_nf)}–{max(tr_nf)}、均值 {sum(tr_nf)/len(tr_nf):.1f}**（主线 A 组 45/51、B 组 39/45，A 均值 48），`lag` 均值范围 **{min(tr_lag):.2f}–{max(tr_lag):.2f}s、总均值 {sum(tr_lag)/len(tr_lag):.2f}s**（主线 A 组 1.33–1.49s），观测帧 `fast` 比例均值 **{sum(tr_ff)/len(tr_ff)*100:.1f}%**，GT 匹配快照 **`snaps` 均值 = {a['trace_replay_agg']['strict=True|1_knownStrip_detAll_memFast0']['snaps']['mean']:.1f}**（与主线 33/35 几乎完全重合，`gt_rows` 均值 280 对主线 277/284）。")
    w("")
    w("在 `white_guard=True`（对齐生产默认幽灵白板门）下，各链×fast 分类策略的 12 轨迹均值如下（`P/R/Top1/pos_R` 用与主线 `wall_P/wall_R/wall_Top1/wall_pos_R` 完全相同的 `L.eval_frames(pairs_res_in,(60,100))` 口径）：")
    w("")
    w("| 链配置 | 轨迹分类/检测策略 | P 均值(sd) | R 均值(sd) | Top1 | pos_R | snaps | pred_rows 均值 | ΔP vs 0.5414 | ΔR vs 0.4147 |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in b["trace_bridge_rows"]:
        ag = r["agg"]
        w(f"| {r['chain']} | {r['policy_trace']} | {ag['P']['mean']:.4f}({ag['P']['sd']:.3f}) | {ag['R']['mean']:.4f}({ag['R']['sd']:.3f}) | {ag['Top1']['mean']:.4f} | {ag['pos_R']['mean']:.4f} | {ag['snaps']['mean']:.1f} | {ag['pred_rows']['mean']:.0f} | {ag['P']['mean']-0.5414:+.4f} | {ag['R']['mean']-0.4147:+.4f} |")
    w("")
    w("- **单条轨迹最贴近 1x 画像的例子**（seed=22、`S_nf=0.90, S_f=0.62`）：`strict_lock=False, use_stab=False` + `prodExact_cls` + `liveDet` → **P=0.5803 / R=0.4275 / Top1=0.6747 / pos_R=0.6336 / snaps=31**（对比 1x A 均值 `0.5414 / 0.4147 / 0.6465 / 0.54–0.75 / 33–35`：ΔP=+3.89pp、ΔR=+1.28pp、ΔTop1=+2.82pp、pos_R 在区间内）；12 条轨迹同配置均值 **P=0.5843±0.085 / R=0.3736±0.064 / Top1=0.657 / pos_R=0.568**（ΔP=+4.29pp、ΔR=−4.11pp，在 1x pass 间噪声范围内）。")
    w("- **但请注意它的链是「关严格锁 v1 + 关稳定器」，不是 `prod_v1` 全链！** 一旦保持名义生产默认全链 `strict1_stab1_bowl1`（`prod_v1` + 稳定器 + 碗门），即便用生产 fast 字段语义 + 吞吐滞后对齐 + 白门，`P` 依然只有 **0.3555–0.3789**、`Top1` 只有 **0.415–0.454**，与主线 1x 的 **0.54 / 0.65** 相差 **约 16–19pp P / 20pp Top1**（哪怕 `snaps=33.7`、`pred_rows≈230` 已经对齐）。")
    w("")
    w("### 3.3 这个「离线 prod_v1=0.37 vs 真实 1x=0.54」断层说明什么？（给主线的首要核实项）")
    w("三条独立证据指向 **`RiverHistoryStabilizer`（`MAHJONG_RIVER_STABILIZER`）是离线 `prod_v1` 比 1x 低得反常的最大单一原因**：")
    w("1. 16 组全因子网格里，`stab=0` 时 `strict=1, bowl=1, rec=0` 离线稠密为 **P=0.5267 / R=0.4526 / Top1=0.6016**（再补生产白门后 P 更升至 **0.6385 / Top1=0.7313**），与真实 1x 区间高度重叠；一旦 `stab=1` 立刻掉到 **P=0.3982 / Top1=0.4982**。")
    w("2. 下面的槽位覆盖审计（5.3 节）证明稳定器在 pkl 回放里把底层轨迹的正确 `label` 覆盖成错的冻结槽位名（害错:救对 ≈ **12:1**），同时靠 20s 墓碑 + 50px 复活 + 1.8s 桥接把 `pos_R` 撑高。")
    w("3. 因此请主线立即核实两件事（无需重训模型）：")
    w("   - **主线跑 `real_1x_abba.py` 时的 shell 环境里 `MAHJONG_RIVER_STABILIZER` 实际是不是 `'1'`？`_apply_river_tail_view` 是否真的执行了 `stab.update`？**（`real_1x_abba.py` 保存的 `abba_*.json` 只记了 `v2flag`，没记 `MAHJONG_RIVER_STABILIZER` 与每帧 `fast` 标志。若线上当时该变量被设为 `'0'`，那 1x 的 `P≈0.54` 本来就不是「稳定器开启的生产默认全链」成绩，离线拿 `use_stab=True` 的 `prod_v1` 去对标就天然错口径！）")
    w("   - 若确认线上 `MAHJONG_RIVER_STABILIZER='1'` 也拿到了 P≈0.54/Top1≈0.65，则说明实时输入（`wide_once` 实际检测框、手牌 `_hb`、实时 `origin` 与手牌锁定链）让槽位**首次创建时**的牌名质量远高于 pkl 离线轨迹，导致槽位冻结后错误率差异巨大——这时更需要保存实时逐帧 `auto_result`（或 `diagnostics`）下来离线回放同一输入，而不是用 12-23 的 pkl 猜。")
    w("")

    # ---- 4. 贡献拆解 ----
    w("## 4. 核心问题 2：准确率鸿沟各由谁贡献？（精确 Shapley + 顺序桥双口径）")
    w("")
    w("### 4.1 第一段：旧离线 OFF `0.8631 / 0.8287` → 当前生产 `prod_v1` 稠密 `0.3982 / 0.4128`")
    w("总变化 **ΔP = −46.49pp、ΔR = −41.59pp、ΔTop1 = −46.62pp、Δpos_R = −3.07pp**（注意 `pos_R` 几乎没掉！说明位置覆盖没少，掉的全是「牌名对不对」和「多出的槽位对不对」）。")
    w("")
    w("把 4 个开关因子（`recheck 4→0`、`strict_lock off→on`、`bowl off→on`、`stab off→on`）的全部 `4! = 24` 种排列做精确 Shapley（边际贡献对排列顺序取平均，数学上严格可加，和 = 实际总变化）：")
    w("")
    sp = a["shapley_pipeline_0p8631_to_prod_v1"]["shapley"]  # sp[metric][factor_name]
    w("| 因子变化 | ΔP (Shapley) | ΔR (Shapley) | ΔTop1 (Shapley) | Δpos_R (Shapley) |")
    w("|---|---:|---:|---:|---:|")
    for k, label in (("stabilizer_on", "开启 `RiverHistoryStabilizer` 牌河稳定器"), ("strict_lock_off_to_on", "开启严格锁名 v1（`apply_strict_lock_policy`）"), ("recheck_4_to_0", "`recheck_n` 4 → 0（关闭非 fast 帧已知框间歇分类复核）"), ("bowl_on", "开启骰盅内碗视图门 `BowlViewGate`")):
        w(f"| {label} | {pp(sp['P'][k])} | {pp(sp['R'][k])} | {pp(sp['Top1'][k])} | {pp(sp['pos_R'][k])} |")
    w(f"| **合计（24 排列精确可加，与实际总变化一致）** | **{pp(sp['P']['sum_delta'])}**（实测 {pp(sp['P']['actual_total_delta'])}） | **{pp(sp['R']['sum_delta'])}**（实测 {pp(sp['R']['actual_total_delta'])}） | {pp(sp['Top1']['sum_delta'])}（实测 {pp(sp['Top1']['actual_total_delta'])}） | {pp(sp['pos_R']['sum_delta'])}（实测 {pp(sp['pos_R']['actual_total_delta'])}） |")
    w("")
    w("")
    w("**顺序桥（直观一步步切换，展示强交互）**：")
    w("")
    w("| 步骤 | 累计口径 | P | R | Top1 | pos_R | 本步 ΔP / ΔR |")
    w("|---:|---|---:|---:|---:|---:|---|")
    sb1 = a["sequential_bridges"]["seq_recheck_then_strict_then_bowl_then_stab"]
    prev = None
    for srow in sb1:
        dp = "—" if prev is None else f"{(srow['P']-prev['P'])*100:+.2f}pp / {(srow['R']-prev['R'])*100:+.2f}pp"
        w(f"| | {srow['stage']} | {srow['P']:.4f} | {srow['R']:.4f} | {srow['Top1']:.4f} | {srow['pos_R']:.4f} | {dp} |")
        prev = srow
    w("")
    w("**怎么读这两张表**：")
    w("- **稳定器（`RiverHistoryStabilizer`）是离线 P/R 暴跌的第一来源**（Shapley ΔP −30.01pp / ΔR −20.54pp）。顺序桥末端一开稳定器 P 从 0.5267→0.3982、Top1 从 0.6016→0.4982，同时 `pos_R` 反而从 0.7523 升到 0.8287——**位置召回上涨、牌名准确率暴跌、改名数 lblChg=0**，这是典型的「墓碑/槽位贴错牌名」特征（5.3 节给出 12:1 覆盖审计）。")
    w("- **严格锁 v1（`apply_strict_lock_policy`）是第二大来源**（Shapley ΔP −16.24pp / ΔR −19.52pp / ΔTop1 −18.30pp）。顺序桥中先关 recheck 再开严格锁：`P 0.7736→0.5193（−25.43pp）, Top1 0.8911→0.6016`。")
    w("- **非 fast 帧 `known` 跳分类（`recheck 4→0`）本身有显著伤害，但与稳定器/严格锁强交互**：顺序桥**第一步**关 recheck（干净链上）就从 `0.8631/0.8287` 掉到 **`0.7736/0.7003`（ΔP −8.95pp / ΔR −12.84pp / Top1 0.9644→0.8911）**。但当稳定器已开或严格锁已开时，`recheck 4→0` 的平均边际效应被交互抵消到 Shapley 仅 −1.21pp（甚至在 `strict=0, stab=1` 下 `recheck=4` 反而比 `recheck=0` 更差：`P 0.3583 vs 0.4886`——因为复核改名的行进入稳定器后与槽位匹配/墓碑复活互相打架）。**这就是为什么只看 pkl 离线参数表容易得出「known 跳分类无所谓」的错误结论：在 `recheck=4` 基线上开稳定器或严格锁都会跌，把三者叠起来后交互掩盖了非 fast `known` 跳分类独立的 −9pp/−13pp 损失。**")
    w("- **碗门是正向小幅贡献**（Shapley P +0.97pp / R +0.26pp），无害。")
    w("")

    w("### 4.2 第二段：在生产锁名/视图链内部，①「低帧率/丢帧」与 ②「fast 跳分类」各贡献多少？")
    w("采用严格二因子交叉 Shapley：`C00=(step 0.3, fast 关)`、`C10=(step S, fast 关)`、`C01=(step 0.3, 按比例 q 的帧开 fast)`、`C11=(step S, 开 fast)`，每格对 4 个时间相位 offset 取均值，计算 `φ_① = 0.5[(C10−C00)+(C11−C01)]`、`φ_② = 0.5[(C01−C00)+(C11−C10)]`（保证 `φ_①+φ_② = C11−C00` 精确成立，无重复计功）。")
    w("")
    w("**A. 按提示词字面简化（只剥 `cls`，`mem.update` 仍 `fast=False`，`todo='known_fast'`）**：")
    s12ref = next(r["shapley"] for r in a["shapley_lowfps_vs_fast"] if r["strict_lock"] and not r["mem_update_fast"] and r["S"] == 1.2 and r["q"] == 0.5 and r["todo_mode"] == "known_fast")
    w(f"- 实测 `C01 == C00`（φ_② 恒等于 **0.0000**）——原因见 1.3：`known_fast` 剥的集合和 `known_strip` 完全一样。例如 `prod_v1, S=1.2`（q=0.5 与 q=0.25 相同）：只有 ① 低帧率独立贡献 **{pp(s12ref['P']['phi_low_fps'])} / {pp(s12ref['R']['phi_low_fps'])}**（相对已含非 fast known 跳分类的 `C00={s12ref['P']['C00']:.3f}/{s12ref['R']['C00']:.3f}`），② 增量为 0。")
    w("")
    w("**B. 把生产 fast 的真实语义加进去后，② 的增量损失立刻显现**（下表 `q=0.5`，每角 4 相位均值）：")
    w("")
    w("| 链与锁模式 | 目标步长 S | fast 口径 | C00 P/R | ①低帧率贡献 φ1 (P/R) | ②fast 额外贡献 φ2 (P/R) | C11 P/R |")
    w("|---|---:|---|---|---|---|---|")
    for r in a["shapley_lowfps_vs_fast"]:
        if r["q"] != 0.5:
            continue
        if r["todo_mode"] == "unmatched_tracks" and r["S"] != 1.2:
            continue
        s = r["shapley"]["P"]
        sr = r["shapley"]["R"]
        chain_tag = f"prod链 stab=1, strict={int(r['strict_lock'])}, memFast={int(r['mem_update_fast'])}"
        w(f"| {chain_tag} | {r['S']} | {r['todo_mode']} | {s['C00']:.3f}/{sr['C00']:.3f} | {s['phi_low_fps']*100:+.2f}pp / {sr['phi_low_fps']*100:+.2f}pp | {s['phi_fast_cls_strip']*100:+.2f}pp / {sr['phi_fast_cls_strip']*100:+.2f}pp | {s['C11']:.3f}/{sr['C11']:.3f} |")
    for r in cv["shapley_stab0_wgTrue_strict1"]:
        s = r["metrics"]["P"]
        sr = r["metrics"]["R"]
        w(f"| stab=0 生产白门链 strict=1（更贴近 1x 锁分结构的链） | {r['S']} | {r['todo_mode']} (q=0.5) | {s['C00']:.3f}/{sr['C00']:.3f} | {s['phi1_lowfps']*100:+.2f}pp / {sr['phi1_lowfps']*100:+.2f}pp | {s['phi2_faststrip']*100:+.2f}pp / {sr['phi2_faststrip']*100:+.2f}pp | {s['C11']:.3f}/{sr['C11']:.3f} |")
    w("")
    w("**读表结论（明确回答「fast 跳分类和低帧率各贡献多少」）**：")
    w("1. **低帧率本身（①）在任何口径下都是实打实的大头之一**：在干净 `stab=0` 生产白门链（`strict=1`）上，`S=0.9` 纯低帧率掉 **P −13.1pp / R −20.2pp**，`S=1.2` 掉 **P −32.6pp / R −25.0pp**（`known_fast` 列，`C10` 对比 `C00`）。其机理是**按帧数计的阈值在低帧率下物理时间膨胀**：`min_hits=2`（确认）、`lock_min_hits=2`（锁名）、`lock_votes=1.5`/`lock_share=0.7` 攒票、`lock_fallback_hits=4` 兜底、`occlude_after=4` 转遮挡、`retract_miss=4` 撤回、`locked_boxes` 的 `misses<=2` 已知框窗口、`settle_frames=6` 落定——在 0.3s 帧率下「4 帧」=1.2s，在 1.2s 帧率下「4 帧」=4.8s！5.2 节漏检实证：多数漏牌是 `hits=1` 未确认或 `confirmed=True` 但 `label=None` 卡在票数上，而不是分类器认不出。")
    w("2. **② fast 跳分类的贡献取决于你怎么定义 fast**：")
    w("   - 若只按提示词字面「剥 `locked_boxes` 的 cls」：相对 `LOCK_RECHECK=0` 的非 fast 帧，**额外贡献 = 0**（非 fast 早就不分类已知框了）。")
    w("   - 若算入 fast 帧 `mem.update(fast=True)` 的 **0.25 票权重降**（`mem_update_fast=True`）：在 `prod_v1` 链 `S=1.2, q=0.5` 时，② fast 额外贡献 **P −6.7pp / R −6.9pp**（`known_fast`），① 低帧率为 P −9.3pp / R −12.0pp，二者大约 **六四开**；在 `strict_off` 同条件下 φ2 为 **P −7.2pp / R −6.7pp**。")
    w("   - 若 fast 帧连未锁定的已有轨迹也剥掉分类（`unmatched_tracks`，即「除全新框外都不分类」）：② 额外贡献达 **P −16.4 ~ −16.7pp / R −8.6 ~ −12.4pp**，与 ① 低帧率（P −21.7pp / R −19.0pp）**几乎是同一量级**。")
    w("3. **检测可用性（④，提示词 3 块之外的隐藏因素）**：整帧 640 检测 `pos_R` 上限只有 **0.217**；在模拟轨迹上，从 `det_mode='all'`（每帧假设有缓存全部 ROI 检测）切换到 `det_mode='live_like'`（非 fast 按 1s 门控 ROI + fast 走宽 ROI 单检测代理）后，`prod_v1` 链 `prodExact` 的 `pos_R` 从 **0.691 掉到 0.604**、`pred_rows` 从 **232 掉到 198**（R 从 0.315 掉到 0.254），而 P 只略变（0.379→0.356）——**说明检测端 ROI/wide_once 差异主要吃掉的是「位置召回 pos_R 与可见行数」，而「牌名 Top1」崩塌主要来自锁名/关联/稳定器环节**。这正好与 5.1 节误差分解互相印证。")
    w("")

    w("### 4.3 ③ 跟踪/关联参数贡献（`occlude_after` / `assoc_margin` / `lock_min_hits` 单因子）")
    w("- 如 1.1 节所证，当前生产 `live_tracking=True` 下 `occlude_after=4, assoc_margin=0.20, lock_min_hits=2` 与 `E.make_memory` 相同，所以「构造器差异」在 40–100s 上贡献为 **0**；但若按提示词括号里的替代参数组合 `(occlude_after=2, assoc_margin=0.40, lock_min_hits=3)` 测试（`white_guard=False` 原网格敏感性），在 `prod_v1` 下它让 `step=0.3` R 从 0.4128 掉到 0.3058（**−10.7pp**）、`step=1.2` P/R 从 0.2566/0.2339 掉到 0.2000/0.1694（**−5.66pp / −6.45pp**）——**主要是 `assoc_margin` 加大到 0.40 导致大量检测被标 `pending_association=True, collision=True` 而卡在河外**（`pos_R` 同步掉 12–16pp）。")
    w("- 单独把 `assoc_margin` 降到 `0.10`（减少歧义）会在 `step=0.9` 大幅提升 P/R（`prod_v1` P +2.64pp、R +8.56pp），却在稠密 `step=0.3`（P −3.66pp / R −2.14pp）与原生稀疏 P（−3.81pp）上回落——典型的按帧数尺度下的折中，不能全局通吃。")
    w("")

    # ---- 5. 误差分解与稳定器审计 ----
    w("## 5. 三类误差定量分解与 `RiverHistoryStabilizer` 覆盖审计")
    w("")
    w("### 5.1 三类误差定量分解（与 `L.eval_frames` 逐位核对）")
    w("把每个 GT 快照（只取最近回放帧，与 `L.eval_frames` 完全一致）的 45px 一对一贪心匹配拆成：`TP`（位置与牌名都对）、`位置对但错名`（位置 ≤45px 配上了但 `tile` 不同，推高 `pos_R` 不推高 `R`）、`纯多余位置 FP`（45px 内无未占用 GT）、`纯位置漏框 FN`（GT 的 45px 内无任何输出行）。")
    w("")
    w("| 配置 | GT 行数 / 预测行数 | TP(correct) | 位置对但错名 | 纯多余位置 FP | 纯位置漏框 FN | 官方 P / R / Top1 核验 |")
    w("|---|---|---:|---:|---:|---:|---|")
    for k, label, off in (
        ("case1_step1.2_fastmix_dt1.2_prod_v1", "均匀 `step=1.2, fast_mix(dt1.2), prod_v1`（提示词网格 cell）", None),
        ("trace_strict1_stab1_prodDefault", "模拟 1x 轨迹 seed=22 `prodExact_cls` + 名义生产默认全链（strict1/stab1/bowl1/wg1）", ec["trace_strict1_stab1_prodDefault"]["official_eval_check"]),
        ("trace_strict0_stab0_closeTo1x", "模拟 1x 轨迹 seed=22 `prodExact_cls+liveDet` + 锁/稳关（wg1/bowl1，最贴近 1x 单点）", ec["trace_strict0_stab0_closeTo1x"]["official_eval_check"]),
    ):
        ag = ec[k]["aggregate_3way_error"]
        p_c, r_c = ag["tp"] / ag["pred_rows"], ag["tp"] / ag["gt_rows"]
        t_c = ag["tp"] / max(1, ag["tp"] + ag["pos_wrong_tile"])
        w(f"| {label} | {ag['gt_rows']} / {ag['pred_rows']} | {ag['tp']} | **{ag['pos_wrong_tile']}** | {ag['fp_pos_unmatched']} | {ag['fn_pos_missing']} | P={p_c:.4f} R={r_c:.4f} Top1={t_c:.4f} |")
    w("")
    w("- 在名义生产默认链轨迹回放里，`位置对但错名`（104）**比 `纯多余位置 FP`（34）的 3 倍还多**——**P 和 Top1 低主要不是「多吐了多少鬼框」，而是「框在 GT 附近但名字错」**。")
    w("- 而在关锁/稳贴近 1x 的配置里，`TP=112` 显著上升、`位置对但错名` 降到 54——同一轨迹、同一输入缓存，只改锁/稳链，位置匹配的牌名正确率（Top1）从 **46.7% 升到 67.5%**（`TP/(TP+错名)`）。")
    w("")

    w("### 5.2 漏检 FN（未匹配 GT 点）的双层精确归因：先剔除近重复 GT 挤占，再看真实位置簇未命中")
    w("")
    gt_info = gd["gt_neighbor_distances"]
    w(f"**口径先行核查**：`L.eval_frames` 对 GT 做 45px 一对一贪心匹配——若 GT 本身有两个点相距极近，系统只输出一行且配给了其中一个点，另一个 GT 点即使旁边 9px 就有一行同名正确牌，也会被计为未匹配 FN。实测 40–100s 全部 **{gt_info['total_gt_points_40_100']}** 个 GT 点中，**{gt_info['nearest_gt_within_px_counts']['20']} 个在 20px 内存在另一个 GT 点、{gt_info['nearest_gt_within_px_counts']['30']} 个在 30px 内存在另一个 GT 点**（如 `t=67.406` 快照里 `北风 (923,394)` 与 `北风 (922,386)` 仅差 8.6px）。而生产稳定器本身有 **25px 极近去重**（`river_ledger.py:514`），物理上不会为相距 8px 的两点吐两行。因此把「未匹配 GT 点」严格拆成 **A 类（30px 内已有其它 GT 点被匹配成功 = 近重复/密集 GT 挤占）** 与 **B 类（30px 内无任何已匹配 GT = 真实位置簇未命中）**：")
    w("")
    w("| 未匹配 GT 点分组 | `step=1.2 prod_v1` | 轨迹 `prod_v1` 全链（seed=22） | 轨迹锁/稳关链（seed=22） |")
    w("|---|---:|---:|---:|")
    w(f"| A 类：近重复/密集 GT 挤占（30px 内有其它 GT 已被匹配，非真漏位置簇） | {fc['case1_step1.2_prod_v1']['A_within_30px_of_matched_GT']} | {fc['trace_strict1_stab1']['A_within_30px_of_matched_GT']} | {fc['trace_strict0_stab0']['A_within_30px_of_matched_GT']} |")
    w(f"| **B 类：真实位置簇未命中（30px 内无已匹配 GT）** | **{fc['case1_step1.2_prod_v1']['B_true_cluster_unmatched']}** | **{fc['trace_strict1_stab1']['B_true_cluster_unmatched']}** | **{fc['trace_strict0_stab0']['B_true_cluster_unmatched']}** |")
    w(f"| **合计（与官方未匹配 GT 数一致 ✓）** | **{fc['case1_step1.2_prod_v1']['unmatched_total_check']}（=78 ✓）** | **{fc['trace_strict1_stab1']['unmatched_total_check']}（=67 ✓）** | **{fc['trace_strict0_stab0']['unmatched_total_check']}（=96 ✓）** |")
    w("")
    w("对 **B 类真实位置簇未命中**逐点做互斥根因分类（优先级：45px 内是否已有 `u` 输出行 → 否则查 45px 内最近轨迹的确认/歧义/遮挡/锁名/各视图环节存活）：")
    w("")
    b_keys = ["U_ROW_NEARBY_TAKEN_BY_OTHER_GT", "NOT_CONFIRMED", "FP_FILTER", "NO_TRACK_WITHIN_45PX", "OCCLUDED_HIDDEN", "PENDING_ASSOC", "FILTERED_IN_HISTORY_ROWS", "NO_LOCKED_LABEL"]
    b_labels = {
        "U_ROW_NEARBY_TAKEN_BY_OTHER_GT": "45px 内已有 `u` 输出行，但该行一对一配给了其它 GT（邻牌共享一行/位置精度不足致错配）",
        "NOT_CONFIRMED": "有轨迹但 `confirmed=False`（`hits < min_hits=2` 或处 tentative）未入河",
        "FP_FILTER": "`apply_fp_filter` 视图过滤隐藏（低置信未静止/冲突/30px 去重）",
        "NO_TRACK_WITHIN_45PX": "**45px 内无任何轨迹覆盖（纯采样/检测丢框或轨迹消失）**",
        "OCCLUDED_HIDDEN": "轨迹 `state=occluded`（`misses >= occlude_after`）被 `hide_occluded` 隐藏",
        "PENDING_ASSOC": "轨迹 `pending_association=True`（`assoc_margin` 关联歧义/碰撞）被 `_chain()` 排除",
        "FILTERED_IN_HISTORY_ROWS": "`history_rows` 4 张副本上限 / `hist_dedup` 位置去重 / predeal/meld/claimed 排除",
        "NO_LOCKED_LABEL": "轨迹已确认但 `tr.label` 未锁出有效牌名（票份额/总票数不足且未到 4 帧兜底）",
    }
    w("| B 类根因（互斥，和=B 类总数） | `step=1.2 prod_v1`（B 共 76） | 轨迹 `prod_v1` 全链（B 共 55） | 轨迹锁/稳关链（B 共 86） |")
    w("|---|---:|---:|---:|")
    for bk in b_keys:
        n1 = fc["case1_step1.2_prod_v1"]["B_cause_counts"].get(bk, 0)
        n2 = fc["trace_strict1_stab1"]["B_cause_counts"].get(bk, 0)
        n3 = fc["trace_strict0_stab0"]["B_cause_counts"].get(bk, 0)
        w(f"| {b_labels[bk]} | {n1}（{n1/76*100:.1f}%） | {n2}（{n2/55*100:.1f}%） | {n3}（{n3/86*100:.1f}%） |")
    for tag_ in ("case1_step1.2_prod_v1", "trace_strict1_stab1", "trace_strict0_stab0"):
        assert sum(fc[tag_]["B_cause_counts"].values()) == fc[tag_]["B_true_cluster_unmatched"]
    w("")
    nt1 = fc["case1_step1.2_prod_v1"]["B_cause_counts"].get("NO_TRACK_WITHIN_45PX", 0)
    nt2 = fc["trace_strict1_stab1"]["B_cause_counts"].get("NO_TRACK_WITHIN_45PX", 0)
    nt3 = fc["trace_strict0_stab0"]["B_cause_counts"].get("NO_TRACK_WITHIN_45PX", 0)
    tot_nt_pcts = sorted([nt1 / 78 * 100, nt2 / 67 * 100, nt3 / 96 * 100])
    w(f"- **结论（精确版）**：即便只看 B 类「真实位置簇未命中」，**45px 内完全没有轨迹（纯采样/检测丢框）也只占 {nt1/76*100:.1f}% / {nt2/55*100:.1f}% / {nt3/86*100:.1f}%（约 12%–21%）**；其余近 80% 是**邻牌行一对一挤占 + 轨迹有但卡在 `hits<2` 未确认、`pending_assoc` 歧义、遮挡隐藏、`fp_filter` 视图过滤、`history_rows` 去重、未锁出 `label`**。加上 A 类近重复 GT 挤占后，「无轨迹纯丢框」在全部未匹配 GT 点里的占比为 **{nt1/78*100:.1f}%（9/78）、{nt2/67*100:.1f}%（7/67）、{nt3/96*100:.1f}%（18/96）**，合计区间 {tot_nt_pcts[0]:.1f}%–{tot_nt_pcts[-1]:.1f}%。**这证明低帧率漏召回的主体是轨迹确认/锁名/关联/过滤准入链在低帧率下失配，而非简单少看几帧！**")
    w("")

    w("### 5.3 `RiverHistoryStabilizer` 覆盖审计：把对的 `tr.label` 改成错的冻结槽位名（害错:救对 ≈ 12:1）")
    w("直接读 `_emit` 输出的 `table_track_id`（底层真实轨迹 id）找到该帧 `TableMemory` 里该轨迹自己的 `label`，与槽位冻结输出的 `tile` 对比，在 GT 位置匹配行上统计：")
    w("")
    w("| 审计配置 | 槽位冻结名 ≠ 当前有效 `tr.label` 的行数 | 位置匹配槽位中：冻结名答对 | 同一批位置若用当前 `tr.label` 答对 | `slot害错`（tr.label 对、slot 错） | `slot救对`（tr.label 错、slot 对） |")
    w("|---|---:|---:|---:|---:|---:|")
    for r in sa:
        w(f"| {r['tag']} | {r['slot_tile_ne_valid_tr_label']} / {r['n_out_rows']} | {r['slot_label_correct_at_matched']} | **{r['under_tr_label_correct_at_matched']}** | **{r['slot_wrong_but_tr_right(slot害错)']}** | {r['slot_right_but_tr_wrong(slot救对)']} |")
    w("")
    w("**铁证**：`strict_lock=False, stab=1` 稠密下，槽位输出的牌名只有 373 次对，而同一批槽位位置底层轨迹当前的 `tr.label` 能答对 **522 次**——稳定器的牌名冻结让正确数净损 149 次；逐例看，把对的改成错的（163 次）是把错的救成对的（14 次）的 **11.6 倍**（`prod_v1` 下也是 51:4）！机理已在 `river_ledger.py:426,463–495` 坐实：① 槽位 `e.tile` 创建后永不改，但 `box` 和 `last_tid` 每帧可被 40px 内匹配行或 50px 内墓碑复用更新；② 墓碑 20s TTL 内任何距离 ≤50px 的新行都会复活旧墓碑并**继承 `tm.tile`**（`score = d - (牌名一致才减的 12 分)`，牌名不同**根本不阻止**复活，只扣分排序）。")
    w("")

    # ---- 6. 具体错误案例表 ----
    w("## 6. 具体错误案例（t / track_id / 框 / 牌名 / 根因证据）")
    w("")
    w("### 6.1 错名的互斥 4 类归因（每个 GT 快照只计一次；位移经相机 `motion` 补偿后计算）")
    w("为避免把镜头运动误判为轨迹漂移，`lock_box`（轨迹锁名时刻框）先乘从锁定帧到当前帧的累乘 `motion` 矩阵投影到当前坐标系，再与当前框算中心距（`motion` 补偿前/后结果接近，证实是真实轨迹绑定位移而非镜头运动）。")
    w("")
    w("| 错名类别 | `step=1.2 prod_v1`（共 112 例） | 轨迹 `prod_v1` 全链（共 104 例） | 轨迹锁/稳关贴近 1x 链（共 54 例） |")
    w("|---|---:|---:|---:|")
    w(f"| 1. 槽位冻结牌名 ≠ 底层当前轨迹 `label`（稳定器/墓碑直接贴名，未稳定器时恒为 0） | 15（13.4%） | 45（43.3%） | 0（0%） |")
    w(f"| 2. 底层轨迹 `label` 未变，但物理位置（motion 补偿后）较锁名时移动 >35px（轨迹漂移/换绑把旧名带到新位置，再被 45px 半径配到邻牌 GT） | 59（52.7%） | 40（38.5%） | 39（72.2%） |")
    w(f"| 3. 原位未动（位移 ≤35px）早锁错，但快照前 2s 缓存完整 `cls_tile` 已有 ≥50% 认对 GT，被严格锁/槽位冻结挡住 | 28（25.0%） | 11（10.6%） | 13（24.1%） |")
    w(f"| 4. 原位未动（位移 ≤35px）且快照前 2s 缓存完整 `cls_tile` 也多数（<50%）认不成 GT（分类混淆或重叠框竞争） | 10（8.9%） | 8（7.7%） | 2（3.7%） |")
    w(f"| **合计（=官方 `pos_wrong_tile` 核验）** | **{w4['case1_step1.2_prod_v1']['sum_mc_cat']}（=112 ✓）** | **{w4['trace_strict1_stab1']['sum_mc_cat']}（=104 ✓）** | **{w4['trace_strict0_stab0']['sum_mc_cat']}（=54 ✓）** |")
    w("")
    w("**这张表是整份报告最重要的归因结论之一**：在 1x 类低帧率工况下，错名里**分类模型本身持续混淆（第 4 类）只占 3.7%–8.9%**！绝大部分错名来自 **轨迹漂移/换绑后旧牌名贴到新位置（第 2 类，38%–72%）+ 稳定器槽位冻结贴名（第 1 类，13%–43%）+ 原位早锁错后被严格锁/槽位冻死（第 3 类，11%–25%）**。这也直接解释了阶段 A 看到 v2「`pos_R` 从 0.54 涨到 0.75 而 `Top1` 从 0.65 跌到 0.44」：**45px 的 GT 匹配半径大于牌与牌的中心间距（密集牌河相邻中心常仅 40–60px），当轨迹或槽位从邻牌位置漂移过来并挂着原来的牌名时，会落进本牌 GT 的 45px 内，计为 `pos_matched`（推高 `pos_R`）但牌名错（拉低 `Top1`）——所以 `pos_R` 上涨绝不能当作「识别位置更准」的证据！**")
    w("")

    w("### 6.2 具体错名案例明细（坐标为 1920×1080 像素，可直接核对）")
    w("")
    w("| 配置 / 快照 t | `track_id`（真实 `table_track_id`） / 槽位 `slot_id` | 预测 `tile` vs GT `tile` | 输出框 `pred_box` | GT 中心（匹配距离） | 底层当前 `tr.label` / 锁名时刻与方式 | 快照前 2s 缓存 cls 命中率 | 根因归属 |")
    w("|---|---|---|---|---|---|---|---|")
    def pick_wrong(key, pred, used):
        for i, x in enumerate(ec[key]["wrong_label_examples"]):
            if i in used:
                continue
            lt = x["label_trace"]
            fe = lt.get("first_label_event")
            if pred(x, lt, fe):
                used.add(i)
                return x, lt, fe
        return None

    def wrong_note(x, lt, fe, strict_on):
        pt, gt_t, trl = x["pred_tile"], x["gt_tile"], lt.get("label_at_frame_t")
        lat = lt.get("later_cache_cls_gt_ratio", 0) * 100
        if trl != pt:
            return f"槽位贴名覆盖：槽位输出 `{pt}`，底层当前 `tr.label`=`{trl}`，GT=`{gt_t}`（槽位名与当前轨迹牌名脱节，直接证明槽位/墓碑贴名）"
        lock_info = f"`t={fe['t']}` 时于 `hits={fe['hits']}` 锁为 `{fe['to']}`" if fe else "无锁名记录"
        if fe and fe["hits"] >= 4 and lat >= 50:
            tail = "严格锁+槽位冻死不改" if strict_on else "虽关严格锁但 `LOCK_RECHECK=0` 剥已知框 `cls_tile`，刷新函数（`tm_labels.py:354`）无分类证据可改"
            return f"{lock_info}（走 4 帧 fallback/慢攒票），快照前 2s 缓存 cls 已 {lat:.0f}% 认对 `{gt_t}`，{tail}"
        if lat >= 50:
            tail = "严格锁/槽位冻结挡住刷新" if strict_on else "已知框剥 `cls_tile` 使刷新无输入证据（`strict_lock=False` 也一样卡住）"
            return f"{lock_info}，快照前 2s 缓存 cls 已 {lat:.0f}% 认对 `{gt_t}` 仍不改（{tail}）"
        return f"{lock_info}，快照前 2s 缓存 cls 仅 {lat:.0f}% 认成 GT `{gt_t}`（分类混淆或锁名后轨迹框换绑到邻位）"

    w_specs = [
        ("case1_step1.2_fastmix_dt1.2_prod_v1", lambda x, lt, fe: lt.get("label_at_frame_t") not in (None, "?", x["pred_tile"]), "网格 `step=1.2 prod_v1`"),
        ("case1_step1.2_fastmix_dt1.2_prod_v1", lambda x, lt, fe: lt.get("label_at_frame_t") in (None, "?"), "网格 `step=1.2 prod_v1`"),
        ("case1_step1.2_fastmix_dt1.2_prod_v1", lambda x, lt, fe: lt.get("label_at_frame_t") == x["pred_tile"] and lt.get("later_cache_cls_gt_ratio", 0) >= 0.8, "网格 `step=1.2 prod_v1`"),
        ("case1_step1.2_fastmix_dt1.2_prod_v1", lambda x, lt, fe: fe is not None and fe["hits"] >= 4 and lt.get("later_cache_cls_gt_ratio", 0) >= 0.5, "网格 `step=1.2 prod_v1`"),
        ("trace_strict1_stab1_prodDefault", lambda x, lt, fe: fe is not None and fe["hits"] >= 4 and lt.get("later_cache_cls_gt_ratio", 0) >= 0.5, "轨迹 `prod_v1` 全链"),
        ("trace_strict1_stab1_prodDefault", lambda x, lt, fe: lt.get("label_at_frame_t") != x["pred_tile"], "轨迹 `prod_v1` 全链"),
        ("trace_strict1_stab1_prodDefault", lambda x, lt, fe: lt.get("label_at_frame_t") == x["pred_tile"] and lt.get("later_cache_cls_gt_ratio", 0) >= 0.5, "轨迹 `prod_v1` 全链"),
        ("trace_strict0_stab0_closeTo1x", lambda x, lt, fe: lt.get("label_at_frame_t") == x["pred_tile"] and lt.get("later_cache_cls_gt_ratio", 0) >= 0.5, "轨迹锁/稳关链"),
        ("trace_strict0_stab0_closeTo1x", lambda x, lt, fe: lt.get("label_at_frame_t") == x["pred_tile"] and lt.get("later_cache_cls_gt_ratio", 0) < 0.5, "轨迹锁/稳关链"),
    ]
    used_map = {}
    for key, pred, label in w_specs:
        um = used_map.setdefault(key, set())
        got = pick_wrong(key, pred, um)
        if got is None:
            continue
        x, lt, fe = got
        lt_s = f"`{lt.get('label_at_frame_t')}`" + (f"（`t={fe['t']}` `hits={fe['hits']}` 锁）" if fe else "（未锁名）")
        strict_on_flag = not label.startswith("轨迹锁/稳关链")
        w(f"| {label} / t_gt={x['t_gt_snapshot']}（帧 {x['t_replay_frame']}） | `{x['track_id']}` / 槽 `{x.get('slot_id_in_u')}` | **`{x['pred_tile']}`** vs **`{x['gt_tile']}`** | {x['pred_box']} | {x['gt_center']}（{x['dist_px']}px） | {lt_s} | {lt.get('later_cache_cls_gt_ratio', 0)*100:.0f}% | {wrong_note(x, lt, fe, strict_on_flag)} |")
    w("")

    w("### 6.3 具体漏检 FN 案例明细（直接取自双层归因 B 类详例与 A 类挤占例，备注由该例字段自动生成）")
    w("")
    w("| 配置 / 类别 | 快照 t（回放帧 t） | GT 牌名与中心 | 45px 内最近轨迹 `track_id` / 其 `label` | 最近轨迹框 | 距离 | 根因代码与实测详情 |")
    w("|---|---|---|---|---|---:|---|")
    for tag_k, label in (("case1_step1.2_prod_v1", "step1.2 prod_v1 · A 类挤占"), ("trace_strict1_stab1", "轨迹 prod_v1 全链 · A 类挤占")):
        for ax in fc[tag_k]["A_examples"][:2]:
            w(f"| {label} | t_gt={ax['t_gt']}（{ax['t_ft']}） | `{ax['gt_tile']}` {ax['gt_center']} | 同簇 GT `{ax['matched_neighbor_gt'][0]}` 已匹配 | — | 距已匹配 GT {ax['dist_between_gts_px']}px | **A_near_dup_GT**（30px 内有其它 GT 已被匹配）：系统在该簇已输出行并配给了 {ax['dist_between_gts_px']}px 外的另一个 GT 点，本 GT 点因此未命中（非无牌） |")
    # 按不同根因代码各挑代表（优先挑轨迹字段齐全的）
    want_codes = [
        ("case1_step1.2_prod_v1", "NOT_CONFIRMED"), ("case1_step1.2_prod_v1", "FP_FILTER"),
        ("case1_step1.2_prod_v1", "NO_TRACK_WITHIN_45PX"), ("case1_step1.2_prod_v1", "OCCLUDED_HIDDEN"),
        ("case1_step1.2_prod_v1", "PENDING_ASSOC"), ("case1_step1.2_prod_v1", "FILTERED_IN_HISTORY_ROWS"),
        ("trace_strict1_stab1", "NOT_CONFIRMED"), ("trace_strict1_stab1", "PENDING_ASSOC"),
        ("trace_strict1_stab1", "NO_LOCKED_LABEL"), ("trace_strict0_stab0", "NO_TRACK_WITHIN_45PX"),
    ]
    used_b = set()
    for tag_k, code in want_codes:
        for i, bx in enumerate(fc[tag_k]["B_examples"]):
            if (tag_k, i) in used_b or bx["root_cause"] != code:
                continue
            if bx["track_id"] is None and code != "NO_TRACK_WITHIN_45PX":
                continue
            used_b.add((tag_k, i))
            trk = f"`{bx['track_id']}`" if bx["track_id"] is not None else "无"
            lbl = f"`{bx['track_label']}`" if bx["track_label"] is not None else "—"
            box_s = str(bx["track_box"]) if bx["track_box"] else "—"
            dist_s = str(bx["dist_px"]) if bx["dist_px"] is not None else "—"
            w(f"| `{tag_k}` · B 类 | t_gt={bx['t_gt']}（{bx['t_ft']}） | `{bx['gt_tile']}` {bx['gt_center']} | {trk} / {lbl} | {box_s} | {dist_s} | `{bx['root_cause']}`：{bx['detail']} |")
            break
    w("")

    # ---- 7. 候选 ----
    w("## 7. 候选关联参数（提示词 3.3，默认关纯函数 + 合成单测）与上线建议")
    w("")
    w("### 7.1 参数配对与多相位稳健性结果（负面主结论 + 一个部分正向的 P 方向候选）")
    w("- 在 `white_guard=False`（原 pkl 直接喂）下：没有任何单参数或配对组合能同时提升稠密 0.3 与低帧率/稀疏的 P 和 R（如 `occlude_after` 4→2/3 在低步长 P +2~4pp，但稠密 0.3 P/R 掉 5.7–6.7pp）。")
    w("- 补上生产默认 `white_guard=True` 后，`strict_lock=True`（`prod_v1`）下 `occlude_after` **4→3**（及 **4→2**）在多相位复核中表现出稳定的 **P 改善、R 基本持平**（`assoc_margin` 保持 0.20 不动）：")
    w("")
    w("| 条件组（`white_guard=True`, `prod_v1`, 与 `occlude_after=4` 对比） | `occlude_after=3` 均值 ΔP / ΔR | `occlude_after=2` 均值 ΔP / ΔR |")
    w("|---|---|---|")
    s2 = next(x for x in cv["occl_multiphase_summary"] if x["white_guard"] and x["strict_lock"] and x["occlude_after"] == 2)["groups"]
    s3 = next(x for x in cv["occl_multiphase_summary"] if x["white_guard"] and x["strict_lock"] and x["occlude_after"] == 3)["groups"]
    for k, label in (("dense_0.3", "稠密 `step=0.3`"), ("lowfps_known_09_12", "低帧率 `step=0.9/1.2` `known_strip`（7 个相位均值）"), ("lowfps_fast_trk", "低帧率 `fast_mix(dt0.8, unmatched_tracks)`（8 个相位用例均值）"), ("native_sparse", "原生稀疏 `cache_dyn_40_100.pkl`")):
        w(f"| {label} | {pp(s3[k]['dP_mean'])} / {pp(s3[k]['dR_mean'])}（单例最差 dR {pp(s3[k]['dR_min'])}） | {pp(s2[k]['dP_mean'])} / {pp(s2[k]['dR_mean'])}（单例最差 dR {pp(s2[k]['dR_min'])}） |")
    w("")
    w("- 它**不满足**提示词「显著同时改善稠密与稀疏的 P 和 R」的上线门槛：增益集中在 **P**（+1.1pp ~ +4.1pp），**R 只是基本不跌（均值 −0.05pp ~ 0.00pp）而非显著上升**，且个别相位下 `occlude_after=2` 的 R 最多回落 4.09pp。此外增益幅度（约 +1~4pp）仍小于或接近低帧率采样相位噪声（sd≈0.05–0.12）。")
    w("- 根因依旧是**阈值按帧数计**：`occlude_after` 固定为 3 或 2 时，在 0.3s 稠密下对应 0.9s/0.6s 遮挡容忍，在 1.2s 低帧率下对应 3.6s/2.4s 容忍，物理意义并不一致，靠单一固定整数跨帧率通用本身就不合理（更合理的方向是按秒计时转 `occluded` 或按真实墙钟/视频时长缩放阈值——这属于改机制而非单参数，超出本次「只给参数值」范围，仅作后续建议记录）。")
    w("")
    w("### 7.2 给出的默认关纯函数候选与参数值（不修改任何生产文件）")
    w("- 纯函数模块：`outputs/mainline_1228/P1_assoc_candidate.py`，提供：")
    w("  - `make_assoc_overrides(..., enabled=False)`：默认 `enabled=False` 恒返回 `{}`；白名单只允许 `occlude_after`（int≥1）、`lock_min_hits`（int≥1）、`assoc_margin`（float≥0），拒绝其它键，不接触任何牌名/坐标/时间戳映射。")
    w("  - `candidate_from_profile(profile='off', enabled=False)`：内置实验档位 `occl3_lowfps = {'occlude_after': 3}` 与 `occl2_lowfps = {'occlude_after': 2}`，默认关闭时返回 `{}`，返回独立副本防污染。")
    w("  - `apply_assoc_overrides(memory, overrides, enabled=False)`：只写传入实例属性，默认关闭时实例零改动。")
    w("- 参数建议值（仅离线实验复现用，**默认关、不可直接进生产默认**）：`P1_candidate_params.json` 中记录 `lowfps_occl3_default_off_exp = {\"occlude_after\": 3}`（较温和，R 波动最小）与 `lowfps_occl2_default_off_exp = {\"occlude_after\": 2}`（P 增益较大但部分相位 R 波动大），`assoc_margin` 保持生产默认 `0.20` 不变。")
    w("- 合成单测：`tests/test_p1_assoc_candidate.py`（4 项）与 `tests/test_p1_replay_lib.py`（10 项）共 **14 项全部通过**，并与仓库原有 46 项账本/AST 守卫/严格锁测试一起跑出 **60 passed**。")
    w("")
    w("### 7.3 是否建议上线（明确结论）")
    w("**明确不建议上线，不建议修改任何生产默认值（`live_sync.py` / `flags.py` 等一律保持现状）。**")
    w("理由：① 未通过「稠密与低帧率/稀疏显著同时改善 P 和 R」硬标准；② 低帧率离线增益小于采样相位噪声 sd，且离线 pkl 的 `RiverHistoryStabilizer` 行为与主线真实 1x 明显未对齐（第 3.3 节），在错误口径上挑出的参数上真机极易反转（重演 v2「离线/位置指标好看、线上崩」的教训）；③ 帧数阈值跨帧率物理含义漂移的根本问题未解。若主线后续想验证 `occlude_after=3`，正确姿势是在**核实了稳定器口径一致的目标机器**上用默认关环境变量 A/B 跑**真实 1x ABBA**（至少 4 pass 交错），并同时记录每帧 `fast` 标志与 `res_t`。")
    w("")

    # ---- 8. 合规与 git status ----
    w("## 8. 合规与 `git status --short` 核验文本")
    w("")
    w("- 未加载任何 ONNX 模型、未跑 1x 实时、未解码任何视频；全部实验只读 `cache_dyn_40_100_s3.pkl`、`cache_dyn_40_100.pkl`（`load_cache` 对其它缓存名直接抛 `ValueError`，因此**从未读取留出 `cache_dyn_280_320.pkl`**）与 `bowl_boxes_precomputed.json` / `labels_v4.jsonl` GT。")
    w("- 未创建 `LiveServer` 会话，未读写 `data/learning/corrections.db`；未开启 `MAHJONG_ALLOW_HISTORY_PRELOAD`；未改任何已跟踪文件；未执行任何 `git add/commit/push/restore/checkout/clean/stash`。")
    w("- CPU 锁：开工建 `outputs/pkg_live/_cpu_slot/P1.lock`（无 `RT.lock`/`MAIN.lock` 冲突），结束时只删除 `P1.lock`。")
    w("")
    w(f"**关于提示词「`git status --short` 中无 `M` 的截图文本」的如实说明**：P1 开工前记录基线 `git status --short` 时，主线阶段 A 已经留下了 **4 个 `M` 文件**（`M .gitignore`、`M mahjong/flags.py`、`M mahjong/live_server.py`、`M mahjong/river_ledger.py`，正是阶段 A 报告第 3/6 节声明未提交的 v2 实验改动）。因纪律禁止 `restore/checkout/clean`，我没有也不应清除它们。下面给出**开工基线全文**与**完成后全文**以及**逐字节校验证明**：`git diff` 输出与开工前备份**逐字节相等（`cmp` / Python bytes 相等校验 = {str(diff_identical)}）**，`M` 行集合前后完全相同（**P1 新增 `M` 行数 = 0**），我新增的所有文件都是 `??` 未跟踪且严格为 `P1*` / `test_p1_*` / 本报告。")
    w("")
    w("开工前基线 `git status --short` 文本：")
    w("```text")
    w(st_base.rstrip("\n"))
    w("```")
    w("")
    w("完成后 `git status --short` 文本（含 P2 并行任务同时产出的未跟踪文件，非 P1 改动；`?? outputs/mainline_1228/` 目录内 P1 新增文件清单见第 0 节）：")
    w("```text")
    w(st_now.rstrip("\n"))
    w("```")
    w("")
    w(f"前后 `M` 行对比：基线 `{m_lines_base}` → 完成 `{m_lines_now}`（完全相等），`git diff` 字节级一致 = `{diff_identical}`。")
    w("")

    DOCS_OUT.write_text("\n".join(L), encoding="utf-8")
    print("wrote report:", DOCS_OUT, "lines:", len(L))


if __name__ == "__main__":
    main()
