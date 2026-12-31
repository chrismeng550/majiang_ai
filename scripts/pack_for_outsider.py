# -*- coding: utf-8 -*-
"""外援参考包打包（一次性工具）。

目标：把"能让外援看懂整个项目 + 复现核心结论"的最小可信集合打成 ZIP。
纳入：全部生产代码 mahjong/、全部测试 tests/、全部文档 docs/、config/scripts/入口脚本、
      关键离线缓存（仅稠密+稀疏两枚）、各交接轮 report/json/脚本、真机影子与 diag 证据。
剔除：__pycache__ / .pytest* / _pt_* / .venv / *.bak* / 原始 raw dump / 视频与帧 /
      models 二进制（见 models/README.md 下载方式）/ 学习库 corrections.db / 留出缓存 280_320。
"""
from __future__ import annotations

import fnmatch
import os
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "_外援包_stage"
import datetime as _dt
_STAMP = _dt.datetime.now().strftime("%Y%m%d_%H%M")
ZIP_PATH = ROOT / f"mahjong_ai_最新进度包_{_STAMP}.zip"

EXCLUDE_PARTS = {".venv", "venv", "__pycache__", ".git", ".workbuddy-ai", ".workbuddy",
                 ".vscode", ".idea", ".pytest_cache", "node_modules", "dist", "build"}
EXCLUDE_PATTERNS = [
    "*.bak*", "*.tmp", "*.log", "*.mp4", "*.avi", "*.mov", "*.onnx", "*.pt", "*.pth",
    "*.engine", "*.tflite", "*.pyc", "*.lock",
]

# 目录名黑名单（任何层级的路径片段命中即整支剔除）
EXCLUDE_PART_PREFIXES = ("_pt", ".pytest", "frames", "probe")

# 目录级白名单（相对路径前缀）
INCLUDE_DIRS = [
    "mahjong", "tests", "docs", "config", "scripts",
    "data/diagnostics", "data/rules", "data/games", "data/samples",
]
# data 下的零散小文件
INCLUDE_DATA_FILES = ["data/config.json"]

# 证据：逐轮白名单（只收 report/md/json/py/txt，且跳过 _pt_/.pytest 目录）
EVIDENCE_DIRS = [
    "outputs/pkg_live",
    "outputs/handoff_1226", "outputs/handoff_1229", "outputs/handoff_1230", "outputs/handoff_1231",
    "outputs/handoff_1300", "outputs/handoff_1310", "outputs/handoff_1340", "outputs/handoff_1350",
    "outputs/handoff_1360", "outputs/handoff_1370", "outputs/handoff_1380",
    "outputs/handoff_1390", "outputs/handoff_1400", "outputs/handoff_1500",
    "outputs/handoff_1510", "outputs/handoff_1600", "outputs/handoff_1610",
]
EVIDENCE_FILE_EXT = {".md", ".json", ".py", ".txt", ".pkl", ".csv"}
# 证据目录内额外排除的巨型 raw 子目录
EVIDENCE_SKIP_DIRS = {
    "outputs/pkg_live/main_rt_deadledger_ab_raw", "outputs/pkg_live/rt_r5_raw",
    "outputs/pkg_live/rt_r6_raw", "outputs/pkg_live/main_rt_handskip_raw",
    "outputs/pkg_live/frames", "outputs/pkg_live/model_c3_samples",
    "outputs/handoff_1226/frames", "outputs/handoff_1229/frames", "outputs/handoff_1230/frames",
}
# 明确禁收：留出段评测缓存（红线）与学习库
HARD_FORBIDDEN = ["cache_dyn_280_320", "corrections.db", "data/learning", "data/uploads"]
# 明确禁收的超大 bench json（对结论无必要）
BIG_JSON_SKIP = {"bench_main_afl08.json", "bench_white_off.json", "eval_dynamic_ab_280_320.json"}

ROOT_FILES = ["README.md", "app.py", "requirements.txt", "start_workbench.bat",
              "start_cpu_fast_workbench.bat", "start_cpu_fast_glasses.bat", "pull_latest.bat",
              "push_code.bat", ".gitignore", "models/README.md"]


def excluded(name: str) -> bool:
    if name in EXCLUDE_PARTS:
        return True
    return any(fnmatch.fnmatch(name, p) for p in EXCLUDE_PATTERNS)


def hard_forbidden(rel: str) -> bool:
    return any(f in rel for f in HARD_FORBIDDEN)


def main() -> int:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    n_files = 0
    n_skip = 0

    def copy_one(src: Path, rel: str) -> None:
        nonlocal n_files
        dst = STAGE / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        n_files += 1

    def walk_dir(base: str, allow_ext: set[str] | None) -> None:
        nonlocal n_skip
        d = ROOT / base
        if not d.exists():
            print(f"  (缺失: {base})")
            return
        for src in d.rglob("*"):
            rel = src.relative_to(ROOT).as_posix()
            parts = rel.split("/")
            if any(p in EXCLUDE_PARTS for p in parts):
                n_skip += 1
                continue
            if any(p.startswith(EXCLUDE_PART_PREFIXES) for p in parts):
                n_skip += 1
                continue
            if any(rel.startswith(s) for s in EVIDENCE_SKIP_DIRS):
                n_skip += 1
                continue
            if hard_forbidden(rel):
                print(f"  [硬禁收] {rel}")
                n_skip += 1
                continue
            if src.is_dir():
                continue
            if allow_ext is not None and src.suffix.lower() not in allow_ext:
                n_skip += 1
                continue
            if src.name in BIG_JSON_SKIP:
                n_skip += 1
                continue
            if excluded(src.name):
                n_skip += 1
                continue
            if src.stat().st_size > 8_000_000:
                print(f"  [超大跳过] {rel} ({src.stat().st_size//1024}KB)")
                n_skip += 1
                continue
            copy_one(src, rel)

    for base in INCLUDE_DIRS:
        walk_dir(base, None)
    for base in EVIDENCE_DIRS:
        walk_dir(base, EVIDENCE_FILE_EXT)
    for rel in INCLUDE_DATA_FILES + ROOT_FILES:
        src = ROOT / rel
        if src.exists():
            copy_one(src, rel)

    # 写一份"这包是什么"的入口说明
    (STAGE / "给外援的说明_先读我.md").write_text(READ_ME + READ_ME_1610_ADDENDUM, encoding="utf-8")

    # 生成变更清单 + 在途代码状态（供外援核对冻结面）
    import subprocess as sp
    head = sp.run(["git", "log", "-1", "--format=%H|%ci|%s"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    status = sp.run(["git", "status", "--short", "mahjong", "tests"], capture_output=True, text=True, cwd=ROOT).stdout
    diff_m = sp.run(["git", "diff", "HEAD", "--", "mahjong", "tests"], capture_output=True, text=True, cwd=ROOT).stdout
    from pathlib import Path as _P
    import sys as _s
    if str(ROOT) not in _s.path:
        _s.path.insert(0, str(ROOT))
    from mahjong.flags import FLAG_DEFAULTS  # noqa: E402
    on = {k: v for k, v in FLAG_DEFAULTS.items() if str(v).strip() not in ("0", "")}
    newoff = {k: v for k, v in FLAG_DEFAULTS.items() if k.startswith(("MAHJONG_MELD_LEDGER", "MAHJONG_MELD_GANG", "MAHJONG_CLAIM_TOMBSTONE", "MAHJONG_KNOWN_SUPPLY"))}
    chg = [
        "# 变更清单（相对 git HEAD 与上次包 16:17）", "",
        f"- 打包时间：{_STAMP}　代码版本 HEAD={head}",
        "- 工作区在途（未 commit，属冻结面，外援请以只读心态看）：", status or "(无)",
        f"- 在途 diff 行数：{len(diff_m.splitlines())}（全文见 CHANGE_diff_head_to_worktree.patch）",
        "- 生产默认开关键开关状态：",
        f"  * 本轮新增/相关开关（全部默认 0=关）：{newoff}",
        f"  * 全登记表默认开的开关共 {len(on)} 枚（多为长期稳定功能项），完整表见 mahjong/flags.py FLAG_DEFAULTS",
        "- 上次包（mahjong_ai_外援参考包_20261231.zip，16:17 快照）到本包的代码净变化："
        " mahjong/tm_melds.py +95（DD1610 账本，冻结）、mahjong/flags.py +2、tests/test_meld_ledger_1610.py 新增；"
        "live_server/tm_history/tm_state 与上次包逐字节一致（diff=0）。",
        "- 留出段说明：cache_dyn_280_320.pkl 未打包且禁止读取（红线）；"
        "包内 outputs/pkg_live/cache_dyn_40_100_s3.pkl（稠密）与 cache_dyn_40_100.pkl（稀疏）为可复现离线基准。",
    ]
    (STAGE / "CHANGE_变更清单.md").write_text("\n".join(chg), encoding="utf-8")
    (STAGE / "CHANGE_diff_head_to_worktree.patch").write_text(diff_m, encoding="utf-8")

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for src in STAGE.rglob("*"):
            if src.is_file():
                z.write(src, src.relative_to(STAGE).as_posix())

    print(f"\n纳入文件: {n_files}  剔除条目: {n_skip}")
    print(f"ZIP: {ZIP_PATH}  大小 {ZIP_PATH.stat().st_size/1024/1024:.1f} MB")
    return 0


READ_ME = """# mahjong_ai 外援参考包 —— 先读我（2026-12-31）

## 项目是什么
实时麻将视觉辅助（智能眼镜 / 第一视角视频）。技术栈：Python 3.12 + OpenCV + ONNX Runtime
（目标检测 + 牌名分类两个 ONNX 模型，二进制未打包，下载方式见 models/README.md）+ FastAPI
（眼镜端轮询）+ Streamlit 工作台。核心子系统：
- mahjong/vision_*.py      抽帧、检测、分类
- mahjong/table_memory*.py 桌面状态记忆（牌轨迹、归属判定、副露识别）← 本次问题主要在这
- mahjong/live_server.py   实时会话主循环（眼镜轮询接口）
- mahjong/dead_ledger*.py  死牌/牌河账本
- mahjong/flags.py         全部实验开关的默认值登记表（新开关一律默认 0 = 零行为变化）
- tests/                   1705 个测试，含架构守卫测试（AST 逐字钉死关键函数体）

## 怎么跑
pip install -r requirements.txt
pytest tests -q            # 基线 1705 passed, 3 skipped（已知 4 个跨秒竞态 flaky，见下）
python app.py              # Streamlit 工作台

## 我们在解决什么问题（按用户目标）
北极星：**每一张打出去的牌都必须有一笔明确的账**（R1–R5，全文见
docs/目标_归属守恒原子状态_20261231.md）：
- 已识别归属 + 显式"未识别" + 进行中 = 打牌总数，不许静默丢失；
- 被吃/碰/明杠拿走的牌仍算打出者的账（牌被拿走到副牌也算打过）；
- 碰/吃/明杠只算 1 张打牌（归打出者），暗杠/加杠算 0 张；
- 副露本身必须能归属到执行玩家。
同时两条硬指标：**归属识别率真机 ≥80%**、画面闪烁（同一张牌重复识别/忽隐忽现）显著下降。

## 卡在哪里（希望外援重点看的，按阻塞程度排序）

**卡点 1（最大）：归属的"硬证据"太稀，判定实际靠轮转猜测。**
现状实测：归属来源分布里 `turn`（轮转猜测）占绝对多数（各真机趟 553–2666 行），
硬证据 `hand`（从手牌消失推断打出者）只有 40–156 行。
真机 ABBA 实验（4 趟视频，60–160s）：跨趟归属一致率 关=18%、开=34%，
差 15.9pp **落在同臂噪声 ±15.6pp 内不可定论**；且开开关会"剧透"错牌名
（100 秒内 3 次，其中 1 次提前 2.9 秒显示错误牌名）→ 开关维持默认关。
离线锚槽率 4.9%，真机只有 2.2%，验收线要求 ≥15%。
问题：HandStabilizer 召回上界太低（漏检主因 pending 状态被打断 68 次 + multi_change 132 次）。
求助点：手牌变化的稳定推断有没有更好的做法（时序建模/多帧投票/手牌先验）？

**卡点 2：提速与正确率不可兼得，"记忆复用"路径已证伪。**
known_boxes 跳复核机制：真机命中率 64.3%，未命中 309 行里 78% 是供给不足（牌在原位但被
资格过滤踢出）。尝试放宽资格（misses 2→3）后：命中率 +1.2~2.6pp，但新增 336 次"吞并"里
**240 次（71.4%）是检测标签≠锁定牌名的高危吞并**（8万被2万框吞、北风被南风吞…），
一个段判对率 +5.96pp 同时召回 −6.67pp、牌序倒序 +80 → 门禁 FAIL，已归档默认关。
帧耗时节省实测只有 1.6~1.9ms/帧（理论预估 25ms 落空）。
求助点：有没有更稳的"位置记忆复用"方案（例如带不确定度的匹配、只跳低风险复核）？

**卡点 3：闪烁真凶已定位，但内部所有提速旋钮已试完并全部关门。**
闪烁主因是处理帧率 dt 中位 0.78 秒（不是识别错）。前端轮询已提频（380→300ms、900→500ms）。
视图保留家族 14 项改动全部证伪。
最后两个未试旋钮刚刚都试过并 FAIL：
- 放宽 known 资格（卡点 2）→ FAIL 归档；
- **给复核加预算 budget 1/2/4 扫描**（`outputs/handoff_1610/RT/report.md` + `recheck_budget_scan.json`，
  三缓存 × 三档）→ **九格无一"三缓存全过"**：budget=1 稠密段 dP−1.55pp/dR−2.89pp；
  budget=2 order_inv +8/+52；budget=4 稠密段 dP−2.03pp/dR−6.11pp。
  而且复核每开一档，known 池就缩水（命中率 76.7%/75.0%/57.3% → 36.7%/65.3%/24.2%），
  省时与正确率直接对冲。
→ **结论：现有"检测→复核→记忆"框架内的调参空间已穷尽。要再快，需要结构性新方案，不是调参。**
这是最希望外援出主意的地方。

**卡点 4：副露/杠的账不完整。**
- 被吃碰拿走的牌：TableMemory 内部有账（claimed_by/from_player），但牌河视图静默消失；
- **暗杠/加杠在实时链路完全识别不出来**（识别层只认明杠，因为扣着的 4 张不进检测）；
- 副露"这张牌是谁打的"（from_player）稀疏段只有 33% 查得回；
- 已实证 from_player 对错完全由弃牌轨迹的证据质量决定：有 hand 锚→记对，纯轮转→记错
  （同一个 peng 白板，两种喂法分别得出"下家"（对）和"上家"（错））。

## 关键数字与证据在哪
- docs/目标_归属守恒原子状态_20261231.md          验收口径 R1–R5 + 指标
- docs/主线自动审阅日志_20261231.md               全部裁决记录（含 FAIL 与勘误）
- docs/进度简报.md                                用户版大白话进展（每轮追加）
- outputs/handoff_1510/RT/                        K1 保守档 FAIL 全套数据（swallow 明细）
- outputs/handoff_1510/DD/                        打牌↔副露解剖 + meld_ledger_design_1510.md（接线设计稿）
- outputs/handoff_1510/MAIN/recheck_rt_dd_1510.py + _result.json   主线独立复算（含 from_player 打架裁定）
- outputs/handoff_1500/MAIN/label_hint_1x_abba.py + _result.json   真机 4 趟 ABBA 实验（含"seq 会漂移"的口径教训）
- outputs/handoff_1600/GEMMA/                     守恒最小接线（漏网计数 / 牌河墓碑 / 对账工具）
- outputs/handoff_1610/RT/                          复核预算扫描 FAIL 全套（提速线穷尽的证据）
- outputs/handoff_1610/MAIN/realmachine_conservation_first_table.json  真机守恒首表（429 槽，99.5% 有账，2 笔静默）
- outputs/pkg_live/cache_dyn_40_100_s3.pkl / cache_dyn_40_100.pkl    可复现离线基准（稠密/稀疏）

## 必须知道的坑（避免外援白干）
1. **禁读 outputs/pkg_live/cache_dyn_280_320.pkl**（留出段，未在包内也不要去别处找）。
2. 新开关必须默认 0（默认关 = 逐字节零行为变化），登记进 mahjong/flags.py FLAG_DEFAULTS。
3. 架构守卫测试用 AST 逐字钉死关键函数体；改这些函数要"钉新基准，不放宽断言"。
4. 已知 flaky 四件套（跨秒计时竞态，单跑必过）：
   test_live_time_grid::test_target_stop_no_duplicate_grid_point、
   test_edge_link::test_14_script_cli_smoke_mock、
   test_rt_arch_correct::test_import_order_subprocess、
   test_live_arch_guards::test_representative_api_outputs_bit_identical_to_presplit
5. 跨真机趟对齐必须用 **（牌名, 首次出现时刻 ±2s）**，**不能用 seq 编号**（seq 跨趟会漂移）。
6. 测试构造纪律：喂 discard 之前必须先让 `_deal_t` 发生；喂 discard 帧要把基锚牌留在桌面。

## 想请外援回答的具体问题
A. 卡点 1：手牌→打牌归属的稳定推断，有没有比"检测手牌数量变化 + pending 确认"更可靠的算法？
   （约束：只有眼镜视角的帧序列，看不到别人手牌，只能看到自己手牌区域 + 桌面）
B. 卡点 2/3：帧耗时 ~780ms 的处理链里，哪些环节最值得优化？有没有办法在不降低正确率的前提下
   减少重复检测（现在 known 复用已证伪）？
C. 卡点 4：暗杠/加杠在没有手牌完整可见的前提下，有哪些可行的间接证据组合？
D. 整体：这套"每牌一账"的记账结构，有没有更简洁可靠的建模（现有 TableMemory + DeadLedger 两本账无 id 关联）？
"""

READ_ME_1610_ADDENDUM = """

---

# 本轮增量（1610 轮，打包时间 2026-12-31 17:20，代码基线 git HEAD=729ec43 + 工作区在途 3 文件）

## 你上次报告之后发生了什么
1. **主线已对你的报告逐项裁决完毕**：全文见包内 `docs/主线裁决_外援报告_20261231.md`。
   §1 八项数字口径修正**全部同意**（"meta 跨趟合并 bug"与"5/相位落定 2/相位"两项主线未定位到出处，标存疑）；
   结构判断（三层压在逐帧判定）同意；A/D 修改后采纳、B 采纳为 P0、C 后置 P3。
2. **DS 红队交付**（`outputs/handoff_1400/DS/report.md`，16:14）：坐实 hand 锚链 6 个真 bug——
   F1 `_hint_active` 无时间下界（负时间差也激活）；F2 发牌帧同帧 hint 被 predeal 旧轨迹偷走；
   F3 手动改手牌后 v2 HandEvidenceTracker 不 reset → 产假 discard 误删真手牌；
   F4 连续两帧 discard 第二帧无条件覆盖第一帧牌名；F5 turn_certain override 定锚不消费 hint（残留跨帧）；
   F6 meld override 与 hint 同帧冲突 hint 不消费。附 27 探针 + `adversarial_hand_anchor_tests.py`（可直接 pytest 复现）。
   你的"逐帧当场判定是病根"论获得六个独立实锤。
3. **RT 复核预算扫描**（`outputs/handoff_1610/RT/`，16:12）：budget 1/2/4 × 三缓存**九格全 FAIL**。
   复核每开一档 known 池缩水（76.7/75/57.3% → 36.7/65.3/24.2%），省时与正确率直接对冲。
   → 你报告 §卡点3 的判断被补全：**现有框架内调参空间正式穷尽，三条路全部关门**。
4. **GEMMA 真机内部账本首翻**（`outputs/handoff_1610/GEMMA/`，16:48）：真机两趟（60–160s×2）
   副露 6+9 组，from_player 填写率 **0% / 33%**；被吸收弃牌 claimed 保账 4/4=100%（另一趟 0 样本——
   上游 claimed 标记本身跨趟不稳）；tentative_dropped 2/2 且全部无牌名；跨趟归属一致率 **0.5333**
   （已按你认可的"牌名+时刻"对齐口径）。
5. **DD meld_ledger 账本层接线**（`outputs/handoff_1610/DD/`，16:59）：meld_ledger_rows() 三类账行
   （river/absorbed/meld_member）+ 10 用例。**但主线核实你报告的纪律问题属实并加重，本轮冻结未入库**：
   吸收字段无条件写入 mem.melds（`tm_melds.py:539-562`），而 `live_server.py:1210` 把 meld 字典
   直接序列化进眼镜 API payload → 开关 0 时 `res["melds"]` 输出形状已变；
   `discard_kept = prev is not None` 会把 meld_visual 路（弃牌未跟踪）的副露记成 0 笔——
   本身制造 R1 静默丢失。修复判据已写进裁决文件 §3。**包内代码含这个在途半成品，请以只读心态看，别当已定稿。**

## 最新数字基线（全部有包内出处）
- 全量测试：1715 passed / 3 skipped（主线独立复跑 17:11，含 DD 10 用例——注意测试绿不等于上表纪律问题不存在，测试没覆盖 API 输出面）。
- 真机守恒首表：429 槽 99.5% 有标、2 笔静默（`outputs/handoff_1610/MAIN/realmachine_conservation_first_table.json`）——**没有 GT，这个 99.5% 只是"已建槽有标签"**。
- 真机副露 from_player 0%/33%、跨趟一致率 0.5333（`outputs/handoff_1610/GEMMA/realmachine_meld_audit.json`）。
- 复核扫描九格 FAIL（`outputs/handoff_1610/RT/recheck_budget_scan.json`）。

## 这次希望外援重点看什么（按优先级）
1. **P0 profiling 方案**：780ms 端到端 dt 的拆段设计——包内 `mahjong/live_server.py` `_auto_worker`/`live_worker` 是执行链，哪些点埋计时最合理、离线影子趟怎么对齐真机节拍，请直接给方案。
2. **事件层落地形态**（你上次的 A+D 合并）：主线已同意方向、定了判据（本家召回、锚覆盖、错锚≤5%、GT+10pp）。请基于包内 TableMemory/DeadLedger 现状给出**最小可跑的影子数据结构与重放管线**（不改生产）。
3. **DS 6 bug 的修复方案审阅**：F1-F6 修复方向主线已写在裁决 §3/P0-3，请检查有没有漏网的边界（尤其 F2 发牌时序、F3 与 hand_lock 三方同步）。
4. **GT 标注协议**：60–160s 段人工真值怎么标最省（字段、粒度、歧义处理），主线想做"半自动预标+人工校对"。

## 已知问题与 FAIL 清单（不只好消息）
- 已知 FAIL：K1 保守档（1510）、复核预算（1610）、视图保留 14 项、LABEL_HINT 放量、候选 2 pending 双证据（1500）——证据位置见裁决文件 §5"不再做清单"。
- 在途未决：DS F7/F8 需真机量化；GEMMA pass0 claimed=0 样本（采集漂移）；DD 修复三判据未完成；
  hand 锚链修复未开工（等你确认）；GT 不存在；两级显示产品决策未定。
- 已知 flaky 测试四件套（跨秒竞态，单跑必过）：见上文"必须知道的坑"第 4 条。

## 本包相对上次包（16:17）的变更
- `mahjong/tm_melds.py` +95 行（DD1610 账本接线，**冻结在途**）；`mahjong/flags.py` +2 开关（均默认 0）；
- 新增 `tests/test_meld_ledger_1610.py`（10 用例）；
- docs 新增：`主线裁决_外援报告_20261231.md`、1610 任务书 3 份、审阅日志 r28-r30 段、进度简报增量；
- outputs 新增：`handoff_1610/{RT,DD,GEMMA,MAIN}` 全套交付与证据；
- 上次包被指出含半成品的问题已如实保留在包内并显著标注（不再重蹈：这次用 17:19 工作区快照并列出全部在途文件）。
"""

if __name__ == "__main__":
    raise SystemExit(main())
