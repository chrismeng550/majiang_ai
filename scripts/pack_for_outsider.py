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
ZIP_PATH = ROOT / "mahjong_ai_外援参考包_20261231.zip"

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
    (STAGE / "给外援的说明_先读我.md").write_text(READ_ME, encoding="utf-8")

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

if __name__ == "__main__":
    raise SystemExit(main())
