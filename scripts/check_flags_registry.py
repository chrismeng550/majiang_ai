# -*- coding: utf-8 -*-
"""flags 登记检查器（新1 第四轮方案B施工，只读扫描，零生产语义）。

背景
----
2027-01-01 RT 1710 轮发生过 MAHJONG_E2E_BEAT_PROBE 登记行丢失事故（主工作区
共改文件多写者）；第三轮合并监督恢复该行并四线全部落实"追加后立即 git diff
存证"。本脚本把"所有新开关登记 flags.py"纪律程序化：扫描 mahjong/ 生产代码中
消费的 MAHJONG_* 键名，对照 flags.py FLAG_DEFAULTS 登记清单，未登记且未豁免
即报警——漏登记类事故可被守卫拦截。

分类口径（28 个历史存量键，2027-01-01 逐键核对消费形式定稿）
--------------------------------------------------------------
- **参数/模式/路径/标签型（22 键，豁免）**：数值阈值/时长/像素/预算/模式枚举/
  日志目录/用户标签——不是布尔开关，不进 FLAG_DEFAULTS 属历史口径
  （flags.py 模块 docstring 明言"46 处内联 os.environ.get 语义各异，本阶段
  只提供原语与清单，不批量替换调用点"）。
- **布尔开关型（6 键，豁免+历史遗留标注）**：_env_on/_rl_env_flag/
  _history_preload_enabled 封装的 0/1 开关，按纪律本应登记；系登记制推行
  前后遗漏登记的历史存量（含 2026-12-28 架构重构轮遗漏的
  MAHJONG_TILE_LEARNER_FILTER），修改其行为时须补登记。新键不在豁免清单内
  的一律必须登记。

用法
----
    python scripts/check_flags_registry.py            # exit 0=合规 / 1=有未登记开关
    python scripts/check_flags_registry.py --verbose  # 列出全部消费键分类
    python -c "from scripts.check_flags_registry import check"
"""
from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = (ROOT / "mahjong", ROOT / "tools", ROOT / "scripts")
FLAGS_PY = ROOT / "mahjong" / "flags.py"
SELF = Path(__file__).resolve()

# 参数/模式/路径/标签型豁免（22 键）：非布尔语义，历史口径不进 FLAG_DEFAULTS
PARAM_EXEMPT = {
    "MAHJONG_BLIND_SHIFT_PX": "像素阈值参数(_rl_env_float 25.0)",
    "MAHJONG_DISPLAY_TOMBSTONE_GAP": "显示间距参数",
    "MAHJONG_DISPLAY_TOMBSTONE_TTL": "显示时长参数",
    "MAHJONG_EVENT_SHADOW_LOG_DIR": "日志目录路径(Qwen 影子钩子)",
    "MAHJONG_MISS_DECAY_CAP": "衰减上限参数(_rl_env_float 8)",
    "MAHJONG_REID_WINDOW_S": "时间窗参数(秒)",
    "MAHJONG_RIVER_HOLD_MATCH_PX": "像素阈值参数",
    "MAHJONG_RIVER_HOLD_S": "时长参数(秒)",
    "MAHJONG_RIVER_RELINK_PX": "像素阈值参数",
    "MAHJONG_RIVER_RELINK_S": "时长参数(秒)",
    "MAHJONG_STALE_ROW_DIST": "距离阈值参数",
    "MAHJONG_STALE_ROW_MAX_PER_FRAME": "每帧上限参数",
    "MAHJONG_STALE_ROW_MISSES": "计数阈值参数",
    "MAHJONG_STALE_ROW_NEW_HITS": "计数阈值参数",
    "MAHJONG_STRICT_LOCK_V2_AGE_S": "时长参数(秒, 2.0)",
    "MAHJONG_STRICT_LOCK_V2_BUDGET": "预算参数(4)",
    "MAHJONG_STRICT_LOCK_V2_MIN_HITS": "次数阈值参数(6)",
    "MAHJONG_STRICT_LOCK_V2_SHARE": "比例参数(0.55)",
    "MAHJONG_SURGICAL_ANCHOR_PX": "像素阈值参数",
    "MAHJONG_SURGICAL_MIN_CLS_CONF": "置信阈值参数",
    "MAHJONG_NORMAL_TABLE_MODE": "字符串模式枚举(default/wide_once)",
    "MAHJONG_USER_TAG": "用户标签(请求头, 非开关)",
}

# 历史布尔开关豁免：**已清空**（2027-01-01 第六轮——6 个历史开关依大脑指令全部补登记
# flags.py，见 re_flags_r6_eval_del_6reg.patch；此清单保留为空结构以防未来再出现
# 历史遗漏时复用分类）。
LEGACY_BOOL_EXEMPT = {}

# 占位键白名单：**已清空**（MAHJONG_EVAL_PROJECT/EVAL_VIDEO 已依大脑指令从 flags.py
# 删除，僵尸消除；若未来再出现占位型登记键，在此白名单登记并注明理由）。
PLACEHOLDER_EXEMPT = {}
RESERVED_FLAGS = {
    "MAHJONG_F8_HINT_DECAY_SHADOW": "新2 C线合法预留(A级候选生成器接线轮消费,其交付报告已声明)",
}

_EXEMPT = {**PARAM_EXEMPT, **LEGACY_BOOL_EXEMPT}

_KEY_RE = re.compile(r"[\"'](MAHJONG_[A-Z0-9_]+)[\"']")


def _registered_keys() -> set:
    """flags.py FLAG_DEFAULTS 内登记的键（按 '\"KEY\":' 形式提取）。"""
    src = io.open(FLAGS_PY, encoding="utf-8").read()
    return set(re.findall(r'"(MAHJONG_[A-Z0-9_]+)"\s*:', src))


def _consumed_keys() -> dict:
    """扫描 mahjong/ + tools/ + scripts/（排除本脚本与 flags.py 登记侧）消费的键。

    → {键: [文件:行, ...]}
    """
    consumed: dict = {}
    seen = set()
    for scan_dir in SCAN_DIRS:
        for py in sorted(scan_dir.rglob("*.py")):
            rp = py.resolve()
            if rp == FLAGS_PY.resolve() or rp == SELF or rp in seen:
                continue
            if "__pycache__" in py.parts:
                continue
            seen.add(rp)
            rel = str(py.relative_to(ROOT))
            for i, line in enumerate(io.open(py, encoding="utf-8", errors="ignore"), 1):
                # startswith( 元组里的键名前缀是打包/策展过滤用，非开关消费（pack_for_outsider.py:155 实例）
                if "startswith(" in line:
                    continue
                for m in _KEY_RE.finditer(line):
                    consumed.setdefault(m.group(1), []).append(f"{rel}:{i}")
    return consumed


def check(verbose: bool = False) -> dict:
    """主检查：返回 {ok, violations, exempt_param, exempt_legacy, zombies_unclassified,
    placeholder, reserved, registered_n, consumed_n}。

    两个方向的检查：
    - 未登记消费键（violations）：消费了但 flags.py 没登记、也不在豁免清单 → FAIL；
    - 僵尸登记键（zombies_unclassified）：登记了但全扫描范围零消费、又不在
      占位/预留白名单 → FAIL（防"登记了没人用"的静默腐烂）。
    """
    registered = _registered_keys()
    consumed = _consumed_keys()
    violations = {}
    exempt_param = {}
    exempt_legacy = {}
    for key, locs in consumed.items():
        if key in registered:
            continue
        if key in LEGACY_BOOL_EXEMPT:
            exempt_legacy[key] = locs
        elif key in PARAM_EXEMPT:
            exempt_param[key] = locs
        else:
            violations[key] = locs
    # 僵尸方向：登记了但扫描范围零消费
    unclassified_zombies = sorted(
        k for k in registered - set(consumed)
        if k not in PLACEHOLDER_EXEMPT and k not in RESERVED_FLAGS
    )
    placeholder = sorted(k for k in registered - set(consumed) if k in PLACEHOLDER_EXEMPT)
    reserved = sorted(k for k in registered - set(consumed) if k in RESERVED_FLAGS)
    result = {
        "ok": not violations and not unclassified_zombies,
        "violations": {k: v[:3] for k, v in sorted(violations.items())},
        "zombies_unclassified": unclassified_zombies,
        "placeholder": placeholder,
        "reserved": reserved,
        "exempt_param": sorted(exempt_param),
        "exempt_legacy": sorted(exempt_legacy),
        "registered_n": len(registered),
        "consumed_n": len(consumed),
    }
    if verbose:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    return result


def main(argv: list) -> int:
    verbose = "--verbose" in argv or "-v" in argv
    as_json = "--json" in argv
    result = check(verbose=False)
    if as_json or verbose:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    else:
        print(f"registered={result['registered_n']} consumed={result['consumed_n']} "
              f"exempt_param={len(result['exempt_param'])} "
              f"exempt_legacy={len(result['exempt_legacy'])} "
              f"placeholder={len(result['placeholder'])} "
              f"reserved={len(result['reserved'])} "
              f"violations={len(result['violations'])} "
              f"zombies_unclassified={len(result['zombies_unclassified'])}")
        for key, locs in result["violations"].items():
            print(f"  [FAIL] 未登记开关 {key} @ {', '.join(locs)}")
        for key in result["zombies_unclassified"]:
            print(f"  [FAIL] 僵尸登记键（零消费且未列占位/预留白名单）: {key}")
        if result["ok"]:
            print("OK: 未登记且未豁免的 MAHJONG_* 键为 0；僵尸键均在白名单内")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
