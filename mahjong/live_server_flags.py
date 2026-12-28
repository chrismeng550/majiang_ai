# -*- coding: utf-8 -*-
"""实时服务本地开关/判定辅助函数（SERVER_arch 等价拆分）。

所有内部跨模块调用统一经 ``_LS.<name>`` 运行时解析，保证对 live_server 属性的
monkeypatch 透明（与 RT_arch 既有约定一致）；本模块顶层只取 live_server 模块对象，双向 import 安全。
"""
from __future__ import annotations

import os
from typing import Any

from . import live_server as _LS
from .capabilities import runtime_config_from_env


def _fast_bucket_fix_enabled() -> bool:
    """RT_r6 候选：fast 判定去掉"整秒桶 last_bucket 截断"这一路（默认关，MAHJONG_FAST_BUCKET_FIX=1 开）。
    该路用 int(run_t) 截断，上一帧小数偏大时下一帧跨整秒会让 run_t-last_bucket 虚高 ~1s，
    在 worker 并未真正落后（run_t-last_t_seen 很小）时误触发 fast。开启后仅用真实间隔 + chase 判定。"""
    from .river_live_preset import tls_ov_get as _tls_ov
    return str(_tls_ov("MAHJONG_FAST_BUCKET_FIX") or "0").strip().lower() not in ("0", "false", "off", "no", "")

def _live_turn_recovery_enabled() -> bool:
    """动态/实时链路是否启用轮转链自洽恢复（默认开；MAHJONG_LIVE_TURN_RECOVERY=0 一键回退 P0 语义）。"""
    raw = str(os.environ.get("MAHJONG_LIVE_TURN_RECOVERY", "1")).strip().lower()
    return raw not in ("0", "false", "off", "no", "")


def _live_tracking_enabled() -> bool:
    """动态/实时链路是否启用抗重复框 / 自动解除假碰撞 / 长期副露扫描（默认开；MAHJONG_LIVE_TRACKING=0 回退）。"""
    raw = str(os.environ.get("MAHJONG_LIVE_TRACKING", "1")).strip().lower()
    return raw not in ("0", "false", "off", "no", "")


def _lock_recheck_budget() -> int:
    """动态链路每帧对已锁定牌做分类复核的预算（张数）：0=关闭（默认，已锁定死牌不再重新识别）。
    2026-12-27 用户指令：打过的牌锁名后不再每次实时识别改牌名；实验需要间歇复核可显式设 MAHJONG_LOCK_RECHECK>0。"""
    raw = str(os.environ.get("MAHJONG_LOCK_RECHECK", "0")).strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 4


def _row_box_current() -> bool:
    """输出行坐标用最近一帧匹配到的检测框（默认开），而不是落定时冻结的旧框；
    MAHJONG_ROW_BOX=settled 一键回退旧行为。"""
    raw = str(os.environ.get("MAHJONG_ROW_BOX", "current")).strip().lower()
    return raw not in ("settled", "0", "false", "off", "no")


def _refresh_moved_enabled() -> bool:
    """稳定错名刷新是否也作用于“曾经被推动过(moved)”的轨迹（默认开）；MAHJONG_REFRESH_MOVED=0 回退。"""
    raw = str(os.environ.get("MAHJONG_REFRESH_MOVED", "1")).strip().lower()
    return raw not in ("0", "false", "off", "no")


def _strong_refresh_enabled() -> bool:
    """R8-P1b：分类强证据（cls_conf>=0.90 且检测标签同向）单帧即可刷新锁定牌名（默认开）；
    MAHJONG_STRONG_REFRESH=0 回退为“连续两帧才刷新”。"""
    raw = str(os.environ.get("MAHJONG_STRONG_REFRESH", "1")).strip().lower()
    return raw not in ("0", "false", "off", "no")


def _tentative_min_conf() -> float:
    """R8-P1b：只看到一帧的新牌（tentative）在检测置信度达到该值时也输出到可见行（默认 0.30）。
    旧行为把它们整帧隐藏（=1.0 等效关闭），导致每张新打出的牌要等下一帧（~1s）才出现。"""
    raw = str(os.environ.get("MAHJONG_TENTATIVE_MIN", "0.30")).strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 0.30

def _env_flag(name: str, default: str = "1") -> bool:
    return _LS.env_flag(name, default)


def _history_preload_enabled(flag: str) -> bool:
    """历史预存数据注入实时识别的总闸 + 分开关（全部默认关）。

    铁律：实时识别只使用当前视频帧的真实模型输出与本次会话内产生的实时状态，
    严禁把历史 marks / corrections / 已保存识别回放 / 外观学习样本按时间或位置预写进当前画面。
    需要离线/专项实验时须显式同时设置 MAHJONG_ALLOW_HISTORY_PRELOAD=1 与对应分开关=1。
    """
    if not _LS._env_flag("MAHJONG_ALLOW_HISTORY_PRELOAD", "0"):
        return False
    return _LS._env_flag(flag, "0")


def _owner_enabled_default() -> bool:
    """归属（谁打的）功能默认值：受用户等级硬顶约束（默认 BASIC 初级版 → 恒为 False）。

    - 初级版（缺省）：即使设了 ``MAHJONG_OWNER_ENABLED=1`` 也不开归属（未授权功能不越权）；
    - 中级及以上（``MAHJONG_USER_TIER=intermediate/advanced/admin`` 或 ``MAHJONG_USER_LEVEL>=2``）：
      仍按 ``MAHJONG_OWNER_ENABLED=1`` 决定出厂默认（缺省关，可在 HUD 手动开）。
    """
    return runtime_config_from_env().hud_owner_enabled()


# （RT_arch R5：`_origin_v2_enabled` 及其上方注释逐字搬至 live_origin.py，live_server re-export 原名）


def _play_dense_enabled() -> bool:
    """播放态是否在出牌瞬间追拍 1~2 帧（默认开；MAHJONG_PLAY_DENSE=0 回退“只在暂停补帧”）。"""
    return _LS._env_flag("MAHJONG_PLAY_DENSE")

def _is_new_discard_row(row: Any, t: float) -> bool:
    """本帧新出现在桌面的出牌轨迹（非副露/未被拿走/非副露带）：追拍与 origin 回填的候选。"""
    try:
        if not isinstance(row, dict) or row.get("meld") or row.get("claimed"):
            return False
        if str(row.get("zone_source") or "") == "meld_zone":
            return False
        return abs(float(row.get("first_t") or -1e9) - float(t)) <= 0.06
    except (TypeError, ValueError):
        return False


def _has_new_discard_track(res: Any, t: float) -> bool:
    """本帧结果里是否有“刚出现的新出牌轨迹”（追拍触发条件，与 _is_new_discard_row 同判定）。"""
    try:
        return any(_is_new_discard_row(r, t) for r in ((res or {}).get("table_tracks") or []))
    except Exception:
        return False

def _ov_flag_tail(record: Any, name: str, default: str = "0") -> bool:
    from .river_live_preset import ov_flag
    return ov_flag(record, name, default)
