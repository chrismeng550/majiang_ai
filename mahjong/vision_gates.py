"""感知层门控 / 抑制 / 分区纯函数（PERC_arch 第二步）。

从 mahjong/vision_auto.py 逐字搬入；不改任何 os.environ 默认值与解析语义。
tile_gate 相对惰性 import 保持原样（同属 mahjong 包）。
CLS_ORDER / TABLE_TRUST_CONF / class_to_tile 由 vision_auto 单一来源在模块末尾延迟导入，
避免循环导入并让 _perc_rot4_needed 函数体逐字不变。
vision_auto.py 显式 import + re-export，保持所有 import 路径与签名不变。
"""
from __future__ import annotations

import os
from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------- 门控依赖常量（单一来源）


TABLE_GHOST_WHITE_DET_CONF = 0.40
TABLE_GHOST_WHITE_SHARPNESS = 150.0


def is_ghost_white_row(
    row: Mapping[str, Any],
    *,
    det_conf_max: float = TABLE_GHOST_WHITE_DET_CONF,
    sharpness_max: float = TABLE_GHOST_WHITE_SHARPNESS,
) -> bool:
    """是否为“幽灵白板”候选行：判白板 + 检测置信度低 + 框内几乎无纹理。

    依据（缓存 40–100 稠密 201 帧）：非 GT 白板行 204 个中命中 48 个（多为白色侧壁/筹码/牌背误认），
    GT 白板正确项 0 误伤；280–320 非 GT 白板 12 个命中 6 个、GT 白板 0 个。
    """
    if str(row.get("tile") or "") != "白板":
        return False
    dc = float(row.get("det_conf") if row.get("det_conf") is not None else (row.get("conf") or 0.0))
    sharp = float(row.get("sharpness") or 0.0)
    return dc < float(det_conf_max) and sharp < float(sharpness_max)


def withhold_ghost_white_rows(
    rows: list[dict[str, Any]],
    *,
    det_conf_max: float = TABLE_GHOST_WHITE_DET_CONF,
    sharpness_max: float = TABLE_GHOST_WHITE_SHARPNESS,
    reason: str = "low_conf_low_texture_white",
) -> int:
    """原地把幽灵白板行的牌名改成 ``'?'``（位置框保留给跟踪保活，原判名记 ``candidate_tile``）。

    返回改写的行数。调用方需自行重排行顺序（conf 可能不变，但 tile 变了）。
    """
    n = 0
    for r in rows:
        if is_ghost_white_row(r, det_conf_max=det_conf_max, sharpness_max=sharpness_max):
            r["candidate_tile"] = "白板"
            r["withhold_reason"] = reason
            r["tile"] = "?"
            r["vis_state"] = "side"
            r["readable"] = False
            r["cls_top3"] = list(r.get("class_top3") or [])
            n += 1
    return n


def _perc_fast1_gate() -> bool:
    """C2 候选：收紧 fast 帧单方向分类复核的覆盖条件（默认关，MAHJONG_PERC_FAST1_GATE=1 开）。"""
    return str(os.environ.get("MAHJONG_PERC_FAST1_GATE", "0")).strip().lower() not in ("0", "false", "off", "no", "")


def _perc_fast1_accept(det_tile: str, cls_tile: str, cls_conf: float) -> bool:
    """单方向复核只有在「高置信且检测同向」或「极高置信」时才允许覆盖检测标签。"""
    c = float(cls_conf)
    if c >= 0.95:
        return True
    return c >= 0.85 and str(det_tile or "") == str(cls_tile or "")


def _perc_rot4_gate() -> bool:
    """C2 候选：只对 0/90/180 投票不稳的非 trusted 行补 270 方向（默认关，MAHJONG_PERC_ROT4_GATE=1 开）。"""
    return str(os.environ.get("MAHJONG_PERC_ROT4_GATE", "0")).strip().lower() not in ("0", "false", "off", "no", "")


def _perc_rot4_needed(row: Mapping[str, Any], chunk: Sequence[np.ndarray], allowed: set[str]) -> bool:
    """三方向投票不稳（不足 3 票一致或最高置信 <0.85）且非高置信检测标签 → 补 270 方向。"""
    if len(chunk) != 3:
        return False
    det_c = float(row.get("det_conf") if row.get("det_conf") is not None else (row.get("conf") or 0.0))
    if det_c >= TABLE_TRUST_CONF:
        return False
    tiles = []
    for p in chunk:
        t = class_to_tile(CLS_ORDER[int(np.argmax(p))])
        if t in allowed:
            tiles.append(t)
    if len(tiles) != 3:
        return True
    top_tile, votes = Counter(tiles).most_common(1)[0]
    best_conf = max(float(p[int(np.argmax(p))]) for p in chunk
                    if class_to_tile(CLS_ORDER[int(np.argmax(p))]) == top_tile)
    return votes < 3 or best_conf < 0.85


def _tile_gate_enabled() -> bool:
    """开放集"是否牌面"门是否启用（默认关，MAHJONG_TILE_GATE=1 开），且模型可用。"""
    try:
        from . import tile_gate
        return tile_gate.enabled() and tile_gate.load() is not None
    except Exception:
        return False


def _apply_tile_gate(rows: list[dict]) -> tuple[list[dict], int]:
    """用 tile_gate 过滤桌面候选行，返回 (保留行, 丢弃数)。模型缺失/异常 → 原样放行。"""
    try:
        from . import tile_gate
        model = tile_gate.load()
        if not model:
            return rows, 0
        return tile_gate.gate_rows(rows, model)
    except Exception:
        return rows, 0


def _white_fix_enabled() -> bool:
    """C_perc_r3 候选A：骰子盘/白色固定物被认成"白板"的抑制门。
    已通过双口径验收（稠密 P+4.3/R+0.6/Top1+3.4、稀疏 P+7.6/R+9.2/Top1+3.7、复现点白板FP消失且真西风保留），
    故默认开（MAHJONG_WHITE_FIX=0 可一键回退）。"""
    return str(os.environ.get("MAHJONG_WHITE_FIX", "1")).strip().lower() not in ("0", "false", "off", "no", "")


def _white_fixture_reject(rows: list[dict]) -> tuple[list[dict], int]:
    """丢弃"检测置信很低 + 牌面米白连通占比也低"的白板行——真白板牌面 face_score 中位数约 0.87，
    而骰子盘/白侧面误判白板 face_score 常 0.27~0.32、det_conf 0.12~0.19。阈值可用
    MAHJONG_WHITE_FIX_DET / MAHJONG_WHITE_FIX_FACE 覆盖。只针对白板，不动其它牌名。"""
    try:
        dt = float(os.environ.get("MAHJONG_WHITE_FIX_DET", "0.25") or 0.25)
        ft = float(os.environ.get("MAHJONG_WHITE_FIX_FACE", "0.40") or 0.40)
    except ValueError:
        dt, ft = 0.25, 0.40
    kept: list[dict] = []
    rej = 0
    for r in rows:
        is_white = str(r.get("tile") or "") == "白板" or str(r.get("cls_tile") or "") == "白板"
        if is_white:
            dc = float(r.get("det_conf") or 0.0)
            fs = float(r.get("face_score") or 0.0)
            if dc < dt and fs < ft:
                rej += 1
                continue
        kept.append(r)
    return kept, rej


def _hand_back_gate_enabled() -> bool:
    """手牌绿背门（默认开，MAHJONG_HAND_BACK_GATE=0 回退）：丢弃拍到绿色牌背的手牌行。"""
    return str(os.environ.get("MAHJONG_HAND_BACK_GATE", "1")).strip().lower() not in ("0", "false", "off", "no", "")


def _hand_back_reject(frame: Any, rows: list[dict]) -> tuple[list[dict], int]:
    """扣着的手牌露出绿色牌背时，闭集分类器会硬判成白板/2条等并给 0.99 置信度。

    实测：绿背手牌框绿色像素占比 0.41+，而真实牌面手牌框绿色占比都 <=0.045（默认阈值 0.2，裕度很大）。
    用纯 numpy 颜色比判断，不额外跑模型；只作用于手牌行。
    """
    if frame is None or not rows:
        return rows, 0
    try:
        thr = float(os.environ.get("MAHJONG_HAND_BACK_GREEN", "0.2") or 0.2)
    except ValueError:
        thr = 0.2
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    kept: list[dict] = []
    rej = 0
    for r in rows:
        b = r.get("box")
        if not b or len(b) < 4:
            kept.append(r)
            continue
        x1, y1 = max(0, int(b[0])), max(0, int(b[1]))
        x2, y2 = min(fw, int(b[2])), min(fh, int(b[3]))
        if x2 <= x1 or y2 <= y1:
            kept.append(r)
            continue
        crop = frame[y1:y2, x1:x2]
        if crop is None or crop.size == 0 or crop.ndim != 3:
            kept.append(r)
            continue
        bch, g, rc = crop[:, :, 0].astype(np.float32), crop[:, :, 1].astype(np.float32), crop[:, :, 2].astype(np.float32)
        green_ratio = float(((g > rc * 1.25) & (g > bch * 1.15) & (g > 70)).mean())
        if green_ratio >= thr:
            rej += 1
            continue
        kept.append(r)
    return kept, rej


# C_perc_r4 候选B：风向牌（东南西北）在 fast 单方向复核里易被 0° 误判并首帧锁名 → 走多方向投票。
_WIND_TILES = frozenset({"东", "南", "西", "北", "东风", "南风", "西风", "北风"})


def _fast_wind_full_enabled() -> bool:
    """fast 帧风向牌是否走多方向复核（默认关，MAHJONG_FAST_WIND_FULL=1 开）。"""
    return str(os.environ.get("MAHJONG_FAST_WIND_FULL", "0")).strip().lower() not in ("0", "false", "off", "no", "")


def _partition_fast_rows(rows: list[dict], enabled: bool) -> tuple[list[dict], list[dict]]:
    """关闭时 → (空, 全部)（fast 路径行为与原来完全一致）；开启时按 det_tile 是否风向牌拆分。"""
    if not enabled:
        return [], list(rows)
    wind_ids = {id(r) for r in rows if str(r.get("det_tile") or "") in _WIND_TILES}
    wind = [r for r in rows if id(r) in wind_ids]
    other = [r for r in rows if id(r) not in wind_ids]
    return wind, other


def _split_merged_enabled() -> bool:
    """C_perc_r5 候选：挤牌重叠的合并宽框拆分（默认关，MAHJONG_SPLIT_MERGED=1 开）。"""
    return str(os.environ.get("MAHJONG_SPLIT_MERGED", "0")).strip().lower() not in ("0", "false", "off", "no", "")


def _roi_redetect_enabled() -> bool:
    """C_perc_r6 候选：桌面牌堆放大二次检测（默认关，MAHJONG_ROI_REDETECT=1 开）。"""
    return str(os.environ.get("MAHJONG_ROI_REDETECT", "0")).strip().lower() not in ("0", "false", "off", "no", "")


def _roi_redetect_cfg() -> tuple[float, float, int, int]:
    """返回 (放大倍数, 二次检测最低置信, 触发所需候选框数, 横向分块数)。"""
    try:
        scale = max(1.0, min(2.5, float(os.environ.get("MAHJONG_ROI_REDETECT_SCALE", "1.5") or 1.5)))
        conf = max(0.10, min(0.90, float(os.environ.get("MAHJONG_ROI_REDETECT_CONF", "0.25") or 0.25)))
        min_dets = max(0, int(os.environ.get("MAHJONG_ROI_REDETECT_MIN_DETS", "6") or 6))
        parts = max(1, min(4, int(os.environ.get("MAHJONG_ROI_REDETECT_PARTS", "2") or 2)))
    except ValueError:
        return 1.5, 0.25, 6, 2
    return scale, conf, min_dets, parts


def _roi_redetect_subboxes(
    roi: tuple[int, int, int, int], parts: int, overlap: float = 0.15
) -> list[tuple[int, int, int, int]]:
    """把桌面 ROI 横向切成带重叠的 `parts` 个子区，使检测框在牌堆区域的相对分辨率提高。"""
    x1, y1, x2, y2 = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
    rw = x2 - x1
    if parts <= 1 or rw <= 0:
        return [(x1, y1, x2, y2)]
    seg = rw / float(parts)
    pad = seg * overlap
    out = []
    for i in range(parts):
        sx1 = max(x1, int(round(x1 + i * seg - (pad if i > 0 else 0))))
        sx2 = min(x2, int(round(x1 + (i + 1) * seg + (pad if i < parts - 1 else 0))))
        if sx2 - sx1 >= 80:
            out.append((sx1, y1, sx2, y2))
    return out


def _fast_new_cls_enabled() -> bool:
    return str(os.environ.get('MAHJONG_FAST_NEW_CLS', '1')).strip().lower() not in ('0', 'false', 'off', 'no', '')


def _meld_roi_enabled() -> bool:
    """副露带 ROI 是否启用（默认开；MAHJONG_MELD_ROI=0 一键回退，省额外裁切）。"""
    return str(os.environ.get("MAHJONG_MELD_ROI", "1")).strip().lower() not in ("0", "false", "off", "no", "")


# _perc_rot4_needed 依赖的分类常量仍由 vision_auto 单一来源提供，模块加载完成后再导入。
from mahjong.vision_auto import CLS_ORDER, TABLE_TRUST_CONF, class_to_tile  # noqa: E402
