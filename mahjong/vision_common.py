"""感知层公共纯常量与无状态纯函数（PERC_arch 第八步）。

承载 vision_auto 与 vision_analyze 共同依赖的纯常量/纯函数，替代运行期注入；
本模块不 import vision_auto / vision_analyze，也不依赖任何后端 session 或 self 状态。
部分纯函数/常量单一来源仍在 vision_features，本模块仅显式 re-export 供两侧统一引用。
"""
from __future__ import annotations

from typing import Optional

from mahjong.table_regions import MELD_ZONES
from mahjong.vision_features import (  # noqa: F401
    TABLE_FACE_MIN,
    _box_in_known,
    _crop_quality,
    _dedupe_rows,
    _hand_band_overlap,
    _in_hand_band,
    _iou,
    _looks_like_tile_back,
    _table_roi_box,
    _wide_table_roi_box,
    tile_face_fraction,
)

# ---------------------------------------------------------------- 纯常量（单一来源）
HAND_ZONE_Y = 0.67            # 画面纵向超过该比例的区域视为本家手牌区
HAND_TTA_CONF = 0.30          # 手牌首轮分类置信度低于该值时，追加翻转/多裁剪融合
HAND_CLS_MIN = 0.05           # 手牌分类置信度低于该值时回退到检测模型牌名（兜底）
TABLE_MIN_CONF = 0.10         # 桌面牌最低检测置信度（0.10；漏检靠非牌面过滤/去重/分类投票兜底，桌面行 8.2→9.8/帧）
TABLE_NMS_IOU = 0.45          # 桌面牌去重 IoU 阈值
TABLE_SAME_LABEL_IOU = 0.30   # 同牌名重复框的 IoU 阈值（不同牌名只按 TABLE_NMS_IOU 合并，避免把挤在一起的相邻牌并掉）
HAND_BAND_OVERLAP = 0.20      # 手牌横带内与已识别手牌框的 IoU 低于此值 → 视为副露/漏检手牌，保留而不是按手牌丢弃
TABLE_MAX_AREA_FRAC = 0.012   # 桌面牌检测框面积上限（占整幅画面）：一张牌不可能这么大，超出的是骰子盘/整段牌墙

# 模型 34 类 → 项目标准牌名
_CLASS_TO_TILE: dict[str, str] = {}
for _i in range(1, 10):
    _CLASS_TO_TILE[f"Bamboo {_i}"] = f"{_i}条"
    _CLASS_TO_TILE[f"Character {_i}"] = f"{_i}万"
    _CLASS_TO_TILE[f"Circle {_i}"] = f"{_i}筒"
_CLASS_TO_TILE.update({
    "East": "东风",
    "South": "南风",
    "West": "西风",
    "North": "北风",
    "Red": "红中",
    "Green": "发财",
    "White": "白板",
})

# 分类模型输出 34 维的固定顺序（来自模型元数据 easydetect.names）
CLS_ORDER = (
    [f"Bamboo {i}" for i in range(1, 10)]
    + [f"Character {i}" for i in range(1, 10)]
    + [f"Circle {i}" for i in range(1, 10)]
    + ["East", "Green", "North", "Red", "South", "West", "White"]
)


def class_to_tile(name: str) -> Optional[str]:
    return _CLASS_TO_TILE.get(str(name))


def zone_of_box(cx: float, cy: float, width: int, height: int) -> str:
    """按画面位置粗略判断牌属于哪个区域（不是精确的玩家归属）。"""
    nx = cx / max(1.0, float(width))
    ny = cy / max(1.0, float(height))
    if ny >= HAND_ZONE_Y:
        return "hand"
    if ny >= 0.50 and 0.28 <= nx <= 0.82:
        return "我"
    if nx < 0.30:
        return "上家"
    if nx > 0.70:
        return "下家"
    if ny < 0.48:
        return "对家"
    return "对家" if ny < 0.54 else "我"


def _meld_roi_boxes(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """下家/对家副露带的局部放大检测裁切框（原图像素）。

    用 table_regions.MELD_ZONES 的副露带分区比例围出外接矩形（画面太小时返回空，跳过）。
    """
    if width < 640 or height < 360:
        return []
    boxes: list[tuple[int, int, int, int]] = []
    for player in ("下家", "对家"):
        poly = MELD_ZONES.get(player) or []
        if not poly:
            continue
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        x1 = max(0, int(round(width * min(xs))))
        x2 = min(width, int(round(width * max(xs))))
        y1 = max(0, int(round(height * min(ys))))
        y2 = min(height, int(round(height * max(ys))))
        if x2 - x1 < 120 or y2 - y1 < 60:
            continue
        boxes.append((x1, y1, x2, y2))
    return boxes
