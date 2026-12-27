"""感知层纯函数与无状态工具（PERC_arch 解耦第一步）。

从 mahjong/vision_auto.py 逐字搬入；不含 GlassesVision 方法、候选门控与模型后端。
vision_auto.py 显式 import + re-export，保持所有符号的 import 路径与签名不变。
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np

from mahjong.table_regions import MELD_ZONES

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore

# ---------------------------------------------------------------- 识别参数（纯函数依赖，单一来源）


TABLE_ROI = (0.27, 0.20, 0.80, 0.58)      # 桌面牌局部放大检测区域（画面比例 x1, y1, x2, y2）
# ---------------------------------------------------------------- 画面质量评估（Step 2）
QUALITY_SHARP_MIN = 40.0      # 裁片拉普拉斯方差低于该值视为模糊：只用于位置追踪，不作为牌名投票证据
                              # （labels_v3 GT 裁片 p1≈120；动态密片段 52–72s p1≈38，阈值只拦最模糊的约 1–2.5%）
QUALITY_BRIGHT_MIN = 35.0     # 裁片平均亮度过低（欠曝）同样不作为牌名证据
QUALITY_BRIGHT_MAX = 230.0    # 裁片平均亮度过高（过曝）
TABLE_FACE_MIN = 0.20         # 框内“连通的米白牌面”至少占多少比例：牌面必有大片浅色底，骰子盘/空桌垫/手没有
CLS_INPUT_SIZE = 224


def _crop_region(
    frame: np.ndarray,
    box: Sequence[float],
    trim_x: float = 0.0,
    pad_y: float = 0.0,
    rot_k: int = 0,
) -> Optional[np.ndarray]:
    """按框裁剪牌面：``trim_x`` 左右各收进的比例，``pad_y`` 上下各外扩的比例。"""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx1 = max(0, int(round(x1 + bw * trim_x)))
    cx2 = min(w, int(round(x2 - bw * trim_x)))
    cy1 = max(0, int(round(y1 - bh * pad_y)))
    cy2 = min(h, int(round(y2 + bh * pad_y)))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None
    if rot_k % 4:
        crop = np.rot90(crop, rot_k).copy()
    return crop


def _to_cls_tensor(crop: np.ndarray, mode: str = "letter", size: int = CLS_INPUT_SIZE) -> np.ndarray:
    """把 BGR 裁剪图转成分类模型输入（CHW，[-1, 1]）。

    ``letter`` 保持长宽比、四周补灰边（不把竖长的牌压扁）；``stretch`` 直接拉伸到正方形。
    """
    ch, cw = crop.shape[:2]
    if mode == "stretch":
        img = cv2.resize(crop, (size, size))
    else:
        r = min(size / max(1, ch), size / max(1, cw))
        nh, nw = max(1, int(round(ch * r))), max(1, int(round(cw * r)))
        img = np.full((size, size, 3), 114, dtype=np.uint8)
        top, left = (size - nh) // 2, (size - nw) // 2
        img[top:top + nh, left:left + nw] = cv2.resize(crop, (nw, nh))
    rgb = img[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
    return np.transpose(rgb, (2, 0, 1))


def _table_roi_box(
    width: int, height: int, hand_band: Optional[tuple[float, float, float, float]] = None,
) -> Optional[tuple[int, int, int, int]]:
    """桌面牌局部放大检测的裁切区域 ``(x1, y1, x2, y2)``（原图像素）。

    取画面中央牌堆区域（比例见 ``TABLE_ROI``）；下沿不超过本家手牌横带上沿，避免把手牌裁进去。
    区域太小（画面异常/手牌带过高）时返回 None，跳过局部检测。
    """
    x1 = int(round(width * TABLE_ROI[0]))
    x2 = int(round(width * TABLE_ROI[2]))
    y1 = int(round(height * TABLE_ROI[1]))
    y2 = int(round(height * TABLE_ROI[3]))
    if hand_band is not None:
        y2 = min(y2, int(round(float(hand_band[0]))))
    if x2 - x1 < 160 or y2 - y1 < 80:
        return None
    return (max(0, x1), max(0, y1), min(int(width), x2), min(int(height), y2))


def _hand_band(hand_rows: Sequence[Mapping[str, Any]]) -> Optional[tuple[float, float, float, float]]:
    """本家手牌在画面里占的横带 ``(上沿, 下沿, 左沿, 右沿)``；手牌不足 3 张时返回 None。

    ``HAND_ZONE_Y`` 是按画面比例定的死线，手拿高一点、线以上的手牌就会被当成桌面牌。
    这里改用识别到的手牌框本身围出这条横带（上下各外扩 0.6 张手牌的高度）。
    """
    rows = [r for r in (hand_rows or ()) if r.get("box") and len(r["box"]) >= 4]
    if len(rows) < 3:
        return None
    top = min(float(r["box"][1]) for r in rows)
    bottom = max(float(r["box"][3]) for r in rows)
    left = min(float(r["box"][0]) for r in rows)
    right = max(float(r["box"][2]) for r in rows)
    heights = sorted(float(r["box"][3]) - float(r["box"][1]) for r in rows)
    pad = 0.6 * max(1.0, heights[len(heights) // 2])
    return (top - pad, bottom + pad, left - pad, right + pad)


def _in_hand_band(box: Sequence[float], band: Optional[tuple[float, float, float, float]]) -> bool:
    """检测框是否落在手牌横带里（高度的一半以上在带内、横向不超出手的范围）。"""
    if band is None:
        return False
    top, bottom, left, right = band
    height = max(1.0, float(box[3]) - float(box[1]))
    overlap = max(0.0, min(float(box[3]), bottom) - max(float(box[1]), top))
    cx = (float(box[0]) + float(box[2])) / 2.0
    return overlap >= 0.5 * height and left <= cx <= right


def _hand_band_overlap(box: Sequence[float], hand_rows: Sequence[Mapping[str, Any]]) -> float:
    """检测框与已识别手牌框的最大 IoU；用来区分“重复的手牌框”和“副露/漏检手牌”。"""
    best = 0.0
    for h in hand_rows or ():
        hb = h.get("box") if isinstance(h, Mapping) else None
        if not hb or len(hb) < 4:
            continue
        best = max(best, _iou(box, hb))
    return best


def _crop_quality(frame: Any, box: Sequence[float]) -> dict[str, float]:
    """裁片质量评估：清晰度（拉普拉斯方差）/ 亮度 / 对比度，CPU 成本 < 1ms/张。

    只读画面像素，不参与识别判定；结果随桌面行进入 ``TableMemory``，由
    ``quality_weighting`` 决定低质量帧是否只做位置追踪、不作牌名投票证据。
    """
    zero = {"sharpness": 0.0, "brightness": 0.0, "contrast": 0.0, "quality": 0.0}
    if cv2 is None or frame is None or not box or len(box) < 4:
        return zero
    try:
        h, w = frame.shape[:2]
        x1 = max(0, min(w - 1, int(round(float(box[0])))))
        y1 = max(0, min(h - 1, int(round(float(box[1])))))
        x2 = max(x1 + 1, min(w, int(round(float(box[2])))))
        y2 = max(y1 + 1, min(h, int(round(float(box[3])))))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return zero
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        bright = float(gray.mean())
        contrast = float(gray.std())
        q_sharp = max(0.0, min(1.0, sharp / max(1.0, 3.0 * QUALITY_SHARP_MIN)))
        q_bright = 1.0
        if bright < QUALITY_BRIGHT_MIN:
            q_bright = max(0.0, bright / max(1.0, QUALITY_BRIGHT_MIN))
        elif bright > QUALITY_BRIGHT_MAX:
            q_bright = max(0.0, (255.0 - bright) / max(1.0, 255.0 - QUALITY_BRIGHT_MAX))
        return {
            "sharpness": round(sharp, 1),
            "brightness": round(bright, 1),
            "contrast": round(contrast, 1),
            "quality": round(0.7 * q_sharp + 0.3 * q_bright, 3),
        }
    except Exception:
        return zero


def _box_in_known(box: Sequence[float], known: Sequence[Sequence[float]]) -> bool:
    """检测框是否就是某个已知（已锁定）牌框——同一张牌本帧的检测框。

    旧实现只看“中心落在已知框外扩 15% 内”：牌堆密集时相邻牌（中心只差 0.5~0.8 张牌）
    也会落进邻牌的外扩框里，于是整排牌都被当成“已识别过”跳过分类复核，只能沿用检测模型
    原始牌名（实测动态回放里大量“东风→南风”“发财→西风”就是这么来的）。
    现在要求：IoU 足够高，或中心几乎重合且尺寸相近（同一张牌的检测抖动）。
    """
    if not known:
        return False
    bcx = (float(box[0]) + float(box[2])) / 2.0
    bcy = (float(box[1]) + float(box[3])) / 2.0
    bw = max(1.0, float(box[2]) - float(box[0]))
    bh = max(1.0, float(box[3]) - float(box[1]))
    b_area = bw * bh
    for kb in known:
        if len(kb) < 4:
            continue
        kw = max(1.0, float(kb[2]) - float(kb[0]))
        kh = max(1.0, float(kb[3]) - float(kb[1]))
        if _iou(box, kb) >= 0.30:
            return True
        kcx = (float(kb[0]) + float(kb[2])) / 2.0
        kcy = (float(kb[1]) + float(kb[3])) / 2.0
        dx = abs(bcx - kcx) / max(bw, kw)
        dy = abs(bcy - kcy) / max(bh, kh)
        ratio = b_area / max(1.0, kw * kh)
        if dx <= 0.25 and dy <= 0.25 and 0.55 <= ratio <= 1.8:
            return True
    return False


def _nms_rows(rows: Sequence[dict[str, Any]], iou_thr: float) -> list[dict[str, Any]]:
    """按置信度做 NMS，去掉重叠的重复检测框（保留置信度更高的）。"""
    kept: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda r: -float(r.get("conf") or 0.0)):
        if any(_iou(row["box"], k["box"]) > iou_thr for k in kept):
            continue
        kept.append(row)
    return kept


def _dedupe_rows(
    rows: Sequence[dict[str, Any]], iou_thr: float = 0.35, center_ratio: float = 0.60,
    same_label_ratio: float = 0.40, same_iou: float = 0.0, geometric: bool = True,
    center_dup_dist: float = 0.0,
) -> list[dict[str, Any]]:
    """去掉指向同一张牌的重复检测框（保留置信度更高的）。

    桌面牌是斜着摆的，同一个牌面常被检出 2~3 个不同角度/大小的框：它们的 IoU 可能不高，
    但中心几乎重合（实测同一张牌两个框中心只差 10~60px）。默认（``geometric=True``）同时按
    IoU、“中心落在对方框内（按较小边长比例）”、“一个框的中心落在另一个框里（外扩 8%）
    且两框面积相差不超过 1.8 倍”，以及“同牌名且中心极近（≤0.4 倍最大边长）”去重，
    解决一张牌叠好几个框的问题。

    ``geometric=False`` 是桌面牌生产口径：只按 ``IoU > iou_thr`` 合并，另外同牌名且
    ``IoU > same_iou`` 也算重复。几何包含规则在牌挤在一起时会把相邻的不同牌当重复框删掉
    （实测 59 帧丢 24 条标注），生产不用；默认值保持旧行为，兼容既有测试/调用。
    """
    kept: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda r: -float(r.get("conf") or 0.0)):
        box = row["box"]
        dup = False
        for k in kept:
            kb = k["box"]
            iou = _iou(box, kb)
            if iou > iou_thr:
                dup = True
                break
            tile_a, tile_b = str(row.get("tile") or ""), str(k.get("tile") or "")
            if not geometric:
                if same_iou > 0.0 and tile_a and tile_a == tile_b and iou > same_iou:
                    dup = True
                    break
                # Step R6（方案 B，数据驱动）：中心距去重——密集牌河一张牌常被检出 2~3 个
                # 不同角度/大小的框，IoU 可能 <0.45 但中心几乎重合（实测同牌两框中心差 10~60px，
                # 相邻真牌中心差 >=90px）。center_dup_dist>0 时按归一化中心距合并，砍重复框 FP
                # 又不删挤在一起的相邻牌（审计实测中央牌河占 FP 80%）。默认 0=关，兼容既有行为。
                if center_dup_dist > 0.0:
                    ax, ay = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
                    bx, by = (kb[0] + kb[2]) / 2.0, (kb[1] + kb[3]) / 2.0
                    aw, ah = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
                    bw, bh = max(1.0, kb[2] - kb[0]), max(1.0, kb[3] - kb[1])
                    dist = max(abs(ax - bx) / max(aw, bw), abs(ay - by) / max(ah, bh))
                    if dist <= center_dup_dist:
                        dup = True
                        break
                continue
            ax, ay = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
            bx, by = (kb[0] + kb[2]) / 2.0, (kb[1] + kb[3]) / 2.0
            aw, ah = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
            bw, bh = max(1.0, kb[2] - kb[0]), max(1.0, kb[3] - kb[1])
            if (abs(ax - bx) <= center_ratio * min(aw, bw)
                    and abs(ay - by) <= center_ratio * min(ah, bh)):
                dup = True
                break
            if (tile_a and tile_a == tile_b
                    and abs(ax - bx) <= same_label_ratio * max(aw, ah, bw, bh)
                    and abs(ay - by) <= same_label_ratio * max(aw, ah, bw, bh)):
                dup = True
                break
            a_area, b_area = aw * ah, bw * bh
            if max(a_area, b_area) / max(1.0, min(a_area, b_area)) <= 1.8:
                a_in_b = (kb[0] - 0.08 * bw <= ax <= kb[2] + 0.08 * bw
                          and kb[1] - 0.08 * bh <= ay <= kb[3] + 0.08 * bh)
                b_in_a = (box[0] - 0.08 * aw <= bx <= box[2] + 0.08 * aw
                          and box[1] - 0.08 * ah <= by <= box[3] + 0.08 * ah)
                if a_in_b or b_in_a:
                    dup = True
                    break
        if not dup:
            kept.append(row)
    return kept


def tile_face_fraction(frame: np.ndarray, box: Sequence[float], max_side: int = 112) -> float:
    """检测框里“最大的一片连通米白牌面”占框内区域的比例。

    正面朝上的牌必有一大片相连的浅色底（米白/乳白），刻字只占中间一小块；骰子盘（深色）、
    空桌垫（灰褐）、手（肤色偏饱和）都没有这样一片。筹码堆虽然也有浅色，但被彩色格纹切碎，
    连不成一大片。在真实视频上实测：123 个真牌样本最低 0.305，76 个误检样本里 62 个低于 0.20。
    """
    if cv2 is None or frame is None:
        return 1.0  # 没法判断时不要误拦
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    ix1, iy1 = max(0, int(round(x1 + bw * 0.08))), max(0, int(round(y1 + bh * 0.08)))
    ix2, iy2 = min(w, int(round(x2 - bw * 0.08))), min(h, int(round(y2 - bh * 0.08)))
    crop = frame[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        return 0.0
    r = min(1.0, float(max_side) / float(max(1, max(crop.shape[:2]))))
    if r < 1.0:
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * r)), max(1, int(crop.shape[0] * r))),
                          interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    cream = ((hsv[:, :, 2] >= 125) & (hsv[:, :, 1] <= 80)).astype(np.uint8)
    cream = cv2.morphologyEx(cream, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _lab, stats, _ = cv2.connectedComponentsWithStats(cream, connectivity=8)
    if n <= 1:
        return 0.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    # 字把牌面切成的几块（比如“北”字横贯牌面）算同一片牌面
    return float(sum(int(a) for a in areas if a >= 0.2 * areas.max())) / float(cream.size)


def _looks_like_tile_face(frame: np.ndarray, box: Sequence[float]) -> bool:
    """检测框里是否有一大片正面朝上的牌面（见 ``tile_face_fraction``）。"""
    if cv2 is None or frame is None:
        return True
    return tile_face_fraction(frame, box) >= TABLE_FACE_MIN


def _looks_like_tile_back(frame: np.ndarray, box: Sequence[float]) -> bool:
    """检测框里是否主要是绿色牌背/牌墙（不是牌面）。

    牌背是整片饱和绿色，牌面是米白底 + 彩色图案。取框内缩 15% 的区域统计
    “绿色占优”像素比例，超过一半就当作牌背过滤掉，避免把牌墙当牌面识别。
    """
    if cv2 is None or frame is None:
        return False
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx1 = max(0, int(x1 + bw * 0.15))
    cx2 = min(w, int(x2 - bw * 0.15))
    cy1 = max(0, int(y1 + bh * 0.15))
    cy2 = min(h, int(y2 - bh * 0.15))
    if cx2 - cx1 < 4 or cy2 - cy1 < 4:
        return False
    crop = frame[cy1:cy2, cx1:cx2].astype(np.float32)
    b, g, r = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]
    green = (g > 1.15 * r) & (g > 1.15 * b) & (g > 45)
    return bool(float(green.mean()) > 0.5)


def _wide_table_roi_box(
    width: int, height: int, hand_band: Optional[Sequence[float]] = None
) -> Optional[tuple[int, int, int, int]]:
    """覆盖中央牌堆与四家副露带外接矩形的单次放大检测 ROI（比例几何，纯规则）。

    解决固定 ``TABLE_ROI`` 只盖住部分副露带、导致还要额外跑整帧/副露 ROI 的问题：
    单次宽 ROI 替代「整帧桌面候选 + 中央 ROI + 副露 ROI」多次放大检测。
    """
    xs_min = [TABLE_ROI[0]]
    ys_min = [TABLE_ROI[1]]
    xs_max = [TABLE_ROI[2]]
    ys_max = [TABLE_ROI[3]]
    for poly in (MELD_ZONES or {}).values():
        if not poly:
            continue
        xs_min.append(min(float(p[0]) for p in poly))
        xs_max.append(max(float(p[0]) for p in poly))
        ys_min.append(min(float(p[1]) for p in poly))
        ys_max.append(max(float(p[1]) for p in poly))
    x1 = max(0.0, min(xs_min) - 0.01)
    y1 = max(0.0, min(ys_min) - 0.01)
    x2 = min(1.0, max(xs_max) + 0.01)
    y2 = min(0.635, max(ys_max) + 0.01)
    # 注意：不按 hand_band[0] 截短 ROI 裁切下沿（手牌举高时会把底部副露/河牌裁出 ROI）；
    # 手牌仍由后面 _in_hand_band / _hand_band_overlap 按框过滤，不误收手牌。
    rx1, ry1 = int(round(width * x1)), int(round(height * y1))
    rx2, ry2 = int(round(width * x2)), int(round(height * y2))
    if rx2 - rx1 < 160 or ry2 - ry1 < 80:
        return None
    return (max(0, rx1), max(0, ry1), min(int(width), rx2), min(int(height), ry2))


def classify_visibility(
    frame: Any, row: Mapping[str, Any], *, median_w: Optional[float] = None
) -> dict[str, Any]:
    """牌面可见性七态分级（纯几何与像素统计，不看牌名结果，不读 GT）。

    七态：``front / back / side / tilted / occluded_partial / merged_suspect / unreadable``。
    ``readable``：牌面信息是否足以支持判名（供 ``strict_readability=True`` 隔离使用）。
    """
    box = row.get("box") or []
    bw = max(1.0, float(box[2]) - float(box[0])) if len(box) >= 4 else 1.0
    bh = max(1.0, float(box[3]) - float(box[1])) if len(box) >= 4 else 1.0
    face_s = float(row.get("face_score") if row.get("face_score") is not None else 0.0)
    if "face_score" not in row and frame is not None and cv2 is not None and len(box) >= 4:
        try:
            face_s = float(tile_face_fraction(frame, box))
        except Exception:
            face_s = 0.0
    quality = float(row.get("quality") if row.get("quality") is not None else 0.5)
    # 角度：优先用透视校正得到的四边形长边角，否则标记为轴对齐粗角
    angle_deg = row.get("_persp_angle_deg")
    angle_kind = "perspective_quad_long_edge"
    if angle_deg is None:
        angle_deg = 0.0
        angle_kind = "box_axis_aligned"

    is_back = False
    if frame is not None and cv2 is not None and len(box) >= 4:
        try:
            is_back = bool(_looks_like_tile_back(frame, box))
        except Exception:
            is_back = False

    state = "front"
    if is_back:
        state = "back"
    elif face_s < 0.20 and quality < 0.35:
        state = "unreadable"
    elif (bw < 0.78 * bh and face_s < 0.45) or (bw / bh < 0.45):
        # 窄高条且米白牌面占比不高：更像侧立牌的白色侧面/侧面残条
        state = "side"
    elif median_w and bw > 1.55 * median_w and face_s >= 0.25:
        state = "merged_suspect"
    elif face_s < 0.35 or quality < 0.30:
        state = "occluded_partial"
    elif abs(float(angle_deg)) >= 12.0:
        state = "tilted"

    if state in ("back", "unreadable"):
        readable = False
    elif state in ("side", "merged_suspect"):
        readable = False
    elif state == "occluded_partial":
        # 部分遮挡里只有分类置信度较高时才认为可读（概率来自分类器，不涉及 GT）
        cc = row.get("cls_conf")
        readable = bool(cc is not None and float(cc) >= 0.85)
    else:
        readable = True
    return {
        "vis_state": state, "readable": bool(readable),
        "face_score": round(face_s, 3), "quality": round(quality, 3),
        "angle_deg": round(float(angle_deg), 2), "angle_kind": angle_kind,
    }


def _same_tile(a: Sequence[float], b: Sequence[float]) -> bool:
    """判断两个框是否指向同一张牌：中心距离小于约半张牌宽/高。"""
    acx, acy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    aw, ah = max(1.0, a[2] - a[0]), max(1.0, a[3] - a[1])
    bw, bh = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
    if _iou(a, b) > 0.30:
        return True
    return abs(acx - bcx) < 0.50 * max(aw, bw) and abs(acy - bcy) < 0.55 * max(ah, bh)


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0
