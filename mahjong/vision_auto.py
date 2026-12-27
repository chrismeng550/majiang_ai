# -*- coding: utf-8 -*-
"""自动牌面识别（本地 ONNX 模型，无需联网）。

模型
----
- 检测：``models/mahjong-detect-ed-s-640.onnx``（easydetect D-FINE，34 类麻将牌，640 输入）；
- 分类：``models/mahjong-cls-ed-s-224.onnx``（麻将牌单张分类，224 输入，用于手牌/桌面牌复核）；
- 手牌补充：``models/mahjong-yolo-s.onnx``（YOLO11s，34 类 + UNKNOWN，用于补 D-FINE 漏检的手牌框）。

识别流程（2026-12-18 调优，离线评测见 ``mahjong/vision_eval.py``）
-----------------------------------------------------------------
1. 整帧 D-FINE 以较低阈值（``DETECT_CONF``）检测，得到手牌候选与桌面牌候选；
   easydetect 默认 conf=0.5 会漏掉大量倾斜/偏小的桌面牌。
2. 本家手牌：合并 D-FINE 与 YOLO 的手牌候选框，剔除把相邻多张牌框成一张的“合并框”
   （宽高比超出 ``HAND_RATIO``）；同一张牌的多个候选框聚成一簇。
   首轮每簇用各候选框各裁 1 张（等比补边、上下扩 4%）送分类器、概率取平均；
   首轮置信度低于 ``HAND_TTA_CONF`` 的牌再用最高置信度框做 3 种裁剪 × 水平翻转共 6 张融合，
   平均概率最大的类即牌名（低于 ``HAND_CLS_MIN`` 时回退到检测模型牌名）。
3. 桌面可见牌：整帧低阈值候选 + 中央牌堆区域局部放大候选 → 非牌面过滤（面积上限
   ``TABLE_MAX_AREA_FRAC``、绿色牌背、必须有大片连通的米白牌面 ``TABLE_FACE_MIN``、
   不在本家手牌横带内）→ 去重（IoU / 中心落入对方框 / 同牌名近中心）→ 牌名复核
   （每个框按 stretch 拉伸裁剪做 0°/90°/180°/270° 四方向分类并投票；高置信度检测标签只在
   四方向一致且置信度 >= ``TABLE_CLS_STRONG`` 时才被改判）
   → 按画面区域粗分“我/下家/对家/上家”（只是猜测；“谁打的”由 ``table_memory`` 按轮转规则判定）。

能力与边界
----------
- 本家手牌（画面下方、正面朝向镜头）：可见时给出逐张牌名，支持副露后的 7/10/11 张等形态；
- 桌面可见牌：给出正面可见的牌（含倾斜牌），被手/牌墙完全遮挡的牌仍会漏检；
  挤在一起/斜放的牌仍可能认错牌名或漏检（2026-12-20 加入局部放大检测 + stretch 四方向投票后，
  真实帧上可检出的桌面牌与牌名正确率明显改善，但尚未做固定评测集的整体准确率评测）；
- 不做动作/回合追踪，“谁打出的”仍只是按画面坐标粗分，不是逐张出牌记录；
  暗牌推断在 ``hand_analysis`` 中按未见牌池做概率估计。
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

import numpy as np

from mahjong.label_calibration import calibrate as _calibrate_tile_label
from mahjong.label_calibration import remap_trusted_det as _remap_trusted_det
from mahjong.table_regions import MELD_ZONES
# PERC_arch 第八步：纯常量/纯函数从 vision_common 单一来源引入并 re-export
from mahjong.vision_common import (  # noqa: F401
    HAND_BAND_OVERLAP,
    HAND_CLS_MIN,
    HAND_TTA_CONF,
    HAND_ZONE_Y,
    TABLE_FACE_MIN,
    TABLE_MAX_AREA_FRAC,
    TABLE_MIN_CONF,
    TABLE_NMS_IOU,
    TABLE_SAME_LABEL_IOU,
    CLS_ORDER,
    _CLASS_TO_TILE,
    _box_in_known,
    _crop_quality,
    _dedupe_rows,
    _hand_band_overlap,
    _in_hand_band,
    _iou,
    _looks_like_tile_back,
    _meld_roi_boxes,
    _table_roi_box,
    _wide_table_roi_box,
    class_to_tile,
    tile_face_fraction,
    zone_of_box,
)

# PERC_arch 第一步：纯函数/无状态工具已搬至 mahjong.vision_features，显式 import + re-export
from mahjong.vision_features import (  # noqa: F401
    CLS_INPUT_SIZE,
    QUALITY_BRIGHT_MAX,
    QUALITY_BRIGHT_MIN,
    QUALITY_SHARP_MIN,
    TABLE_FACE_MIN,
    TABLE_ROI,
    _box_in_known,
    _crop_quality,
    _crop_region,
    _dedupe_rows,
    _hand_band,
    _hand_band_overlap,
    _in_hand_band,
    _iou,
    _looks_like_tile_back,
    _looks_like_tile_face,
    _nms_rows,
    _same_tile,
    _table_roi_box,
    _to_cls_tensor,
    _wide_table_roi_box,
    classify_visibility,
    tile_face_fraction,
)

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
DETECTOR_MODEL = MODEL_DIR / "mahjong-detect-ed-s-640.onnx"
CLASSIFIER_MODEL = MODEL_DIR / "mahjong-cls-ed-s-224.onnx"
# 线性探针头模型（同一骨干 + 用 294 条标注重训的 fc 层，见 outputs/pkg_finetune/）：
# 本地存在时优先使用；环境变量 MAHJONG_CLS_MODEL 可强制指定任意分类器权重（离线实验用）
PROBE_CLASSIFIER_MODEL = MODEL_DIR / "mahjong-cls-ed-s-224-probe.onnx"
HAND_DETECTOR_MODEL = MODEL_DIR / "mahjong-yolo-s.onnx"

# ---------------------------------------------------------------- 识别参数
DETECT_CONF = 0.10            # D-FINE 输出阈值（默认 0.5 会漏掉大量桌面牌；0.10 + 后续过滤，评测配对 277→285）
HAND_RATIO = (0.45, 1.08)     # 手牌单张宽高比；多张牌被框成一张时宽高比 > 1.1，直接剔除
HAND_MIN_CONF = 0.10          # 手牌候选框最低检测置信度（与 DETECT_CONF 一致放宽，候选聚类+分类复核兜底）
TABLE_TRUST_CONF = 0.90       # 桌面牌检测置信度达到该值视为高置信度检测标签（只在四方向强一致时才改判）
                              # R8 阈值 A/B（eval_acc_thresholds.py，单帧精确 GT 时刻）：0.65→0.90 后 40–100
                              # raw 0.887→0.8899 / 去噪 0.935→0.9412 / Top1 0.9714→0.9777，280–320 留出不变；
                              # 0.80 同 raw/去噪但 Top1 略低（0.9746），故取 0.90。
TABLE_CLS_ACCEPT = 0.55       # 2/4 方向一致时采用分类器牌名所需的最低最高置信度
TABLE_CLS_MIN = 0.30          # 3/4 及以上方向一致时采用分类器牌名所需的最低最高置信度
TABLE_CLS_STRONG = 0.80       # 覆盖高置信度检测标签所需的四方向一致置信度（实测 9万 0.97 可纠正 5万 0.69）
TABLE_CLS_CASCADE_CONF = 0.85  # 级联早停门槛：非 trusted 行前两方向同牌且高置信时跳过后续方向（默认关，A/B 验证）
# ---------------------------------------------------------------- 画面质量评估（Step 2）
# QUALITY_SHARP_MIN / QUALITY_BRIGHT_MIN / QUALITY_BRIGHT_MAX / TABLE_FACE_MIN /
# CLS_INPUT_SIZE / TABLE_ROI 已搬至 mahjong.vision_features，本模块 re-export。
# 幽灵白板防护（withhold_ghost_white）：判成白板但检测置信度低且框内几乎无边框/刻字纹理 → 多为无纹理
# 白色侧壁/筹码/牌背被分类器认成白板。三缓存 A/B 选 det<0.40 & sharp<150：40–100 稠密/稀疏、280–320
# 的 GT 正确率 0 损失（0.7664/0.6638/0.8557 不变），非 GT 白板行 244→211、fp 396→372、账本幽灵白板 3→2。

# 手牌裁剪变体：(左右各裁掉的比例, 上下各外扩的比例)
HAND_CROP_VARIANTS = ((0.0, 0.0), (0.0, 0.04), (0.05, 0.04))
# 手牌漏检/合并框修复：按相邻牌等宽间距拆开合并框、补相邻牌之间的缺口
HAND_REPAIR_MIN_ROWS = 5       # 至少认出这么多张手牌才启用修复（避免开局/副露后误补）
HAND_OVERSIZE_SLACK = 0.08     # 手牌带上方多少画面高度内，被桌面牌 oversize 拒掉的框按手牌回收
HAND_OVERSIZE_MAX_W = 2.4      # 回收框宽度上限（× 手牌中位宽度），超过按牌墙/三张以上不救
HAND_SPLIT_RATIO = 1.55        # 框宽超过中位牌宽的这么多倍 → 可能是两张牌挤成一个框
HAND_SPLIT_MIN = 0.35          # 拆开后每个子框分类置信度至少达到此值才采用
HAND_GAP_MIN_RATIO = 1.60      # 相邻中心距超过正常间距的 1.6 倍 → 中间可能漏了一张
HAND_GAP_MAX_RATIO = 2.60      # 超过 2.6 倍说明不是单纯少一张，不补
HAND_GAP_MIN = 0.45            # 缺口补漏的分类置信度门槛（宁缺毋滥）
HAND_YOLO_SKIP_MIN = 10        # D-FINE 已给出这么多手牌候选时不再跑 YOLO 补充检测（省 ~170ms/帧；D-FINE 少时仍跑 YOLO 兜底）

_YOLO_NAMES: list[str] = []
for _r in range(1, 8):
    _YOLO_NAMES += [f"{_r}m", f"{_r}p", f"{_r}s", f"{_r}z"]
_YOLO_NAMES += ["8m", "8p", "8s", "9m", "9p", "9s", "UNKNOWN"]
_YOLO_Z = {"1z": "东风", "2z": "南风", "3z": "西风", "4z": "北风",
           "5z": "红中", "6z": "发财", "7z": "白板"}


def _yolo_name_to_tile(name: str) -> Optional[str]:
    if name in _YOLO_Z:
        return _YOLO_Z[name]
    if len(name) == 2 and name[0] in "123456789" and name[1] in "mps":
        suit = {"m": "万", "p": "筒", "s": "条"}[name[1]]
        return f"{name[0]}{suit}"
    return None


# 模型 34 类 → 项目标准牌名

# 分类模型输出 34 维的固定顺序（来自模型元数据 easydetect.names）

ZONE_LABELS = ("我", "下家", "对家", "上家")




# PERC_arch 第二步：门控/抑制/分区纯函数已搬至 mahjong.vision_gates，显式 import + re-export
# 放在 class_to_tile / CLS_ORDER / TABLE_TRUST_CONF 定义之后，使 vision_gates 末尾的延迟导入无循环
from mahjong.vision_gates import (  # noqa: F401
    TABLE_GHOST_WHITE_DET_CONF,
    TABLE_GHOST_WHITE_SHARPNESS,
    _WIND_TILES,
    _apply_tile_gate,
    _fast_new_cls_enabled,
    _fast_wind_full_enabled,
    _hand_back_gate_enabled,
    _hand_back_reject,
    _meld_roi_enabled,
    _partition_fast_rows,
    _perc_fast1_accept,
    _perc_fast1_gate,
    _perc_rot4_gate,
    _perc_rot4_needed,
    _roi_redetect_cfg,
    _roi_redetect_enabled,
    _roi_redetect_subboxes,
    _split_merged_enabled,
    _tile_gate_enabled,
    _white_fixture_reject,
    _white_fix_enabled,
    is_ghost_white_row,
    withhold_ghost_white_rows,
)


# P2 校准用的类别顺序（牌名），与 CLS_ORDER / 34 维概率一一对应
_TILE_CLASSES = [class_to_tile(c) or "" for c in CLS_ORDER]


def _top3_probs(
    probs: Any, allowed: Optional[set[str]] = None, k: int = 3
) -> list[dict[str, Any]]:
    """34 维分类概率 → Top-k 牌名 ``[{"tile": ..., "p": ...}]``（诊断用，不参与判定）。"""
    try:
        arr = np.asarray(probs, dtype=np.float32).reshape(-1)
    except Exception:
        return []
    if arr.size == 0:
        return []
    order = np.argsort(-arr)
    out: list[dict[str, Any]] = []
    for idx in order:
        i = int(idx)
        if i < 0 or i >= len(CLS_ORDER):
            continue
        tile = class_to_tile(CLS_ORDER[i])
        if not tile:
            continue
        if allowed is not None and tile not in allowed:
            continue
        out.append({"tile": tile, "p": round(float(arr[i]), 3)})
        if len(out) >= max(1, int(k)):
            break
    return out




# ---------------------------------------------------------------------------
# 裁剪 / 预处理
# ---------------------------------------------------------------------------


class _ThreadMutedStdout:
    """只静音“当前线程”的 stdout 代理。

    ``contextlib.redirect_stdout`` 换的是整个进程的 ``sys.stdout``：识别线程每次推理的那零点几秒里，
    别的线程（HTTP 接口、日志、测试）的输出会被一起吞掉。这里按线程记一个静音标记，别的线程照常输出。
    """

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._local = threading.local()

    def set_muted(self, muted: bool) -> None:
        self._local.muted = bool(muted)

    def _muted(self) -> bool:
        return bool(getattr(self._local, "muted", False))

    def write(self, s: str) -> int:
        if self._muted():
            return len(s)
        return self._stream.write(s)

    def flush(self) -> None:
        if not self._muted():
            self._stream.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


_MUTED_STDOUT_INSTALLED = False


def install_thread_muted_stdout() -> None:
    """给 ``sys.stdout`` 套上按线程静音的代理（服务进程启动识别线程前调用一次）。"""
    global _MUTED_STDOUT_INSTALLED
    stream = sys.stdout
    if stream is None or isinstance(stream, _ThreadMutedStdout):
        return
    _MUTED_STDOUT_INSTALLED = True
    sys.stdout = _ThreadMutedStdout(stream)


@contextlib.contextmanager
def _muted_stdout() -> Iterator[None]:
    """跑推理时不出进度行。只静音当前线程；stdout 被别的框架接管时宁可不静音，也不整进程吞输出。"""
    stream = sys.stdout
    if isinstance(stream, _ThreadMutedStdout):
        stream.set_muted(True)
        try:
            yield
        finally:
            stream.set_muted(False)
    elif _MUTED_STDOUT_INSTALLED:
        yield
    else:
        # 单线程入口（Streamlit 页面、命令行工具）：整进程静音没有副作用
        with contextlib.redirect_stdout(io.StringIO()):
            yield








def _can_early_stop_row(row: Mapping[str, Any], chunk: list[np.ndarray], allowed: set[str]) -> bool:
    """级联早停判定（纯概率）：两方向同牌且达高置信，且非高置信检测标签行（trusted 行仍需全方向一致）。"""
    if len(chunk) != 2:
        return False
    det_c = float(row.get("det_conf") if row.get("det_conf") is not None else (row.get("conf") or 0.0))
    if det_c >= TABLE_TRUST_CONF:
        return False
    i1, i2 = int(np.argmax(chunk[0])), int(np.argmax(chunk[1]))
    if i1 != i2:
        return False
    tile = class_to_tile(CLS_ORDER[i1])
    conf = float(chunk[0][i1])
    return tile in allowed and conf >= TABLE_CLS_CASCADE_CONF


def _apply_cls_vote_row(
    row: dict[str, Any], chunk: list[np.ndarray], allowed: set[str], *,
    debug: bool, classify_only: bool, rotations: Sequence[int],
) -> None:
    """单行分类投票与校准（从 _refine_table_rows 原投票循环原样提取，逻辑完全不变）。"""
    if not chunk:
        return
    preds: list[tuple[str, float, np.ndarray]] = []
    for p in chunk:
        idx = int(np.argmax(p))
        tile = class_to_tile(CLS_ORDER[idx])
        if tile in allowed:
            preds.append((tile, float(p[idx]), p))
    if not preds:
        return
    if len(preds) == 1 and len(rotations) == 1 and not classify_only and not debug:
        # 单方向快速复核（fast 帧新牌专用）：置信度门槛把关，不够就保留检测标签
        det_c = float(row.get('det_conf') if row.get('det_conf') is not None else (row.get('conf') or 0.0))
        tr1 = det_c >= TABLE_TRUST_CONF
        tile1, conf1, probs1 = preds[0]
        accept1 = conf1 >= (TABLE_CLS_STRONG if tr1 else TABLE_CLS_ACCEPT)
        if _perc_fast1_gate():
            accept1 = accept1 and _perc_fast1_accept(str(row.get('det_tile') or row.get('tile') or ''), tile1, conf1)
        if accept1:
            cal_t, _ = _calibrate_tile_label(tile1, conf1, probs1, _TILE_CLASSES)
            row['tile'] = cal_t
            row['conf'] = round(float(conf1), 3)
            row['cls_source'] = 'cls_fast1'
        # 注意：本分支刻意不改 class_top3/cls_conf/cls_tile 原写入条件，保证 TableMemory 默认记忆输入完全不变。
        return
    counts = Counter(tile for tile, _, _ in preds)
    if len(chunk) == 4 and _perc_rot4_gate():
        top_n = max(counts.values())
        tied = [t for t, n in counts.items() if n == top_n]
        top_tile = max(tied, key=lambda t: max(c for tt, c, _ in preds if tt == t))
        votes = counts[top_tile]
    else:
        top_tile, votes = counts.most_common(1)[0]
    best_conf, best_probs = max(
        ((c, p) for t, c, p in preds if t == top_tile), key=lambda x: x[0]
    )
    if debug or row.get("class_top3") is None:
        row["class_top3"] = _top3_probs(best_probs, allowed)
        row["cls_conf"] = round(best_conf, 3)
        row["cls_tile"] = top_tile
    if classify_only:
        return
    det_conf = float(
        row.get("det_conf") if row.get("det_conf") is not None else (row.get("conf") or 0.0)
    )
    trusted = det_conf >= TABLE_TRUST_CONF
    if trusted:
        if debug:
            return
        accept = votes >= len(chunk) and best_conf >= TABLE_CLS_STRONG
        if not accept:
            det_tile0 = str(row.get("det_tile") or row.get("tile") or "")
            new_tile, new_conf = _remap_trusted_det(
                det_tile0, det_conf, top_tile, votes, best_conf,
            )
            if new_tile != str(row.get("tile") or ""):
                row["tile"] = new_tile
                row["conf"] = round(float(new_conf), 3)
                row["cls_source"] = "det_remap"
            return
    else:
        accept = (
            (votes >= 3 and best_conf >= TABLE_CLS_MIN)
            or (votes >= 2 and best_conf >= TABLE_CLS_ACCEPT)
        )
        if not accept:
            return
    if best_probs is not None:
        cal_tile, cal_conf = _calibrate_tile_label(top_tile, best_conf, best_probs, _TILE_CLASSES)
        if cal_tile != top_tile:
            top_tile, best_conf = cal_tile, cal_conf
    if top_tile != str(row.get("tile") or ""):
        row["tile"] = top_tile
        row["conf"] = round(best_conf, 3)
        row["cls_source"] = "cls_vote"
    else:
        row["conf"] = round(max(float(row.get("conf") or 0.0), best_conf), 3)
        row["cls_source"] = row.get("cls_source") or "cls_vote"


# PERC_arch 第三步：分类/投票/复核方法已搬至 mahjong.vision_classify.GlassesVisionClassifyMixin
from mahjong.vision_classify import CLS_BATCH_SIZE, TABLE_CLS_ROTATIONS, GlassesVisionClassifyMixin
from mahjong.vision_detect import GlassesVisionDetectMixin
from mahjong.vision_hand import GlassesVisionHandMixin
from mahjong.vision_backend import (  # noqa: F401
    GlassesVisionBackendMixin,
    _ENGINE_LOCK,
    _ort_providers,
    _register_cuda_dll_dirs,
    default_classifier_path,
    get_vision_engine,
    reset_vision_engine,
)


from mahjong.vision_analyze import GlassesVisionAnalyzeMixin

class GlassesVision(GlassesVisionClassifyMixin, GlassesVisionDetectMixin, GlassesVisionHandMixin, GlassesVisionBackendMixin, GlassesVisionAnalyzeMixin):

    """自动识别引擎：封装 ONNX 检测器与分类器（线程安全，懒加载）。"""

    def __init__(
        self,
        detector_path: str | Path = DETECTOR_MODEL,
        classifier_path: str | Path | None = None,
    ) -> None:
        self.detector_path = Path(detector_path)
        self.classifier_path = Path(classifier_path) if classifier_path else default_classifier_path()
        self._lock = threading.Lock()
        self._detector: Any = None
        self._classifier: Any = None
        self._hand_detector: Any = None
        self._ov_cls: Any = None
        self._ov_out: Any = None
        self._warmed = False
        self.load_error: Optional[str] = None
        self._meld_roi_count = 0   # Step 5A-R2：副露带 ROI 每 4 个 ROI 帧追加一次（下家/对家）

    @property
    def available(self) -> bool:
        return self.detector_path.exists() and self.classifier_path.exists() and cv2 is not None

    @property
    def warmed(self) -> bool:
        return self._warmed



    # ------------------------------------------------------------------ 基础推理



    # ------------------------------------------------------------------ 手牌





    # ------------------------------------------------------------------ 对外接口
    def analyze_frame(
        self,
        frame: np.ndarray,
        rules: Mapping[str, Any],
        fast: bool = False,
        known_boxes: Optional[Sequence[Sequence[float]]] = None,
        debug: bool = False,
        skip_hand: bool = False,
        hand_boxes_hint: Optional[Sequence[Sequence[float]]] = None,
        roi: Optional[bool] = None,
        cluster_duplicates: bool = False,
        table_detect_mode: str = "default",
        cls_cascade: bool = False,
        strict_readability: bool = False,
        use_perspective_crop: bool = False,
        withhold_plain_white: bool = False,
        withhold_ghost_white: bool = False,
    ) -> dict[str, Any]:
        """识别一帧：本家手牌 + 桌面可见牌（按区域）。

        ``fast=True`` 时跳过桌面牌的分类复核（只用检测标签），用于播放时识别线程跟不上、
        需要优先保证画面与结果新鲜的场景；手牌识别流程不受影响。

        ``known_boxes``：牌桌记忆里已锁定的牌框（当前帧坐标）。与这些框重合的桌面牌
        不再送分类复核（牌名/归属由记忆负责），只保留检测结果用于位置匹配，省分类耗时。

        ``skip_hand=True``：跳过本家手牌整条分支（YOLO 手牌检测 + 聚类 + 分类），返回空的
        ``hand``/``hand_tiles`` 且 ``hand_skipped=True``。只给“手牌已锁定”的快速帧用：
        手牌锁定后不再逐帧重认，省掉约 0.45s/帧（见 live_server 的 fast 帧）。
        ``hand_boxes_hint``：跳过手牌识别时，用上一帧手牌框（可经运动矩阵变换）继续做
        “手牌横带”过滤，避免手拿得高时手牌被当成桌面牌。

        ``debug=True``：识别诊断模式。对**所有**桌面牌候选都跑一次分类、记录分类 Top3 概率，
        并返回每个原始检测的 ``det_diag``（含被过滤掉的框及原因）。不改变任何识别结果，
        只在诊断开启时使用（关闭时不产生额外推理）。

        可选实验开关（默认全部关闭，保持默认行为不变）：
        - ``table_detect_mode="wide_once"``：桌面候选只用一次覆盖中央与四家副露带的宽 ROI 放大检测；
          当 ``skip_hand=True`` 且非 ``debug`` 时整帧 ``_detect`` 对手牌无用途，一并跳过（少跑一次 D-FINE）。
        - ``cls_cascade=True``：桌面分类级联早停（首跑 0/90 两方向，非 trusted 行同牌高置信直过，其余补 180°）。
        - ``use_perspective_crop=True``：桌面分类裁剪改用透视四点校正（失败回退普通 stretch）。
        - ``strict_readability=True``：``readable=False`` 的桌面行不放进主 ``table``，移入 ``table_withheld``。
        - ``withhold_plain_white=True``：判白板但拉普拉斯清晰度 <150（多为无纹理白色侧面）时把该行牌名改为 ``'?'``
          （位置框保留给跟踪保活，原判名记 ``candidate_tile``，``readable=False``、``vis_state='side'``）。
        - ``withhold_ghost_white=True``：幽灵白板防护。判白板且 ``det_conf < 0.40`` 且 ``sharpness < 150``
          （低检测置信 + 无纹理，典型为白色侧壁/筹码/牌背误认）时把该行牌名改为 ``'?'``
          （同样保留位置框、原判名记 ``candidate_tile``、``withhold_reason='low_conf_low_texture_white'``）。
        """
        from .rules import get_tile_spec

        spec = get_tile_spec(rules)
        allowed = set(spec.tiles)
        h, w = frame.shape[:2]
        tmode = str(table_detect_mode or "default")
        wide_once = tmode == "wide_once"
        roi_only = tmode == "roi_only"
        # skip_hand=True 时手牌候选/救援均不用整帧 dets；wide_once/roi_only 下桌面也不用整帧 → 整帧检测可跳过
        skip_full_detect = bool((wide_once or roi_only) and skip_hand and not debug)
        if skip_full_detect:
            dets = []
        else:
            with self._lock:
                dets = self._detect(frame)
            dets = [d for d in dets if d["tile"] in allowed]
        hand_rows, hand_tiles, repaired, band_src, rescued_ids = self._stage_hand_rows(
            frame, dets, allowed, skip_hand, hand_boxes_hint,
        )

        # 2) 桌面可见牌（手牌区域之外）：整帧候选 + 中央区域局部放大候选 → 非牌面过滤 → 去重 → 分类复核
        table_rows: list[dict[str, Any]] = []
        rejected = {"oversize": 0, "back": 0, "face": 0, "hand": 0}
        debug_dets: dict[int, dict[str, str]] = {}   # 仅诊断模式：det_id → 处理结果
        # 本家手牌在画面里实际占的横带：手拿高/拿低时界线上移，手牌会被当成桌面牌
        hand_band = _hand_band(band_src)
        # 桌面候选阶段守卫：if _roi_redetect_enabled() and not fast（逐字位于 _stage_table_dets 内）
        table_dets = self._stage_table_dets(
            frame, dets, allowed, h, w, hand_band, fast, roi, wide_once, roi_only,
        )
        table_rows = self._stage_table_filter(
            frame, table_dets, dets, rescued_ids, wide_once, roi_only, skip_hand, debug,
            h, w, band_src, hand_band, rejected, debug_dets, table_rows,
        )
        self._stage_table_refine(
            frame, table_rows, allowed, known_boxes, debug, fast, cluster_duplicates,
            cls_cascade, use_perspective_crop,
        )
        table_rows, table_withheld, by_zone, det_diag = self._stage_table_finalize(
            frame, table_rows, allowed, table_dets, rejected, debug_dets, debug,
            withhold_plain_white, withhold_ghost_white, strict_readability,
        )
        return self._assemble_result(
            hand_rows, hand_tiles, repaired, skip_hand, table_rows, by_zone, dets,
            rejected, w, h, strict_readability, debug, table_withheld, det_diag,
        )


















# 后端单例延迟解析：把主类注入 vision_backend，保持 get_vision_engine 逐字不变且单例共享。
from mahjong import vision_backend as _vision_backend
_vision_backend.GlassesVision = GlassesVision

# 仅保留 2 个已声明的主模块动态代理（兼容 monkeypatch），其余依赖走 vision_common/vision_gates 正规 import
from mahjong import vision_analyze as _vision_analyze

# 既有测试会对 vision_auto._fast_new_cls_enabled / classify_visibility 做 monkeypatch；
# 以主模块代理注入，使阶段方法内按原名调用时仍解析到当前主模块绑定（零行为变化）。
def _va_fast_new_cls_enabled() -> bool:
    return globals()["_fast_new_cls_enabled"]()


def _va_classify_visibility(frame, row, *, median_w=None):
    return globals()["classify_visibility"](frame, row, median_w=median_w)


_vision_analyze._fast_new_cls_enabled = _va_fast_new_cls_enabled
_vision_analyze.classify_visibility = _va_classify_visibility


def __getattr__(name: str):
    # _ENGINE 的单一来源在 vision_backend；动态转发以保住 reset_vision_engine 后的一致性
    if name == "_ENGINE":
        return getattr(_vision_backend, "_ENGINE")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
