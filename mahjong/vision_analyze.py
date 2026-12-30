"""感知层 analyze_frame 阶段编排 Mixin（PERC_arch 第七步）。

从 mahjong/vision_auto.GlassesVision.analyze_frame 按原有连续阶段块逐字提取为私有方法；
主类 analyze_frame 仅保留入口设置、原有早退分支与按序阶段调用，计算顺序/阈值/self 写入次序不变。
共享纯常量/纯函数从 vision_common 与 vision_gates 正规 import，不再运行期注入；
仅 3 个已声明代理保留主模块绑定（_fast_new_cls_enabled/classify_visibility/TABLE_CLS_ROTATIONS）。
"""
from __future__ import annotations

import os
from typing import Any, Mapping, Optional, Sequence

import cv2
import numpy as np

from mahjong.vision_common import (  # noqa: F401
    CLS_ORDER,
    HAND_BAND_OVERLAP,
    HAND_CLS_MIN,
    HAND_TTA_CONF,
    TABLE_FACE_MIN,
    TABLE_MAX_AREA_FRAC,
    TABLE_MIN_CONF,
    TABLE_NMS_IOU,
    TABLE_SAME_LABEL_IOU,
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
class GlassesVisionAnalyzeMixin:
    """analyze_frame 的连续阶段方法集合；不定义 __init__，共享宿主实例状态。"""


    def _stage_hand_rows(
        self, frame, dets, allowed, skip_hand, hand_boxes_hint,
    ) -> Any:
        # 1) 本家手牌：候选框聚类 → 分类（低置信度追加翻转/多裁剪复核）→ 按从左到右排序
        #    skip_hand：手牌已锁定，跳过整条手牌分支（连 YOLO 手牌检测也不跑）
        clusters = [] if skip_hand else self._cluster_candidates(
            self._hand_candidates(frame, dets, allowed)
        )
        clusters.sort(key=lambda cl: -max(float(c.get("conf") or 0.0) for c in cl))
        clusters = clusters[:14]
        clusters.sort(key=lambda cl: min(float(c["box"][0]) for c in cl))

        stage1_tensors: list[np.ndarray] = []
        stage1_spans: list[tuple[int, int]] = []
        for cl in clusters:
            ts = self._hand_stage1_tensors(frame, cl)
            stage1_spans.append((len(stage1_tensors), len(stage1_tensors) + len(ts)))
            stage1_tensors.extend(ts)
        stage1_probs = self._classify_tensors(stage1_tensors)
        cluster_probs: list[Optional[np.ndarray]] = []
        for start, end in stage1_spans:
            chunk = stage1_probs[start:end]
            cluster_probs.append(np.mean(np.stack(chunk), axis=0) if chunk else None)

        tta_tensors: list[np.ndarray] = []
        tta_spans: list[tuple[int, int, int]] = []
        for i, cl in enumerate(clusters):
            probs = cluster_probs[i]
            if probs is not None and float(probs.max()) >= HAND_TTA_CONF:
                continue
            ts = self._hand_tta_tensors(frame, cl)
            tta_spans.append((i, len(tta_tensors), len(tta_tensors) + len(ts)))
            tta_tensors.extend(ts)
        if tta_tensors:
            tta_probs = self._classify_tensors(tta_tensors)
            for i, start, end in tta_spans:
                chunk = tta_probs[start:end]
                if chunk:
                    cluster_probs[i] = np.mean(np.stack(chunk), axis=0)

        hand_rows: list[dict[str, Any]] = []
        for cl, probs in zip(clusters, cluster_probs):
            best = max(cl, key=lambda c: float(c.get("conf") or 0.0))
            if probs is None:
                tile, conf = str(best["tile"]), float(best.get("conf") or 0.0)
            else:
                idx = int(np.argmax(probs))
                conf = float(probs[idx])
                tile = class_to_tile(CLS_ORDER[idx]) or str(best["tile"])
                if conf < HAND_CLS_MIN:
                    tile, conf = str(best["tile"]), float(best.get("conf") or 0.0)
            if tile not in allowed:
                continue
            # 用簇内检测框的并集作为展示框（YOLO 框可能偏紧、D-FINE 框可能偏松）
            xs1 = min(float(c["box"][0]) for c in cl)
            ys1 = min(float(c["box"][1]) for c in cl)
            xs2 = max(float(c["box"][2]) for c in cl)
            ys2 = max(float(c["box"][3]) for c in cl)
            hand_rows.append({
                "tile": tile,
                "conf": round(float(conf), 3),
                "box": [round(xs1, 1), round(ys1, 1), round(xs2, 1), round(ys2, 1)],
            })
        hand_rows.sort(key=lambda r: r["box"][0])
        # 手牌绿背门（默认开 MAHJONG_HAND_BACK_GATE=1）：扣着的手牌露出绿背被误分类成白板等，直接丢行
        if _hand_back_gate_enabled():
            hand_rows, _hb_rej = _hand_back_reject(frame, hand_rows)
        # 按相邻牌等宽间距拆开合并框、检查缺口补漏检（只在高置信度时补，补不到就保持原样）
        hand_rows, repaired = ([], 0) if skip_hand else self._repair_hand_rows(frame, hand_rows, allowed)
        hand_rows.sort(key=lambda r: r["box"][0])
        # 1b) 手牌带上方被当桌面牌 oversize 拒掉的手牌/手牌合并框回收（实测 f0061 5条、f0064 5条+白板）：
        #     手拿高时手牌中心会高过 HAND_ZONE_Y，进不了手牌候选，又被桌面牌面积上限拒掉。
        late_rows, rescued_ids = ([], set()) if skip_hand else self._rescue_hand_oversize(
            frame, dets, hand_rows, allowed
        )
        if late_rows:
            hand_rows = sorted(hand_rows + late_rows, key=lambda r: r["box"][0])
            repaired += len(late_rows)
        # 绿背门复查（关键）：_repair_hand_rows 的缺口补漏/拆框与 oversize 回收都在前置门之后追加行，
        # 实测绿背期会在补漏阶段重新补出 2 个绿背框并标成白板（repaired=True，绿占比 0.43）。最终输出前必须再过一遍。
        if _hand_back_gate_enabled():
            hand_rows, _hb_rej2 = _hand_back_reject(frame, hand_rows)
        hand_tiles = [r["tile"] for r in hand_rows]

        # skip_hand：手牌框用上一帧的提示框（已按运动变换）继续做横带过滤，只用于过滤、不输出
        band_src: list[Any] = hand_rows
        if skip_hand:
            band_src = [
                {"box": [float(v) for v in b[:4]]}
                for b in (hand_boxes_hint or ())
                if b is not None and len(b) >= 4
            ]
        return hand_rows, hand_tiles, repaired, band_src, rescued_ids


    def _stage_table_dets(
        self, frame, dets, allowed, h, w, hand_band, fast, roi, wide_once, roi_only,
    ) -> Any:
        # 桌面牌候选：整帧检测 + 中央牌堆区域的局部放大检测。
        # 整帧检测输入被缩到 640 宽，牌堆里每张牌只剩 ~35×20 像素，斜着挤在一起的牌经常被框成
        # 两三张一张的大框或直接漏检；把中央区域裁出来放大再检测一次，同样的模型能多检出 1 倍以上
        # 的单张框。局部检测只在真实模型加载后、且不是 fast 模式时做（fast 模式优先保证画面新鲜）。
        table_dets: list[dict[str, Any]] = []
        use_roi = (not fast) if roi is None else bool(roi)
        if wide_once:
            # 桌面候选只来自单次宽桌 ROI（覆盖中央 + 上/下/对/我副露带），不再混入整帧桌面小框
            wroi = _wide_table_roi_box(w, h, hand_band)
            if wroi is not None and getattr(self, "_detector", None) is not None:
                rx1, ry1, rx2, ry2 = wroi
                with self._lock:
                    w_dets = self._detect(frame[ry1:ry2, rx1:rx2])
                for i, d in enumerate(w_dets):
                    if str(d["tile"]) not in allowed:
                        continue
                    bx = d["box"]
                    table_dets.append({
                        "tile": d["tile"], "raw_name": d.get("raw_name", ""),
                        "conf": float(d["conf"]),
                        "box": [bx[0] + rx1, bx[1] + ry1, bx[2] + rx1, bx[3] + ry1],
                        "_det_id": i, "_roi": True,
                    })
        elif not roi_only:
            for i, d in enumerate(dets):
                dd = dict(d)
                dd["_det_id"] = i
                dd["_roi"] = False
                table_dets.append(dd)
        # ``roi=False``：跳过中央牌堆局部放大检测（约 200ms/帧），仍保留桌面牌分类复核；
        # 在线调度隔帧开启（见 live_server），兼顾召回与帧率。缺省 None = 旧行为（非 fast 才做 ROI）。
        if (not wide_once) and use_roi and getattr(self, "_detector", None) is not None:
            roi = _table_roi_box(w, h, hand_band)
            if roi is not None:
                rx1, ry1, rx2, ry2 = roi
                with self._lock:
                    roi_dets = self._detect(frame[ry1:ry2, rx1:rx2])
                next_id = len(table_dets)
                for d in roi_dets:
                    bx = d["box"]
                    table_dets.append({
                        "tile": d["tile"],
                        "raw_name": d.get("raw_name", ""),
                        "conf": float(d["conf"]),
                        "box": [bx[0] + rx1, bx[1] + ry1, bx[2] + rx1, bx[3] + ry1],
                        "_det_id": next_id,
                        "_roi": True,
                    })
                    next_id += 1
                # Step 5A-R2：副露带 ROI（下家/对家）。副露带召回仅 81.3%，中心牌堆 ROI 覆盖不到；
                # 每 4 个 ROI 帧追加一次（控制 ~2 次额外裁切的摊销成本），MAHJONG_MELD_ROI=0 回退。
                if _meld_roi_enabled():
                    self._meld_roi_count += 1
                    if self._meld_roi_count % 4 == 0:
                        for mb in _meld_roi_boxes(w, h):
                            mx1, my1, mx2, my2 = mb
                            with self._lock:
                                meld_dets = self._detect(frame[my1:my2, mx1:mx2])
                            for d in meld_dets:
                                bx = d["box"]
                                table_dets.append({
                                    "tile": d["tile"],
                                    "raw_name": d.get("raw_name", ""),
                                    "conf": float(d["conf"]),
                                    "box": [bx[0] + mx1, bx[1] + my1, bx[2] + mx1, bx[3] + my1],
                                    "_det_id": next_id,
                                    "_roi": True,
                                })
                                next_id += 1
        # C_perc_r6 候选：挤牌重叠漏检（框偏移/漏框）的检测输入侧补救——对桌面牌堆 ROI 做
        # 横向分块 + 放大二次检测，提高稠密牌区在检测器 640 输入中的相对分辨率。默认关，
        # 关闭时零额外调用、零字典键变化；触发需当前帧候选数达到拥挤门限，避免空桌增耗时/增 FP。
        if _roi_redetect_enabled() and not fast and getattr(self, "_detector", None) is not None:
            _scale, _conf, _min_dets, _parts = _roi_redetect_cfg()
            _rroi = _wide_table_roi_box(w, h, hand_band) or _table_roi_box(w, h, hand_band)
            if _rroi is not None and len(table_dets) >= _min_dets:
                _next = len(table_dets)
                for _sx1, _sy1, _sx2, _sy2 in _roi_redetect_subboxes(_rroi, _parts):
                    _crop = frame[_sy1:_sy2, _sx1:_sx2]
                    if _crop.size == 0:
                        continue
                    if _scale != 1.0:
                        _crop = cv2.resize(_crop, None, fx=_scale, fy=_scale, interpolation=cv2.INTER_LINEAR)
                    with self._lock:
                        _sub_dets = self._detect(_crop)
                    for d in _sub_dets:
                        if float(d.get("conf") or 0.0) < _conf:
                            continue
                        bx = d["box"]
                        table_dets.append({
                            "tile": d["tile"],
                            "raw_name": d.get("raw_name", ""),
                            "conf": float(d["conf"]),
                            "box": [bx[0] / _scale + _sx1, bx[1] / _scale + _sy1,
                                    bx[2] / _scale + _sx1, bx[3] / _scale + _sy1],
                            "_det_id": _next,
                            "_roi": True,
                            "_roi2": True,
                        })
                        _next += 1
        return table_dets


    def _stage_table_filter(
        self, frame, table_dets, dets, rescued_ids, wide_once, roi_only, skip_hand, debug, h, w, band_src, hand_band, rejected, debug_dets, table_rows,
    ) -> Any:
        rescued_boxes = (
            [dets[k]["box"] for k in range(len(dets)) if k in rescued_ids]
            if rescued_ids and (wide_once or roi_only) and not skip_hand else []
        )
        for d in table_dets:
            det_i = int(d["_det_id"])
            is_rescued = (det_i in rescued_ids) if not (wide_once or roi_only) else any(
                _iou(d["box"], rb) > 0.5 for rb in rescued_boxes
            )
            if is_rescued:
                if debug:
                    debug_dets[det_i] = {"status": "hand", "reject_reason": "oversize_hand_rescued"}
                continue
            x1, y1, x2, y2 = d["box"]
            bw, bh = x2 - x1, y2 - y1
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            zone = zone_of_box(cx, cy, w, h)
            if zone == "hand":
                if debug:
                    debug_dets[det_i] = {"status": "hand", "reject_reason": "hand_zone"}
                continue
            if _in_hand_band(d["box"], hand_band):
                # 与已识别手牌框几乎不重叠的检测，多半是摆在手牌前的副露（碰/吃/杠）或漏检的手牌；
                # 不能整条横带一刀切（实测 f0302/f0303 的碰 2万×3、3/4/5条 都被 hand_band 丢掉了）。
                if _hand_band_overlap(d["box"], band_src) >= HAND_BAND_OVERLAP:
                    rejected["hand"] += 1
                    if debug:
                        debug_dets[det_i] = {"status": "rejected", "reject_reason": "hand_band"}
                    continue
            if float(d["conf"]) < TABLE_MIN_CONF:
                if debug:
                    debug_dets[det_i] = {"status": "rejected", "reject_reason": "low_conf"}
                continue
            if bw < 0.02 * w or bh < 0.015 * h or bw > 0.30 * w:
                if debug:
                    debug_dets[det_i] = {"status": "rejected", "reject_reason": "size"}
                continue
            # 一张牌的框不可能占到画面 1.2% 以上：桌面中央骰子盘常被整体框成“一张牌”（实测 388×188，
            # 是真牌的 3 倍），这种大框还会在跟踪时把旁边的真牌检测吸走
            if bw * bh > TABLE_MAX_AREA_FRAC * w * h:
                rejected["oversize"] += 1
                if debug:
                    debug_dets[det_i] = {"status": "rejected", "reject_reason": "oversize"}
                continue
            if _looks_like_tile_back(frame, d["box"]):
                rejected["back"] += 1
                if debug:
                    debug_dets[det_i] = {"status": "rejected", "reject_reason": "tile_back"}
                continue
            # Step R6（方案B-2/3）：桌面中央“宽扁夹具”门——骰子盘常被框成局部大框
            # （实测 [790,364,972,433] 宽高比2.64，中心(0.46,0.37)）被分类器读成 1筒0.908，
            # 开局就污染牌池。真麻将牌宽高比 <2（立牌更高）；中心椭圆内宽高比>=2.2 的框判为夹具。
            # 注意：阈值为经验值（骰子盘宽高比临界在 2.4~2.6），误杀率待 Phase A 可见性数据集标定；
            # 默认关（=0）：R8 实测该门在 280–320s 把中央横放的真牌（宽高比>2.2）当夹具拒掉，
            # 桌面行 16→12、配对召回 0.84→0.46；需要时 MAHJONG_FIXTURE_GATE=1 手动开启。
            if str(os.environ.get("MAHJONG_FIXTURE_GATE", "0")).strip().lower() not in ("0", "false", "off", "no", ""):
                _cxn = ((x1 + x2) / 2.0) / float(w)
                _cyn = ((y1 + y2) / 2.0) / float(h)
                if bw >= 2.2 * bh and abs(_cxn - 0.46) <= 0.12 and abs(_cyn - 0.37) <= 0.10:
                    rejected["fixture"] = rejected.get("fixture", 0) + 1
                    if debug:
                        debug_dets[det_i] = {"status": "rejected", "reject_reason": "center_fixture"}
                    continue
            # Step 5B-R5：贴画面左右边缘的细长“立牌条”剔除——牌墙/侧立牌的白色侧面
            # 是一大片米白（通过牌面过滤），被分类器读成“白板”等（实测 t=44 右侧
            # [1874,282,1920,380] 宽46高98 → 白板0.985）。真牌河牌不会紧贴画面边且高宽比>1.6。
            _touches_edge = d["box"][0] <= 2 or d["box"][2] >= w - 2
            if _touches_edge and bh > 1.6 * bw:
                rejected["edge"] = rejected.get("edge", 0) + 1
                if debug:
                    debug_dets[det_i] = {"status": "rejected", "reject_reason": "edge_sliver"}
                continue
            face_s = float(tile_face_fraction(frame, d["box"]))
            if face_s < TABLE_FACE_MIN:
                rejected["face"] += 1
                if debug:
                    debug_dets[det_i] = {"status": "rejected", "reject_reason": "not_tile_face"}
                continue
            if debug:
                debug_dets[det_i] = {"status": "kept", "reject_reason": ""}
            q = _crop_quality(frame, d["box"])
            table_rows.append({
                "tile": d["tile"],
                "zone": zone,
                "conf": round(float(d["conf"]), 3),
                "box": [round(v, 1) for v in d["box"]],
                # 诊断/追踪用：检测编号、检测置信度与检测标签（分类复核前的原值）
                "det_id": det_i,
                "det_conf": round(float(d["conf"]), 3),
                "det_tile": str(d["tile"]),
                "roi": bool(d.get("_roi")),
                "face_score": round(face_s, 3),
                # 画面质量（清晰度/亮度/对比度/综合分）：供 TableMemory 决定该帧是否作牌名证据
                "sharpness": q["sharpness"],
                "brightness": q["brightness"],
                "contrast": q["contrast"],
                "quality": q["quality"],
            })
        # 桌面牌挤在一起（斜视角）时，旧规则里的“中心落在对方框内”会把相邻牌当重复框丢掉
        # （实测 59 帧里 24 条标注因此变成漏检）；生产改只用 IoU + 同牌名 IoU 去重。
        table_rows = _dedupe_rows(
            table_rows, TABLE_NMS_IOU, same_iou=TABLE_SAME_LABEL_IOU, geometric=False,
            center_dup_dist=float(os.environ.get("MAHJONG_CENTER_DUP_DIST", "0") or 0),
        )
        return table_rows


    def _stage_table_refine(
        self, frame, table_rows, allowed, known_boxes, debug, fast, cluster_duplicates, cls_cascade, use_perspective_crop,
    ) -> Any:
        if not fast or debug:
            if known_boxes and not debug:
                known = [list(b[:4]) for b in known_boxes if b is not None and len(b) >= 4]
                for r in table_rows:
                    if _box_in_known(r["box"], known):
                        r["cls_skipped"] = True   # 已知牌框：未做分类复核，牌名只是检测标签
                todo = [r for r in table_rows if not r.get("cls_skipped")]
            elif known_boxes and debug:
                # 诊断模式：已锁定的牌也要看到“分类模型会认成什么”（否则无法判断分类错还是记忆保护）
                known = [list(b[:4]) for b in known_boxes if b is not None and len(b) >= 4]
                locked_rows = [r for r in table_rows if _box_in_known(r["box"], known)]
                todo = [r for r in table_rows if not _box_in_known(r["box"], known)]
                if locked_rows:
                    self._refine_table_rows(frame, locked_rows, allowed, debug=True, classify_only=True)
            else:
                todo = table_rows
            # RT 十六轮 C1 候选：高置信检测标签行免复核（默认关 MAHJONG_REFINE_SKIP_HIGHCONF=0；
            # 关闭时 filter_highconf_rows 原样返回，行为与原来逐字节一致）。仅在非 debug 主链生效，
            # 诊断模式不跳（必须能看到分类模型会认成什么）。
            if not debug:
                todo, _hc_skipped = _refine_highconf_filter(todo)
            self._refine_table_rows(
                frame, todo, allowed, debug=debug, cluster_duplicates=bool(cluster_duplicates),
                cls_cascade=cls_cascade, use_perspective=use_perspective_crop,
            )
        elif _fast_new_cls_enabled() and table_rows:
            # fast 追赶帧：已锁定牌跳过分类，但新出现的牌仍做一次单方向分类复核（比检测标签准得多），
            # 避免 fast 帧新牌只用检测标签导致牌名错后锁错。MAHJONG_FAST_NEW_CLS=0 回退旧行为。
            known_fast = [list(b[:4]) for b in (known_boxes or ()) if b is not None and len(b) >= 4]
            todo_fast = ([r for r in table_rows if not _box_in_known(r['box'], known_fast)]
                         if known_fast else list(table_rows))
            if todo_fast:
                # 候选B：det 标签是风向牌的行走多方向复核（0/90/180），避免单方向 0° 误判并首帧锁名；
                # 其余行仍走单方向 fast。默认关（MAHJONG_FAST_WIND_FULL=0）时 _partition 返回 (空, 全部)，
                # 只走一次单方向 refine，行为与原来完全一致。
                wind_rows, other_rows = _partition_fast_rows(todo_fast, _fast_wind_full_enabled())
                if other_rows:
                    self._refine_table_rows(
                        frame, other_rows, allowed, debug=False,
                        cluster_duplicates=bool(cluster_duplicates), rotations=(0,),
                    )
                if wind_rows:
                    self._refine_table_rows(
                        frame, wind_rows, allowed, debug=False,
                        cluster_duplicates=bool(cluster_duplicates), rotations=TABLE_CLS_ROTATIONS,
                    )
        return None


    def _stage_table_finalize(
        self, frame, table_rows, allowed, table_dets, rejected, debug_dets, debug, withhold_plain_white, withhold_ghost_white, strict_readability,
    ) -> Any:
        table_rows.sort(key=lambda r: (-r["conf"], r["zone"]))
        # C_perc_r5 候选：挤牌重叠的合并宽框拆分（默认关 MAHJONG_SPLIT_MERGED=0）。
        # 只在开启时把"一个宽框盖住两张相邻牌"的框拆成两个并分类，补回被挤掉的漏检；关闭时逐字节不变。
        if _split_merged_enabled():
            table_rows, _sp_ev = self._det_box_split(frame, table_rows, allowed)
            if _sp_ev:
                rejected["box_split"] = rejected.get("box_split", 0) + len(_sp_ev)
                table_rows.sort(key=lambda r: (-r["conf"], r["zone"]))
        # 可见性七态分级与标准输入字段（新增键，不改变原 tile/conf/box 语义）
        widths = sorted(
            (float(r["box"][2]) - float(r["box"][0])) for r in table_rows
            if r.get("box") and len(r["box"]) >= 4 and float(r["box"][2]) > float(r["box"][0])
        )
        median_w = widths[len(widths) // 2] if widths else None
        for r in table_rows:
            vis = classify_visibility(frame, r, median_w=median_w)
            r["vis_state"] = vis["vis_state"]
            r["readable"] = vis["readable"]
            r["angle_deg"] = vis["angle_deg"]
            r["angle_kind"] = vis["angle_kind"]
            r["face_score"] = vis["face_score"]
            r["cls_top3"] = list(r.get("class_top3") or [])
            if "_persp_fallback" in r:
                r.pop("_persp_fallback", None)
        # 无纹理白块防「白侧面误认白板」：判白板但框内几乎没有边框/刻字纹理（sharpness<150）时，
        # 输出 '?'（位置观测保留给 TableMemory 保活，不给具体牌名，原判名记 candidate_tile）。
        # 依据：实测真白板 GT 因边框线 sharpness 多在 392–1462，白侧面误认 sharpness 34–122。
        if withhold_plain_white:
            for r in table_rows:
                if str(r.get("tile") or "") == "白板" and float(r.get("sharpness") or 0.0) < 150.0:
                    r["candidate_tile"] = "白板"
                    r["withhold_reason"] = "low_texture_white"
                    r["tile"] = "?"
                    r["vis_state"] = "side"
                    r["readable"] = False
                    r["cls_top3"] = list(r.get("class_top3") or [])
            table_rows.sort(key=lambda r: (-r["conf"], r["zone"]))
        # 幽灵白板防护：低检测置信 + 无纹理的“白板”多为白色侧壁/筹码/牌背误认；同样输出 '?' 保位置不给牌名。
        if withhold_ghost_white:
            if withhold_ghost_white_rows(table_rows):
                table_rows.sort(key=lambda r: (-r["conf"], r["zone"]))
        # C_perc_r3 候选A：骰子盘/白色固定物被认成"白板"的抑制（默认开 MAHJONG_WHITE_FIX=1，=0 回退）。
        # 只丢"低 det_conf + 低 face_score"的白板行，真白板有其它高 face 帧支撑，轨迹仍会确认。
        if _white_fix_enabled():
            table_rows, _wf_rej = _white_fixture_reject(table_rows)
            if _wf_rej:
                rejected["white_fixture"] = rejected.get("white_fixture", 0) + _wf_rej
                table_rows.sort(key=lambda r: (-r["conf"], r["zone"]))
        # 开放集"是否牌面"拒绝门（C_perc_r2，默认关 MAHJONG_TILE_GATE=0）：用行字段给每张桌面候选
        # 打 p(是牌面)，低于阈值判为非牌整行丢弃，治"牌墙白侧面/立牌侧边/手/杂物被认成麻将"。
        # 只丢整行、不改任何保留行的 tile/conf/box；模型缺失或关闭时行为与原来完全一致。
        if _tile_gate_enabled():
            table_rows, _tg_rej = _apply_tile_gate(table_rows)
            if _tg_rej:
                rejected["tile_gate"] = rejected.get("tile_gate", 0) + _tg_rej
                table_rows.sort(key=lambda r: (-r["conf"], r["zone"]))
        table_withheld: list[dict[str, Any]] = []
        if strict_readability:
            keep_rows = []
            for r in table_rows:
                if r.get("readable"):
                    keep_rows.append(r)
                else:
                    r["candidate_tile"] = r.get("tile")
                    r["withhold_reason"] = r.get("vis_state")
                    table_withheld.append(r)
            table_rows = keep_rows
        by_zone: dict[str, list[str]] = {}
        for row in table_rows:
            by_zone.setdefault(row["zone"], []).append(row["tile"])

        det_diag: list[dict[str, Any]] = []
        if debug:
            by_det = {r.get("det_id"): r for r in (table_rows + table_withheld)}
            for d in table_dets:
                det_i = int(d["_det_id"])
                info = debug_dets.get(det_i) or {"status": "rejected", "reject_reason": "filtered"}
                row = by_det.get(det_i)
                det_diag.append({
                    "det_id": det_i,
                    "box": [round(float(v), 1) for v in d["box"]],
                    "tile": str(d["tile"]),
                    "conf": round(float(d["conf"]), 3),
                    "status": info["status"] if row is not None else (
                        info["status"] if info["status"] != "kept" else "duplicate"
                    ),
                    "reject_reason": info["reject_reason"] if row is not None or info["status"] != "kept" else "dedupe",
                    "class_top3": list(row.get("class_top3") or []) if row else [],
                    "class_conf": row.get("cls_conf") if row else None,
                    "class_tile": row.get("cls_tile", "") if row else "",
                    "zone": row.get("zone", "") if row else "",
                    "roi": bool(d.get("_roi")),
                })
        return table_rows, table_withheld, by_zone, det_diag


    def _assemble_result(
        self, hand_rows, hand_tiles, repaired, skip_hand, table_rows, by_zone, dets, rejected, w, h, strict_readability, debug, table_withheld, det_diag,
    ) -> Any:
        hand_conf = (
            sum(r["conf"] for r in hand_rows) / len(hand_rows) if hand_rows else 0.0
        )
        out: dict[str, Any] = {
            "hand": hand_rows,
            "hand_tiles": hand_tiles,
            "hand_conf": round(float(hand_conf), 3),
            "hand_repaired": repaired,
            "hand_skipped": bool(skip_hand),
            "table": table_rows,
            "table_by_zone": by_zone,
            "n_dets": len(dets),
            "table_rejected": rejected,
            # 原图宽高：HUD 把检测框（原图坐标）映射到 contain 显示的画面时使用
            "frame_w": int(w),
            "frame_h": int(h),
        }
        if strict_readability:
            out["table_withheld"] = table_withheld
        if debug:
            out["det_diag"] = det_diag
        return out
        return out


    def _det_box_split(self, frame: np.ndarray, rows: list[dict], allowed: set[str]) -> tuple[list[dict], list]:
        """C_perc_r5 候选：把挤在一起的合并宽框拆成两张牌（复用 det_box_split，带子框分类复核）。
        关闭/异常/无模块 → 原样返回 (rows, [])，与不启用逐字节一致。"""
        try:
            from .det_box_split import split_rows
        except Exception:
            return rows, []

        def _cls(fr, box):
            try:
                res = self._classify_crops(fr, [box])
                if not res:
                    return "", 0.0
                raw, conf = res[0]
                tile = class_to_tile(raw) or ""
                return (tile, float(conf)) if tile in allowed else ("", 0.0)
            except Exception:
                return "", 0.0

        try:
            return split_rows(rows, frame=frame, classify=_cls)
        except Exception:
            return rows, []


# 门控纯函数位于 vision_gates（其末尾回指 vision_auto），放在 Mixin 定义之后导入以避免循环。
from mahjong.vision_gates import (  # noqa: E402
    _apply_tile_gate,
    _fast_wind_full_enabled,
    _hand_back_gate_enabled,
    _hand_back_reject,
    _meld_roi_enabled,
    _partition_fast_rows,
    _roi_redetect_cfg,
    _roi_redetect_enabled,
    _roi_redetect_subboxes,
    _split_merged_enabled,
    _tile_gate_enabled,
    _white_fix_enabled,
    _white_fixture_reject,
    withhold_ghost_white_rows,
)

# RT 十六轮 C1：refine 层高置信免复核门控（独立新模块 refine_gates，无回指无循环）。
from mahjong.refine_gates import filter_highconf_rows as _refine_highconf_filter  # noqa: E402

# 已声明的 3 个主模块代理之一：TABLE_CLS_ROTATIONS 定义归属 vision_classify（末尾回指 vision_auto），
# 本轮不允许改 vision_classify，故常量直引；另两个动态代理由 vision_auto 注入（见执行日志）。
from mahjong.vision_auto import TABLE_CLS_ROTATIONS  # noqa: E402
