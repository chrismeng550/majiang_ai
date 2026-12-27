"""感知层分类 / 投票 / 复核 Mixin（PERC_arch 第三步）。

从 mahjong/vision_auto.GlassesVision 逐字搬入分类相关方法与仅服务分类的静态辅助；
共享 self 状态（_classifier/_ov_cls/_ov_out/_ensure_loaded）由宿主 GlassesVision 提供。
共享常量与其它辅助在 Mixin 定义之后从 vision_auto 单一来源导入，避免循环导入。
两个模块级投票函数 _can_early_stop_row / _apply_cls_vote_row 仍定义在 vision_auto，
并在本模块末尾以staticmethod别名挂到 Mixin 上（保持 monkeypatch 契约与符号身份）。
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np

# 分类默认参数常量（单一来源，vision_auto re-export）
CLS_BATCH_SIZE = 4            # 分类模型批量大小（实测 4 张/批吞吐最好）
TABLE_CLS_ROTATIONS = (0, 90, 180)   # 桌面牌分类复核方向（动态实测 0/90/180 与四方向 Top1 0.948 vs 0.956，耗时省约 25%）


class GlassesVisionClassifyMixin:
    """分类 / 投票 / 复核方法集合；不定义 __init__，共享宿主实例状态。"""


    def _classify_tensors(self, tensors: Sequence[np.ndarray], batch_size: int = CLS_BATCH_SIZE) -> list[np.ndarray]:
        """对一批已预处理的分类输入（CHW，[-1, 1]）做推理，返回每张图的 34 维概率向量。"""
        if not tensors:
            return []
        self._ensure_loaded()
        out: list[np.ndarray] = []
        ov_cls = getattr(self, "_ov_cls", None)
        if ov_cls is not None:
            for start in range(0, len(tensors), batch_size):
                chunk = tensors[start:start + batch_size]
                batch = np.stack(chunk).astype(np.float32)
                res = ov_cls(batch)
                probs = np.asarray(res[self._ov_out], dtype=np.float32)
                out.extend(np.asarray(row, dtype=np.float32) for row in probs)
            return out
        for start in range(0, len(tensors), batch_size):
            chunk = tensors[start:start + batch_size]
            batch = np.stack(chunk).astype(np.float32)
            probs = self._classifier.run(None, {"image": batch})[0]
            out.extend(np.asarray(row, dtype=np.float32) for row in probs)
        return out


    def _classify_probs(
        self, crops: Sequence[np.ndarray], mode: str = "letter", batch_size: int = CLS_BATCH_SIZE
    ) -> list[np.ndarray]:
        """对一批 BGR 裁剪图做单张分类，返回每张图的 34 维概率向量。"""
        if not crops:
            return []
        return self._classify_tensors([_to_cls_tensor(c, mode=mode) for c in crops], batch_size)


    def embed_crop(
        self, crop: np.ndarray, rotations: Sequence[int] = (0, 90, 180, 270)
    ) -> Optional[np.ndarray]:
        """分类模型的概率特征（34 维）：多方向平均后 L2 归一化，用于“按我教过的样本”相似度比对。

        实测同一张牌跨帧余弦相似度 0.95~1.0，不同牌平均 0.09（95 分位 0.27），比旧的 40×40 灰度模板
        稳定得多；旋转平均让斜着放的桌面牌也能和教过的样本对上。
        """
        if crop is None or getattr(crop, "size", 0) == 0:
            return None
        variants = [crop]
        for deg in rotations:
            k = int(round(float(deg) / 90.0)) % 4
            if k:
                variants.append(np.ascontiguousarray(np.rot90(crop, k)))
        try:
            probs = self._classify_probs(variants)
        except Exception:
            return None
        if not probs:
            return None
        vec = np.mean(np.stack([np.asarray(p, dtype=np.float32) for p in probs]), axis=0)
        vec = np.maximum(vec, 1e-6)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            return None
        return (vec / norm).astype(np.float32)


    def _classify_crops(self, frame: np.ndarray, boxes: Sequence[Sequence[float]]) -> list[tuple[str, float]]:
        """对裁剪出的牌面做单张分类，返回 (raw_name, prob)；保留旧接口供外部/测试使用。"""
        crops: list[np.ndarray] = []
        for box in boxes:
            crop = _crop_region(frame, box, trim_x=0.06, pad_y=0.06)
            if crop is None:
                crop = np.zeros((224, 224, 3), dtype=np.uint8)
            crops.append(crop)
        res: list[tuple[str, float]] = []
        for probs in self._classify_probs(crops):
            idx = int(np.argmax(probs))
            res.append((CLS_ORDER[idx], float(probs[idx])))
        return res


    @staticmethod
    def _table_crop_tensors(
        frame: np.ndarray, row: Mapping[str, Any], rotations: Sequence[int] = TABLE_CLS_ROTATIONS,
        use_perspective: bool = False,
    ) -> list[np.ndarray]:
        """桌面牌裁剪：收紧左右 6%、上下不补边，直接拉伸成正方形（stretch），按旋转角度裁多张。

        桌面牌框多为横长条（约 2:1）。实测 letterbox（等比缩到 224 后上下补灰边）会让牌面只占
        中间一条，分类器在真实牌堆上几乎全错（1条→9万、红中→白板）；stretch 后同一批牌框能稳定认对。

        ``use_perspective=True``（默认关）时先尝试透视四点校正后 warp 到正方形；四边形不可信回退原裁剪。
        """
        tensors: list[np.ndarray] = []
        if use_perspective:
            from .perspective_crop import crop_tensor_perspective

            ts, info = crop_tensor_perspective(
                frame, row["box"], rotations,
                fallback_fn=lambda f, b, rots: [
                    _to_cls_tensor(c, mode="stretch")
                    for r in rots
                    if (c := _crop_region(f, b, trim_x=0.06, pad_y=0.0, rot_k=int(r) // 90)) is not None
                ],
            )
            row["_persp_fallback"] = bool(info.get("fallback", True))
            if info.get("angle_deg") is not None and not info.get("fallback"):
                row["_persp_angle_deg"] = float(info["angle_deg"])
            return ts
        for rot in rotations:
            crop = _crop_region(frame, row["box"], trim_x=0.06, pad_y=0.0, rot_k=int(rot) // 90)
            if crop is not None:
                tensors.append(_to_cls_tensor(crop, mode="stretch"))
        return tensors


    @staticmethod
    def _rows_likely_same(a: Mapping[str, Any], b: Mapping[str, Any], label_a: str, label_b: str) -> bool:
        """两个桌面行是否指向同一张牌（用于动态链路只分类一次代表框）。"""
        ba, bb = a.get("box") or [], b.get("box") or []
        if len(ba) < 4 or len(bb) < 4:
            return False
        acx, acy = (float(ba[0]) + float(ba[2])) / 2.0, (float(ba[1]) + float(ba[3])) / 2.0
        bcx, bcy = (float(bb[0]) + float(bb[2])) / 2.0, (float(bb[1]) + float(bb[3])) / 2.0
        aw, ah = max(1.0, float(ba[2]) - float(ba[0])), max(1.0, float(ba[3]) - float(ba[1]))
        bw, bh = max(1.0, float(bb[2]) - float(bb[0])), max(1.0, float(bb[3]) - float(bb[1]))
        dist = max(abs(acx - bcx) / max(aw, bw), abs(acy - bcy) / max(ah, bh))
        same_label = bool(label_a and label_b and label_a == label_b)
        if same_label and dist <= 0.42:
            return True
        if dist <= 0.28:
            return True
        if same_label:
            a_area, b_area = aw * ah, bw * bh
            a_in_b = (bb[0] <= acx <= bb[2] and bb[1] <= acy <= bb[3])
            b_in_a = (ba[0] <= bcx <= ba[2] and ba[1] <= bcy <= ba[3])
            if a_in_b and a_area <= 0.72 * b_area:
                return True
            if b_in_a and b_area <= 0.72 * a_area:
                return True
        return False


    def _classify_boxes_single(
        self, frame: np.ndarray, boxes: Sequence[Sequence[float]], allowed: set[str]
    ) -> list[Optional[tuple[str, float]]]:
        """对一组手牌子框逐个分类，返回 ``[(牌名, 置信度) 或 None]``。"""
        crops: list[np.ndarray] = []
        for box in boxes:
            crop = _crop_region(frame, box, trim_x=0.0, pad_y=0.04)
            if crop is None:
                crop = np.zeros((224, 224, 3), dtype=np.uint8)
            crops.append(crop)
        out: list[Optional[tuple[str, float]]] = []
        for probs in self._classify_probs(crops):
            idx = int(np.argmax(probs))
            conf = float(probs[idx])
            tile = class_to_tile(CLS_ORDER[idx])
            if tile in allowed:
                out.append((tile, conf))
            else:
                out.append(None)
        return out


    def _refine_table_rows(
        self, frame: np.ndarray, rows: list[dict[str, Any]], allowed: set[str],
        debug: bool = False, classify_only: bool = False, cluster_duplicates: bool = False,
        rotations: Optional[Sequence[int]] = None,
        cls_cascade: bool = False, use_perspective: bool = False,
    ) -> None:
        """桌面牌牌名复核（原地修改 ``rows``）。

        每个框按 stretch 拉伸裁剪（收紧左右 6%）做 0°/90°/180°/270° 四个方向的分类，按方向投票：
        - 至少 3 个方向一致且最高置信度 >= ``TABLE_CLS_MIN`` → 采用该牌名；
        - 2 个方向一致且最高置信度 >= ``TABLE_CLS_ACCEPT`` → 采用该牌名；
        - 高置信度检测标签（det_conf >= ``TABLE_TRUST_CONF``）只在四方向一致且置信度
          >= ``TABLE_CLS_STRONG`` 时才改判（避免分类器低置信度猜测覆盖可靠的检测标签）；
        - 其余保留检测模型牌名/置信度。

        ``cluster_duplicates=True``（动态链路）：同一张牌被整帧/局部放大检测重复框了多次时，
        只对每簇置信度最高的代表框做四方向分类，其余重复框直接复制代表框结果——牌名精度不变，
        但桌面牌多/重复框多时分类耗时按比例下降；动态模式下也避免重复框拿到不同牌名而互相碰撞。

        ``debug=True``（识别诊断）：记录 ``class_top3`` / ``cls_conf``；高置信度检测标签不改判。
        ``classify_only=True``：只记录分类结果，绝不改写牌名/置信度。
        """
        if not rows:
            return
        rotations = tuple(rotations) if rotations is not None else TABLE_CLS_ROTATIONS
        if cluster_duplicates and len(rows) > 1:
            order = sorted(range(len(rows)), key=lambda i: -float(rows[i].get("conf") or 0.0))
            groups: list[list[int]] = []
            for idx in order:
                row = rows[idx]
                label = str(row.get("det_tile") or row.get("tile") or "")
                placed = False
                for g in groups:
                    if any(self._rows_likely_same(row, rows[j], label, str(rows[j].get("det_tile") or rows[j].get("tile") or "")) for j in g):
                        g.append(idx)
                        placed = True
                        break
                if not placed:
                    groups.append([idx])
            if any(len(g) > 1 for g in groups):
                reps = [g[0] for g in groups]
                self._refine_table_rows(
                    frame, [rows[i] for i in reps], allowed, debug=debug, classify_only=classify_only,
                    rotations=rotations, cls_cascade=cls_cascade, use_perspective=use_perspective,
                )
                for g in groups:
                    if len(g) < 2:
                        continue
                    rep = rows[g[0]]
                    for i in g[1:]:
                        row = rows[i]
                        for key in ("tile", "conf", "class_top3", "cls_conf", "cls_tile", "cls_source", "_persp_angle_deg"):
                            if key in rep:
                                row[key] = rep[key]
                return

        cascade_active = (
            cls_cascade and not debug and not classify_only and tuple(rotations) == (0, 90, 180)
        )
        if cascade_active:
            first_dir = (rotations[0], rotations[1])
            t_first: list[np.ndarray] = []
            s_first: list[tuple[int, int]] = []
            for row in rows:
                ts = self._table_crop_tensors(frame, row, rotations=first_dir, use_perspective=use_perspective)
                s_first.append((len(t_first), len(t_first) + len(ts)))
                t_first.extend(ts)
            p_first = self._classify_tensors(t_first)
            rest_rot = tuple(rotations[2:])
            t_rest: list[np.ndarray] = []
            rest_plan: list[tuple[dict[str, Any], list[np.ndarray], int, int]] = []
            early_done: list[tuple[dict[str, Any], list[np.ndarray]]] = []
            for row, (s, e) in zip(rows, s_first):
                chunk12 = list(p_first[s:e])
                if _can_early_stop_row(row, chunk12, allowed):
                    early_done.append((row, chunk12))
                    continue
                ts = self._table_crop_tensors(frame, row, rotations=rest_rot, use_perspective=use_perspective)
                s_idx = len(t_rest)
                t_rest.extend(ts)
                rest_plan.append((row, chunk12, s_idx, len(t_rest)))
            p_rest = self._classify_tensors(t_rest)
            for row, chunk12 in early_done:
                _apply_cls_vote_row(row, chunk12, allowed, debug=debug, classify_only=classify_only, rotations=rotations)
            for row, chunk12, s, e in rest_plan:
                _apply_cls_vote_row(row, chunk12 + list(p_rest[s:e]), allowed, debug=debug, classify_only=classify_only, rotations=rotations)
            return

        tensors: list[np.ndarray] = []
        spans: list[tuple[int, int]] = []
        for row in rows:
            ts = self._table_crop_tensors(frame, row, rotations=rotations, use_perspective=use_perspective)
            spans.append((len(tensors), len(tensors) + len(ts)))
            tensors.extend(ts)
        probs = self._classify_tensors(tensors)

        done4: set[int] = set()
        if (_perc_rot4_gate() and not cascade_active and tuple(rotations) == TABLE_CLS_ROTATIONS
                and not debug and not classify_only):
            need4 = []
            for row, (start, end) in zip(rows, spans):
                chunk = list(probs[start:end])
                if _perc_rot4_needed(row, chunk, allowed):
                    need4.append((row, chunk))
            if need4:
                t4: list[np.ndarray] = []
                s4: list[tuple[int, int]] = []
                for row, _ in need4:
                    ts = self._table_crop_tensors(frame, row, rotations=(270,), use_perspective=use_perspective)
                    s4.append((len(t4), len(t4) + len(ts)))
                    t4.extend(ts)
                p4 = self._classify_tensors(t4)
                for (row, chunk), (a, b) in zip(need4, s4):
                    _apply_cls_vote_row(row, chunk + list(p4[a:b]), allowed,
                                        debug=debug, classify_only=classify_only,
                                        rotations=(0, 90, 180, 270))
                    done4.add(id(row))

        for row, (start, end) in zip(rows, spans):
            if id(row) in done4:
                continue
            _apply_cls_vote_row(row, list(probs[start:end]), allowed, debug=debug, classify_only=classify_only, rotations=rotations)


# 共享分类常量/辅助函数由 vision_auto 单一来源提供；放在 Mixin 之后导入，两种导入顺序均无循环。
from mahjong.vision_auto import (  # noqa: E402
    CLS_ORDER,
    _apply_cls_vote_row,
    _can_early_stop_row,
    _crop_region,
    _perc_rot4_gate,
    _perc_rot4_needed,
    _to_cls_tensor,
    class_to_tile,
)

# 两个模块级投票函数以静态别名暴露在 Mixin 上：GlassesVision.X is Mixin.X is vision_auto.X
GlassesVisionClassifyMixin._can_early_stop_row = staticmethod(_can_early_stop_row)
GlassesVisionClassifyMixin._apply_cls_vote_row = staticmethod(_apply_cls_vote_row)
