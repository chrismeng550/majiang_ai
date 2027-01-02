# 死牌冻结显示表接口文档 v2（RT 1710-R16，双轨版·冻结稿）

> 取代 v1（`dead_freeze_interface_v1.md`，保留存档）。修订触发：R16 派工"HUD 消费冻结表+v2 双轨（牌名顺序冻结、位置轻随动、漏检回填观测行标注），静止率+P/R 双判对照 v1"。
> **v1 → v2 变更**：① 新增双轨模式（`track_motion=True`）：牌名/顺序仍冻结，**框位置随 motion 轻随动**（治 v1 镜头位移错位已知代价）；② 新增**漏检回填**：漏检帧以观测行（若同 seq 重新出现）回填显示，行标 `dead_refill=True`（牌名仍不回改——回填只恢复可见性，不重识别）；③ 新增 **HUD 消费键** `view["dead_freeze_v2"]`（接线位与 Qwen owner_display_v1 同款：glasses.py 尾段纯增量键，默认关 view 键集合逐字节不变）。
> 纪律不变：开关默认关字节等价含 API；判据先行；判读线事后不可改。

## 1. 开关

| 开关 | 默认 | 语义 |
|---|---|---|
| `MAHJONG_DEAD_FREEZE_VIEW` | `"0"` | 总开关（v1 同名沿用）：关=不 import 输出逐字节一致 |
| `MAHJONG_DEAD_FREEZE_V2` | `"0"` | **v2 双轨开关**（须总开关开时生效）：1=牌名顺序冻结+位置轻随动+漏检回填观测行；0=v1 完全冻结行为 |
| `MAHJONG_DEAD_FREEZE_DELAY` | `"2.0"` | 冻结观察窗秒（v1 沿用） |

## 2. 核心接口（`mahjong/dead_freeze_view.py` 增量）

```python
class DeadFreezeView:
    def __init__(self, *, freeze_delay_s: float = 2.0, enabled: bool = True,
                 track_motion: bool = False): ...
    # track_motion=False → v1 行为完全不变（默认关路径逐字节等价不涉此参数）
    # track_motion=True  → v2 双轨：

    # v2 update() 语义（对照 v1）：
    # 1) 牌名/顺序：仍冻结（四不变 1/3 不变）——slot_id 恒序、tile 永不回改；
    # 2) 位置轻随动：冻结行的 box 每帧按 motion（warp_box）轻随动，
    #    但同 seq 行当帧被观测到时以观测框为准回写（回写不改牌名）；
    # 3) 漏检回填：已落账行当帧不在观测中 → 若观测里出现同 track_id 行（重新出现）
    #    直接作为该槽观测源（dead_refill=True 标注）；彻底无观测时保持 motion 外推框；
    # 4) removed 事件仍唯一移除通道。
```

**v2 行字段**：v1 基础上 +`dead_refill: bool`（当帧由观测回填）、`motion_tracked: True`（模式标记）。

## 3. HUD 消费键（接线冻结）

`mahjong/glasses.py::build_glasses_view` 尾段（owner_display_v1 块之后、return 前，同款纯增量模式）：

```python
# RT 第十六轮：死牌冻结显示表 HUD 消费（默认关）。auto["dead_freeze_rows"] 仅在
# live 侧 MAHJONG_DEAD_FREEZE_VIEW=1 时由 _apply_river_tail_view 塞入 res；
# 默认关时键不存在、view 键集合逐字节不变。
_dfr = auto.get("dead_freeze_rows") if auto_available else None
if isinstance(_dfr, Mapping) and _dfr.get("enabled"):
    view["dead_freeze_v2"] = {
        "enabled": True, "mode": _dfr.get("mode") or "v1",
        "frozen_n": int(_dfr.get("frozen_n") or 0),
        "added_n": int(_dfr.get("added_n") or 0), "removed_n": int(_dfr.get("removed_n") or 0),
        "refill_n": int(_dfr.get("refill_n") or 0),
        "rows": [{"tile": str(r.get("tile") or "?"), "seq": r.get("seq"),
                  "box": r.get("box"), "first_t": r.get("first_t"),
                  "dead_refill": bool(r.get("dead_refill"))} for r in (_dfr.get("rows") or [])],
    }
```

- **live 侧产出**：`_apply_river_tail_view` 末端块内，开关开时 `res["dead_freeze_rows"] = {"enabled": True, "mode": "v2"|"v1", "frozen_n":…, "rows": 冻结表, …}`（纯增量键，默认关不加键）；
- **HUD JS**（`glasses_js.py` hud_js_core 的 renderPlayerRivers 后新增 `renderDeadFreeze`）：冻结行渲染于记牌方位层（`dead_frozen` 灰边样式区分回填行），开关关时无数据不渲染零变化。

## 4. 量化口径 v2（静止率+P/R 双判对照 v1，预声明）

- **三态对照**：off（基线链）/ on_v1（track_motion=False）/ on_v2（track_motion=True）——同一 cache 重放；
- **跳动**：churn 三分项和（v1 口径沿用）；
- **静止率**（新）：连续帧间同 seq 槽位框中心位移 >45px 的帧对数 / 总帧对数——越低越稳；
- **P/R**：eval_frames 快照口径（v2 回填预期显著改善 v1 的 P/R 下降）；
- **判读线（预声明，事后不可改）**：v2 相对 v1——churn 三分项均 ≤v1（仍零跳动方向）**且** 快照 P/R 均高于 v1 **且** 静止率不高于 v1 +20% → v2 双轨生效方向确认（生产候选）；任一不满足 → 如实报，v1 维持候选；
- **段**：`cache_dyn_40_100_s3.pkl`（40–100s，201 帧；motion 字段缓存自带）；280–320 封存不碰；60–160 整段缓存不存在（DS r15 已建 60–100 属 DS 线不混用）；
- **denom 小样本声明**：GT 快照源 labels_v4.jsonl（pkg_annot）与麻将 GT 校对链（gt_checked_60-160_gt_v1.json sha16=**7e876951792313d2**）不同源；snap_times=39/gt_rows=327 分母小——数字为**离线预案**，真机趟后以验收画面为首个数。

## 5. 单测验收清单（tests/test_dead_freeze_view.py 增量）

10. v2 轨：观测行重现身 → 框回写观测框、牌名不变、dead_refill=True；
11. v2 轨：漏检帧 motion 外推（box 随 motion 移动、tile/seq 不变）；
12. v2 轨：removed 仍唯一移除通道；恒序不破；
13. HUD 键：默认关 view 无 `dead_freeze_v2` 键（逐字节）；开关开纯增量；
14. v1 行为回归：track_motion=False 输出与 v1 逐字节一致（10 例原判据全过）。

## 6. 真机打开方式（清单 v3.5 §块七引用）

`MAHJONG_DEAD_FREEZE_VIEW=1` + `MAHJONG_DEAD_FREEZE_V2=1` 启动 glasses 会话；HUD 记牌方位层显示冻结行（灰边=回填行）；回退去开关重启。**验收画面**：出牌 ≥2s 落账后牌名顺序恒定、镜头平移时框**跟随牌面**（v1 是不跟）、短暂遮挡恢复后该行灰边标注补回。

## 变更记录

- v1（2027-01-02，RT R15）：完全冻结版（接口+实现+量化预案）。
- v2（2027-01-02，RT R16）：双轨版（位置轻随动+漏检回填+HUD 消费键）；v1 行为作为 track_motion=False 路径完整保留。
