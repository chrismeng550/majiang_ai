# R8-P6：离线 A/B 与生产配置对齐（补 meld_zone_lookup）——40–100s 0.7379 → 0.7721

> 目标：`docs/当前唯一目标_动态牌名识别95_20261223.md`。本轮只改评测脚本配置，不改生产识别逻辑。

## 1. 问题：离线 A/B 少传了生产参数 `meld_zone_lookup`
`live_server._ensure_table_memory`（生产）构造 `TableMemory(..., meld_zone_lookup=_meld_zone)`，
而 `outputs/pkg_live/eval_dynamic_ab.py::make_memory`（离线确定性 A/B 的 TableMemory 同参构造）**没有传**。
后果（回放 dense 缓存 40–100s 实测）：
- 没有副露带约束时，桌面中间出牌区 3 张同牌名被 `_detect_melds` 聚成“碰”（`source="meld_visual"`、`uncertain=True`）：
  实锤 `{id:1, t:61.0, player:对家, action:peng, tile:北风, track_ids:[39,42,46]}`；
- 进入 meld 的轨迹 `meld_id=1` → 被 `pick_recheck_ids`（`tr.meld_id is None`）与 `_maybe_refresh_label`（同）**永久排除**，
  牌名冻在 61s 的 `北风`：之后该位置真实是 `8条`/`红中`（分类 Top1 0.98/0.999）也改不回来 →
  `8条→北风 ×9`、`红中→北风 ×5`，就是离线 0.7379 里最大的一类错判（用户 1:35 截图“北风/西风/红中/8条对不上”同类现象）。

## 2. 改动（`outputs/pkg_live/eval_dynamic_ab.py::make_memory`）
`kw.setdefault("meld_zone_lookup", lambda box: meld_zone_of_box(box, 1920, 1080))` —— 与生产同参
（`MAHJONG_LOCK_RECHECK=4 / MAHJONG_TENTATIVE_MIN=0.30 / MAHJONG_STRONG_REFRESH=1 / MAHJONG_REFRESH_MOVED=1 / ROW_BOX=current`）。

## 3. 同缓存同参 A/B（生产同参变体，`eval_dynamic_ab.emulate`）

| 缓存 | seg | 补之前 | 补之后 | 说明 |
|---|---|---:|---:|---|
| `cache_dyn_40_100_s3.pkl`（0.3s 稠密，351 行） | 40–100 | 0.7379 (259) | **0.7721 (271)** | +3.4pp；recall 0.8575→0.8689、Top1 0.8605→0.8885 |
| `cache_dyn_40_100.pkl`（0.9s 稀疏，351 行） | 40–100 | 0.6667 (234) | 0.6667 (234) | 不变（该缓存未形成误副露） |
| `cache_dyn_280_320.pkl`（0.9s 留出，97 行） | 280–320 | 0.3814 (37) | **0.3918 (38)** | +1.0pp |

补完之后 dense 的 `melds` 只剩 `[(1, 上家, 白板, meld_zone)]`（与实拍一致），误副露消失；
剩余错判 Top：红中→北风 3、1条→2条 2、北风→东风/3条、9筒→3筒、9万→发财…（都是单帧分类/检测错，属模型 B 范围）。

## 4. 变体对照（确认当前生产默认已是这组里最好的，不调参）

| 变体 | dense 40–100 | sparse 40–100 | 280–320 |
|---|---:|---:|---:|
| **prod_default**（recheck=4 / any_conf 0.97 / strong on / refresh_moved on） | **0.7721 (271)** | **0.6667 (234)** | **0.3918 (38)** |
| strong_refresh_any_conf=1.01（必须 det 同向才单帧改判） | 0.7578 (266) | 0.6638 (233) | 0.3814 (37) |
| strong_refresh 关 | 0.7493 (263) | 0.6524 (229) | 0.3402 (33) |
| refresh_frames=3 | 0.7607 (267) | 0.6553 (230) | 0.3918 (38) |
| refresh_moved 关 | 0.7721 (271) | 0.6667 (234) | 0.3918 (38) |

## 5. 已试但**不改生产**的两项（结论：无增益）
- **HY4 `tile_cls_enhance.enhance_table_rows` 接入端到端**（rows_in → TableMemory，离线 dense）：
  - 原样接入：0.7379 → **0.7151**（−2.3pp；Rule B 同组字牌覆盖把 北风→西风 从 0 推到 13 条 —— 就是用户截图“两个北风识别成两个西风”）；
  - 只用 Rule A（字牌低 det_conf 采信分类）/ Rule B 仅数牌：0.7379 → 0.7379（无增益无破坏）。
  - 结论：单帧上限 +1.4pp 的收益在记忆链路里被“记忆自己的复核/刷新”吃掉，**不接入**（除非与模型 B 第二轮的 `cls_rule_v2` 一起重评）。
- **“已长期确认轨迹不再接受单帧 strong_refresh”**（R8-P5 §3.3）：方向不一致（dense +2~3pp、280–320 −5~6pp），不采纳。

## 6. 测试 / 提交
- 只改 `outputs/pkg_live/eval_dynamic_ab.py`（脚本配置）；生产代码零改动；pytest 全量（排除 2 个存量失败文件）681 passed 不受影响。
- 结果：`report_r8_p6.md`（本文件）。
