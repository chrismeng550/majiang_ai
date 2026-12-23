# R8-P8：模块化开关——归属（谁打的）与「动态识别 + 记牌」解耦

> 用户要求：归属暂停，先只做「动态识别牌名 + 记牌」到 95%；功能做成模块开关，切割开一步步优化。
> 本轮把归属从识别/记牌链路里真正切出去（之前 `owner_enabled` 只影响 HUD 显示，底层 TableMemory
> 仍在跑轮转判定/重推），并把离线 A/B 对齐到生产默认（归属关）。

## 1. 改动
- `mahjong/table_memory.py`：`TableMemory(..., ownership: bool = True)`（默认 True 保持旧行为/单测零回归）。
  `ownership=False` 时：`_advance_turn()` / `_reattribute()` 直接返回 → 不判 zone、不推进轮转、不重推归属；
  牌名识别（lock/refresh/strong_refresh/copies）、副露检测（副露带几何 `meld_zone` 不变）、`history_rows()` 记牌
  **全部照常**。
- `mahjong/live_server.py`：`_ensure_table_memory` 传 `ownership=bool(record.owner_enabled)`（默认 False = 归属关）；
  `POST owner_mode` 开关同步 `memory.ownership`，打开时 `_reattribute(user=True)` 把已有牌补判一遍。
- `outputs/pkg_live/eval_dynamic_ab.py::make_memory`：`ownership` 默认 False（与生产默认同参）。
- 新增单测（`tests/test_table_memory.py`）：
  - `test_ownership_off_recognizes_and_counts_without_zone_decisions`（归属关：牌名/历史照常、zone 空、不推进轮转）
  - `test_ownership_on_after_off_decides_zones_on_reattribute`（关闭期间积累的牌，打开后重推可判出归属）

## 2. 离线确定性 A/B（生产同参变体，同缓存）
| 缓存 | seg | 归属开（旧默认） | 归属关（新默认） |
|---|---|---:|---:|
| `cache_dyn_40_100_s3.pkl`（0.3s 稠密，351 行） | 40–100 | 0.7749 (272) | **0.7835 (275)** |
| `cache_dyn_40_100.pkl`（0.9s 稀疏，351 行） | 40–100 | 0.6667 (234) | 0.6667 (234) |
| `cache_dyn_280_320.pkl`（0.9s 留出，97 行） | 280–320 | 0.3918 (38) | 0.3918 (38) |

稠密 40–100s：recall 0.8689 → **0.8746**（= 单帧上限 recall），Top1 0.8918 → 0.8958，correct 272 → 275。
（归属的轮转/冲突标记会把一部分已认出的牌压进“待确认/冲突”而不显示，关掉后不再丢这两类。）

## 3. 测试
- `tests/test_table_memory.py` 65 passed；全量（排除 2 个存量失败文件）**703 passed**。
