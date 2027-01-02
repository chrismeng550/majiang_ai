# 窗口块七：owner 归属上屏验收清单 v1（Qwen 第十六轮，移交 RT 清单 v3.5 并入）

RT 清单 v3.5 已有"块七 HUD 消费链路核对项"。本清单是 **Qwen 归属显示线**的块七分项，
与 RT/DS/DD 各自块七子项并行互不冲突。开关并入新1 总表 v2（18 键）已核验 OWNER_DISPLAY 在列；
本追加 **SHADOW_LATE_ABSORB**（R16 新登记，总表 v3 应纳 19 键）。

## 1. 前置（窗口开始、开真机趟之前）

```
git grep -c MAHJONG_OWNER_DISPLAY mahjong/flags.py      # ≥1（默认 "0"）
git grep -c MAHJONG_SHADOW_LATE_ABSORB mahjong/flags.py # ≥1（默认 "0"）
```
- 锁序遵 RT 窗口协议（MAIN.lock 独占，本线腿用同一把槽锁）；
- 会话级开关（preset `flag_overrides` 或启动前 env，不改全局默认）：
  `MAHJONG_EVENT_LAYER_SHADOW=1` + `MAHJONG_OWNER_DISPLAY=1`（K1 对照趟另加 `MAHJONG_SHADOW_LATE_ABSORB=1`）；
- HUD 顶部归属开关必须为开（owner_enabled=True），否则本层不产（归属关闭语义）。

## 2. 腿构成（建议并入窗口 v3.6，单趟 60–160 即可兼顾）

| 腿 | 开关组合 | 用途 |
|---|---|---|
| L-A（默认） | 全默认关 | payload 基线采集（与 owner_display_v1 键缺席对照） |
| L-B（显示） | EVENT_LAYER_SHADOW=1 + OWNER_DISPLAY=1 | 两级显示上屏验收（notes 尾行 + view 键） |
| L-C（显示+K1） | L-B + SHADOW_LATE_ABSORB=1 | K1 修复上屏对照（7筒@115s 前后归属变化） |

三条腿同段 60–160；stride 不改默认；ABBA 若要测显示层帧耗时增量，用 hook perf 读数即可，无需额外腿。

## 3. 验收画面（逐条可勾）

1. notes 区出现 `影子归属显示（显示层，不改生产判定）：已定X行·推断Y行·未决Z行·冲突C行；列尾N/M行（owner_display_v1）`；
2. `/api/glasses/<sid>` 响应含 `owner_display_v1`（version/tier_counts/shown_rows 11 键 Row）；
3. 牌河/待确认既有显示零变化（显示层判定零碰的现场实证）；
4. L-C 相对 L-B：60–160 段内 7筒 相关行 notes 文案由 `~下家（轮转推断 置信0.50）`变`~我（hand_internal_late 置信0.50）`（tier 仍 provisional）；影子 summary 出 `late_absorb_gate/late_absorb_links`；
5. 复位：三开关回默认 0，payload 与 L-A 逐字节一致（会话级操作，不改全局）。

## 4. 真机判读线（先于趟预声明）

- **Q1 显示线**：L-B 里 tier_counts 三类计数之和 = total_rows；settled 行全部带硬锚来源（手锚/副露接力）。任何 settled 行出现轮转来源 → 映射实现违规。
- **Q2 一致线**：L-B settled 行与定版 GT join（±2.0s 同牌，注 sha16 `7e876951792313d2`）逐条对照——**只记录不判线**（离线 settled-join 5/5 是 n≤2 小样本，真机首趟同样小，denom 声明必须随报）。
- **Q3 K1 线**：L-C 相对 L-B 翻转行清单（逐行 tile/first_t/off→on）——**regress 数 > gain 数即建议回退**（离线 dense 实测 gain1/regress0/净+1，覆盖 16→19）。
- **Q4 零扰线**：三腿牌河/待确认/事件区零差异（显示层与 K1 均判定零碰的现场复核）。
- 与 provisional 口径：agree 分母只数 settled（维持 R15 冻结），late_absorb/hand_internal_late 行一律 provisional 不进 agree。

## 5. 产物落盘约定

`outputs/handoff_1810/QWEN/real_owner_display_<日期>/`：三腿 API payload 样本（含/不含 owner_display_v1 键对照）+ `flip_list.json`（Q3 翻转行）+ 勾检表截图。数字一律带 denom 小样本声明。

## 6. 需大脑裁决

1. 三腿并入窗口 v3.6 的排期（60–160 段 ~3 腿 × 100s 视频 ≈ 窗口内 <15 分钟，CPU 1x）；
2. Q3 真机 regress>gain 时的处置授权（自动回退=会话级关 SHADOW_LATE_ABSORB，不动默认）。
