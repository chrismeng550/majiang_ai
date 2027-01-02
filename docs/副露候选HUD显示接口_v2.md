# 副露候选 HUD 显示接口 v2（DD 第十六轮·冻结版）

派工单：4_DD_HUD 候选接线（第十六轮·接线冲刺）——HUD 第二视图接线，candidate 虚线框
问号、solid 实判、an_gang 不实判；开关默认关字节等价。tm_melds.py 冻结只读。

**v1→v2 关系**：v1（docs/副露旁路接口_v1.md）冻结旁路事件层（meld_sideband.py 事件
dict）；v2 冻结 **HUD 显示接线**（worker→视图→前端候选框），v1 事件字段全部沿用，
本文件只新增**显示层 schema 与接线拓扑**。v1 未废除（事件层 API 不变）。

## 1. 接线拓扑（冻结，对齐 Qwen owner_display_v1 同型先例）

```
worker（live_server._process_frame_and_results 附近）
  └─ If 门：_ov_flag_tail(record, "MAHJONG_MELD_SIDEBAND", "0")
     ├─ 开：from .meld_sideband import events as sb_events
     │       res["meld_sideband_inputs"] = sb_events(memory)   # 紧凑 dict（v1 events() 原样返回值）
     └─ 关（默认）：If 门短路零调用——res 键集合逐字节等价（含 API 面）

glasses 视图（glasses.build_glasses_view 内、owner_display_v1 块之后）
  └─ _msb_inputs = auto.get("meld_sideband_inputs")（auto_available 且 Mapping 才取）
     └─ 开且非空：from .meld_sideband import build_candidate_view
     │       view["meld_candidate_display_v2"] = build_candidate_view(_msb_inputs)
     │       view["notes"] += [尾行]                            # 纯增量键，默认关无该键
     └─ 默认关：auto 无该键 → 不产 view 键 → view 逐字节不变
```

- **开关单点**：只看 `MAHJONG_MELD_SIDEBAND`（worker 侧 If 门）；视图侧无第二开关——
  auto 无 `meld_sideband_inputs` 键即不产显示（诚实：worker 关=无数据不造假）。
- **build_glasses_view 签名不变**；glasses.py 只在 owner_display_v1 块后**追加**一个
  纯增量 If 块（默认关零改动路径）。
- **tm_melds.py 冻结零改动**；数据源=旁路事件层（v1），生产判定零碰。

## 2. 显示 schema（view["meld_candidate_display_v2"]，冻结）

```
{
  "version": "meld_candidate_display_v2",
  "t_view": float,                      # 视图时刻
  "items": [                            # 候选/实判框列表（每项一框）
    {
      "kind": str,                      # peng / ming_gang / peng_pending /
                                        # an_gang_candidate / peng_gang（v1 枚举）
      "solid": bool,                    # 实判=Kind∈{peng,ming_gang}；其余 false
      "player": str,                    # 副露者（空=未判→前端问号）
      "tile": str,                      # 主牌名
      "boxes": [[x1,y1,x2,y2], ...],    # 组内成员框（旁路已反查，直接渲染）
      "label": str,                     # 上屏文案（冻结规则见 §3）
      "candidate": bool,                # v1 透传（=not solid，peng_pending 也算候选）
      "meld_id": int|None,
    }, ...
  ],
  "counts": {kind: n},                  # 直通 v1 counts
  "summary_note": str,                  # notes 尾行（冻结格式见 §3）
}
```

## 3. 显示规则（冻结）

- **solid 实判**：kind∈{peng, ming_gang} → 实线框 + 文案「{player} {碰/杠} {tile}」
  （player 空→文案「{碰/杠} {tile}」不猜归属）。
- **candidate 候选**：kind∈{an_gang_candidate, peng_gang, peng_pending} → **虚线框 +
  问号角标** + 文案：
  - an_gang_candidate：「{player|?} 暗杠? {tile}」——**不实判**（画面不可分）；
  - peng_gang：「{player|?} 加杠? {tile}」——不实判；
  - peng_pending：「{player|?} 碰? {tile}（待第三张）」。
- **an_gang 不实判红线**：an_gang_candidate 永不进实判渲染（即使未来 source 置信
  提高，也须接口 v3 才能改）。
- **notes 尾行**：`副露候选: solid N / 候选 M（暗杠?x 加杠?y 碰?z）`；全零时
  `副露候选: 无`。
- **越界时刻不回显**：事件 t > t_view 的条目丢弃（严格因果，对齐 owner_display 先例）。
- **条数上限**：items 最多 8 条（超出截断，note 记 truncated）——防副露密集帧 HUD 淹没。

## 4. 开关（冻结）

| 开关 | 默认 | 语义 |
|---|---|---|
| `MAHJONG_MELD_SIDEBAND` | "0" | 单点总开关：0=worker If 短路+视图无键+旁路 API 拒用（字节等价含 API）；1=旁路+显示全开 |

无新开关登记（v1 已入 flags.py；本线 flags 零 diff）。

## 5. 真机打开方式

1. `set MAHJONG_MELD_SIDEBAND=1` 后 `start_workbench.bat`（或 `python app.py`）；
2. 打开智能眼镜页（:8501/glasses）——副露组上出现实线框（碰/明杠实判）或虚线框+
   问号（暗杠?/加杠?/碰?候选）；
3. 对照验收画面（§3）；关闭=不设变量（默认 0）→ 画面与现状逐字节一致。

## 6. 验收画面（冻结）

| 画面 | 预期 |
|---|---|
| 三家任一 3 张同牌组 | 实线框「下家 碰 2万」 |
| 4 张组+弃牌证据 | 实线框「我 明杠 南风」 |
| 4 张组无弃牌证据 | 虚线框+问号「下家 暗杠? 南风」——不实判 |
| 先碰后同牌杠组 | 虚线框+问号「对家 加杠? 5筒」 |
| 副露带 2 张同牌 | 虚线框+问号「上家 碰? 白板（待第三张）」 |
| 开关关 | 无任何副露框，画面与现状逐字节一致 |
| notes 尾行 | 「副露候选: solid 2 / 候选 3（暗杠?1 加杠?1 碰?1）」 |

## 7. 真机帧核对表（召回扩样）

真机趟后按分钟段人工核对（表模板存 `outputs/handoff_1610/DD/meld_candidate_checklist_v2.md`）：
每 60s 段记录 {实际副露动作数, solid 命中, 候选命中, 漏报, 误报, 框位置正确}；
召回=solid+候选命中/实际副露动作数；误报=无对应副露的框数。**denom 小样本声明**：
首趟真机预计副露动作个位数（<10），n 小不判线（C2 同款），扩样依赖真机趟累计。

## 8. 离线量化口径（缓存段，denom 声明）

复用 v1 量化（meld_sideband_quant_1740.json）：冻结面 claim 8 条 solid_miss=0、
旁路 11 事件（peng7/peng_gang1/peng_pending3）、GT 段内副露类事件=0（协议只标打牌
事件）→ 召回/误报无 GT 分母；候选显示层量化=items 生成一致率（旁路事件→显示条目
一一对应），单测断言。**n 小声明：个位数不判线。**
