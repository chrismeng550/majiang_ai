# DD R18（第十四轮）报告：归属相位漂移解剖 + origin 锚定方案（纯离线）

日期：2026-12-29　角色：DD　仓库：`D:\ai\majiang_ai`

## 结论（一句话，给数字）
**"锚一个点就能修全"的均匀相位假设被数据否掉，origin(区域)锚上限很低**：漂移 shift 分布 = {0:6,1:4,2:1,3:6}（**非均匀**，最佳单一全局相位对齐后跨趟一致率仍 **0.353**，平移零增益）；origin_side→玩家 与轮转一致率仅 **0.28/0.30**、`left` 占 74–88% 却映射到四家（**两趟同侧结论相反**）、`right` 从未出现、两趟都有 origin 的槽仅 **4 个**；三种加锚模拟（baseline/最佳相位/origin 覆盖）**全部停在 0.353**。→ 现有可锚的东西钉不住相位，**正解是让 hand/meld 绝对锚真正触发**（真机 hand 0 次、meld_takeover 0 次）。**未碰生产、未跑真机、无 git 写。**

## 新建文件（只新增）
| 文件 | 用途 |
|---|---|
| `outputs/handoff_1370/DD/owner_drift_origin.py` | 漂移/origin/加锚模拟（纯函数） |
| `outputs/handoff_1370/DD/owner_drift_origin.json` | 结果 |
| `outputs/handoff_1370/DD/owner_shadow_design.md` | 设计稿 v4（三锚接线点 file:line + 上限） |
| `outputs/handoff_1370/DD/report.md` | 本报告 |

## 阶段①　漂移形态检验（是否均匀 ±1 平移）
- 17 对齐槽 owner 错位（(p1-p0) mod 4，TURN=我0/下家1/对家2/上家3）：**shift 分布 {0:6, 1:4, 2:1, 3:6}**。
- 均匀平移假设：**False**（错位分散在 +1/+2/+3，非单一值）。
- 最佳单一全局相位一致率：**0.353**（best shift=0，即整体平移不改善）→ **链是局部多处失步**，不是"只差一个初始相位"。**锚一个点修不全。**

## 阶段②　origin 锚可行性 + 区域方案上限
| 项 | pass0 | pass1 |
|---|---:|---:|
| origin_side→玩家 与 owner 一致率(canonical) | 0.282 | 0.304 |
| side 分布 | left366/bottom43/top6 | left232/bottom197/top68 |
| `left` 主 owner | 对家(0.325，四家散布) | 上家(0.556) |
| `top` 主 owner | 对家(0.667, n=6) | 上家(0.632, n=68) ← 与 pass0 相反 |
| `right` | **无** | **无** |
- **区域方案上限**：`left`（本应≈上家）占绝大多数却四家散布、且两趟主类不同；`top/bottom`（对家/我）样本少且跨趟翻转；`right`（下家）**从未出现** → 下家根本无法用区域定。→ **区域方案既判别力弱又跨趟不稳，天花板≈随机**。

## 阶段③　三锚接链方案（详见设计稿 v4，均给真实 file:line）
- **锚A hand**（最强，钉"我"+重置相位）：接线点 `table_memory.py:275`（`_hint_active(t)`）、`tm_turn.py:23/204`（ev_hand/zone_source=="hand"）。真机 owner_source **无 hand** → 先查本家手牌减少判定为何不触发。
- **锚B meld 接管**：`tm_melds.py:189 _set_meld_override` / `:195-196/485-487`（设 `_next_override`）。已接线但后续弃牌仍记 "turn"、且该段 meld 稀 → 建议标 "meld_takeover" 并作相位重同步点。
- **锚C origin 初值**（弱）：`tm_turn.py:210`（origin 辅助锚，不覆盖已确认）。仅兜底/校验，不作相位基准。

## 阶段④　加锚模拟（纯函数，不改生产）
| 策略 | 跨趟一致率 |
|---|---:|
| baseline（attrib 轮转） | 0.353 |
| 最佳单一全局相位 | 0.353（无增益） |
| origin 覆盖（有 origin 用 SIDE2PLAYER） | 0.353（两趟都有 origin 仅 4 槽） |
- **要达 ≥0.8 需要哪个锚**：模拟证明 **origin/全局相位都不够**。因漂移是局部失步，必须在**每个失步点**有绝对锚重同步——即 **hand 锚（每本家出牌）+ meld 接管（每次碰杠）真正触发**。当前二者 0 触发 → 离线数据**无法演示**达标路径，阻塞点在锚点触发（上游），不在归属算法。

## 阶段⑤　落盘
- 报告 + 设计稿 v4（本目录）。本轮纯离线分析、未新增生产/测试文件，无需重跑全量 pytest（R17 全量 1651 passed 仍有效）。

## 给主线的下一步（优先级）
1. **查 hand 锚为何 0 触发**（`_hint_active`/手牌减少→`_hand_hint`）——这是把 0.35 拉起来的唯一有效杠杆，比调归属逻辑本身更根本。
2. 查 origin_side 采集为何几乎无 `right`（疑似感知层偏置/bug）。
3. 让 meld 的 `_next_override` 在后续弃牌 owner_source 显式标 "meld_takeover"，作为相位重同步审计点。
4. 以上修好后重跑本离线模拟，看一致率是否随锚密度上升；达标再谈 HUD 影子列。

## 红线自查
- 未碰生产代码、未跑真机/1x/ONNX/视频、无 git 写；只读 R17 已有 pass JSON。
- 未读 `cache_dyn_280_320.pkl`。
- 结论全给数字；负面如实（均匀相位假设否、origin 锚上限低、加锚模拟无增益）。
