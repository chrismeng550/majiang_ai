# recall_design.md — HandStabilizer 锚召回解剖与候选（DD R21 / 1400）

角色：DD　日期：2026-12-31　仓库 HEAD=d6ddc22（r24续2）。**只读解剖，未改 mahjong/ 与 tests/**。

## 一、判定链（tm_hand_lock.py，生产参数 stable_min=2 / min_hand=10）

- `update()`（tm_hand_lock.py:69-108）：变长立即 `_accept`（遮挡解除，:100-101）；变短/换牌先挂 `_pending`（:107），需下一帧再一致（`_pending == tiles`，:102-103）或"打出+摸进夹一帧"链式恢复（:105-106）才确认。
- `_accept()`（:52-67）：`one_swap`（net=0 去1加1，:63）/ `one_less`（net=-1 去1不加，:64）**且** `stable_before >= stable_min` **且** `size_before >= min_hand` 才报 `discard`（:65-66）。
- 撤销路：`tiles == self.current` 时清 `_pending`（:96-98）——挂起中的疑似出牌若下一帧手牌复原，按抖动丢弃；`observe=False` 帧只加稳定计数不清 pending（:79-82）。

## 二、漏检形态统计（三相位扫描，produces hand_recall_anatomy_1400.json）

| 漏检原因 | 稠密 40_100_s3（502 帧） | 稀疏 40_100（166 帧） | 机理 |
|---|---:|---:|---|
| pending_not_confirmed | 24 | 10 | 挂 pending 后下一帧手牌又变长/变样，永不确认（遮挡+摸牌竞争） |
| swap_pending_not_confirmed | 18 | 16 | 同上，1换1 形态 |
| multi_change | 102 | 30 | 单帧变化 ≥2 张（遮挡重识别/整手重排），链路设计外 |
| not_stable_or_other | 6 | 4 | one_less 满足但 stable_before<2（手牌一直不稳） |
| jitter_pending_held | 3 | 8 | 挂起中（尚无法定性的中间态） |
| **检出（对照）** | **15** | **6** | 发财/白板/5条/4万… 逐相位重复（同局三相位重叠） |

关键结论：**漏检主因是「pending 挂起后被新观测打断，永远凑不齐连续两帧一致」**（两缓存合计 68 次），其次是 multi_change（132 次，需要证据层方案而非参数）。**below_min_hand 为 0**——min_hand=10 在两缓存中不是瓶颈（手牌始终 ≥10 张）。

## 三、参数变体小实验（hand_recall_variants_1400.json，仅实例参数，未改生产）

| 变体 | 稠密检出 | 稀疏检出 | 新增内容 |
|---|---:|---:|---|
| 生产 stable2/hand10 | 15 | 6 | 基线 |
| V1 stable_min=1 | 18 | 6 | 稠密 +3（全部是 t=82.0s "9筒"，同一事件的三相位重复=实际 +1 次召回） |
| V2 min_hand=8 | 15 | 6 | **零变化**（与 below_min_hand=0 一致） |
| V3 stable1+hand8 | 18 | 6 | 同 V1 |

V1 的新增「9筒」：stable_before=1 时确认的 one_less——正是手牌不稳时的边缘判定，**属于单帧证据直接变锚**，误锚风险大于收益（稀疏缓存零增益佐证其非稳定信号）。

## 四、召回候选（≤2 个，按任务书）

### 候选 1（参数放宽，收益有限）：stable_min=2 → 1，仅限「先验稳定期」
- 离线数字：稠密 15→18（实际 +1 次真实事件）、稀疏 6→6（零增益）。
- 误锚风险：中高。stable_before=1 意味着上一帧手牌还在变——遮挡抖动最活跃的窗口，单帧误检直接产出错 discard → 错牌名进归属锚 + 回填（C 臂实验已证回填会把错名写进 label，稀疏 5/5 错锁）。r22 已证低密度错锚净负。
- 防错锚设计（若主线要试）：仅当「discard 名 == 桌面新出现槽位的分类多数票」时才信任（cross-check 证据层），否则只记不锚；并要求该 discard 后 3s 内桌面确有新槽出现，否则回滚 hint。
- **建议：不采纳为默认**（+1 事件换抖动窗口全开，性价比低于候选 2 的证据层路线）。

### 候选 2（证据层辅助，主推）：pending 超时确权 + 桌面新槽交叉验证
- 机理：漏检主因（68 次 pending_not_confirmed/swap_pending_not_confirmed）不是"没看到变短"，而是"变短后下一帧被打断"。这些 pending 里**已经携带了 removed 牌名**。
- 设计（不改 HandStabilizer 判定，在外层消费 pending）：
  1. HandStabilizer 暴露只读 `pending_removed()`（当前挂起的 removed 牌名与挂起时刻，生产文件加一个 getter 属接线轮任务）；
  2. live_server 在 pending 存续 ≥2 帧（≈1s）且其后桌面**新出现一张未归属槽位**、该槽位分类多数票 == pending_removed 名 → 升级为 discard 证据（等价"手牌说打了 X + 桌面确认出现 X"双证据）；
  3. 双证据不满足则保持现状（宁漏勿错）。
- 防错锚：桌面交叉验证本身就是防错锚——错误 pending 的名与桌面新槽多数票一致的概率低；且归属锚仍走 `hand_window=5s` 时效（tm_turn.py:22-23），过期自动失效。
- 离线可模拟性：pending 明细已在 hand_recall_anatomy_1400.json miss_detail（含 t/removed），主线可按设计 2 离线重放验证升级次数；本轮不改生产未做完整闭环实验，如实注明。
- 预期收益：稠密 pending 类漏检 24+18 次（去相位重复 ≈ +14 次事件）、稀疏 10+16（≈ +9）——量级远超候选 1，且每一笔都有桌面多数票背书。

## 五、结论

- min_hand 不是瓶颈（below_min_hand=0，V2 零增益）；stable_min 放宽收益 +1 事件且开抖动窗（不建议）。
- **主推候选 2（pending 超时确权 + 桌面新槽多数票交叉验证）**：直击 68 次 pending 类漏检，防错锚靠双证据 + hand_window 时效，属证据层辅助（任务书允许的"证据层辅助"路线）。
- 本轮零生产改动；两个候选的全部离线数字落盘 hand_recall_anatomy_1400.json / hand_recall_variants_1400.json，可独立复算。
