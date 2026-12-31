# DD R22（第十八轮/1500）报告：候选 2（pending 双证据）离线闭环验证

日期：2026-12-31　角色：DD　仓库：`D:\ai\majiang_ai`，开工 HEAD=9bac34a（r25看门狗巡检）≥ 任务书要求的 3b10ccd ✅（期间本地推进 2 提交）
交付目录：`outputs/handoff_1500/DD/`。**接线预备轮：零改 mahjong/ 与 tests/，零 commit**（工作区在途改动 = RT K3 探针接线 `mahjong/rt_known_match_probe.py` + flags/live_server +9 行 + 其新测试，非本角色改动，未触碰）。

## 结论（一句话，给数字打头）
**候选 2 三重门把升级压到仅 +1 事件（稠密）/0 事件（稀疏），误升级率 0/3=0%，但 D 臂端到端净收益 ≈0（D−B=−1.1pp/0.0pp）——离线闭环证伪了 1400 设计稿 ≈14/≈9 事件的外推，候选 2 不值得单独接线冲 0.8；冲 0.8 的现实路径仍是回填开（C 臂 0.6889/0.7561，Δ(C−B)=+8.9pp/+6.0pp）。** 全量 pytest 干净重跑 **1691 passed, 3 skipped, 0 failed**（基线 1682 + RT 在途探针 9 用例；首轮 2 次失败均为跨秒竞态 flaky，单跑过、干净重跑过）。

## 阶段① pending 升级规则离线重放（pending_upgrade_replay_1500.py/.json）

| 缓存 | pending 事件 | 可升级（≥2帧未确认） | 升级次数 | 误升级率 | 确认时延 |
|---|---:|---:|---:|---:|---:|
| 稠密 40_100_s3 | 79（35/30/14 per 相位） | 6（2/2/2） | **3**（三相位同一事件） | **0%** | 2.1s |
| 稀疏 40_100 | 36（16/12/8） | 3（1/1/1） | **0** | — | — |

- 唯一升级事件：t=81.4s 挂起 "5条" 存续 2 帧被变长 accept 打断 → 83.5s 桌面新槽（seq=106）多数票 5条 share=1.0 → 升级成立，时延 2.1s < hand_window 5s。
- **外推修正（任务书预期 ≈14/≈9 → 实测 1/0 独立事件）**：1400 的外推把 68 次 pending 类漏检全当可升级；实际三重门（存续≥2帧 && 未确认 && 新槽多数票同票）通过率极低——漏检形态多为「挂起 1 帧即被打断」（31/35 稠密事件）或「新槽多数票与 removed 不同票」。**宁漏勿错被数据证实：漏 97%，错 0。**
- 复算说明：升级判定用两遍法（第一遍 B 臂回放收票池/first_t，第二遍喂入），等价在线「桌面多数票交叉验证」的最忠实离线近似；已修正 1400 anatomy 脚本的 pending 存续帧计数缺陷（跨帧 held 需 prev_held 连接，且 removed 集合随遮挡解除收缩时同名挂起应续帧）。

## 阶段② D 臂端到端四臂（four_arm_1500.py/.json）

| 缓存 | A 不喂 | B 回填关 | C 回填开 | D=常规+升级 | D−B | D−C |
|---|---:|---:|---:|---:|---:|---:|
| 稠密 | 0.5714 | 0.6000 | **0.6889** | 0.5889 | **−0.0111** | −0.1000 |
| 稀疏 | 0.5000 | 0.6957 | **0.7561** | 0.6957 | 0.0000 | −0.0604 |

- 忠实性：A/B/C 三臂全部逐位复现 1400/1390（A_repro/B_repro_1400/C_repro_1400 全 true）。
- D 臂锚数：常规 15 + 升级 1 = 16（槽率 4.88%→5.69%）；稀疏 6+0（槽率不变 8.33%）。**距 0.8 线所需 ≈22 锚（r22 外推）仍差 6 个，且新增 1 锚在稠密把 50|60 pair 从 0.4815 拉到 0.3704（新锚扰动）**——单事件锚的边际收益在 pair 级是噪声级随机。
- **优先级数字（主线裁决用）**：召回修复路（D−B）= −1.1pp/0.0pp；回填开启路（C−B）= +8.9pp/+6.0pp。**回填开收益是候选 2 的 8 倍以上且方向稳定。**

## 阶段③ 接线设计稿（wiring_design_1500.md）
- `tm_hand_lock.py` 加只读 `pending_removed()` getter（签名/位置/配套 `_pending_t` 3 行改动已给全）；
- live_server 升级路伪代码（`MAHJONG_HAND_PENDING_EVIDENCE` 默认 0，flags.py 登记，常规检出优先、升级只补位、diagnostics 旁路观测）；
- 回归用例 7 条（默认关逐字节等价/双证据/单证据只记不锚/hand_window 过期/常规优先/开关登记/getter 纯读）；
- 守卫白名单预估：server_arch_guards +1 键（_DEFAULT_OFF_HOOKS，无需新 kwarg 归一）、strict_causal +1 断言、table_arch_guards 若钉死 HandStabilizer 需重钉快照。

## 阶段④ pytest 门禁
- 首跑：`1 failed, 1681 passed`（test_server_arch_guards::test_guarded_core_bodies_untouched）→ **单跑 passed**（flaky 四件套同款，主线 9bac34a 也已把该竞态入 flaky 清单）。
- 第二跑：3 failed（tests/test_rt_known_match_probe.py 3 例）——为 **RT 在途接线**（工作区未提交新文件+flags/live_server 在途改动）中途写盘所致；**单跑 9/9 passed**。
- 干净重跑（第三跑）：**1691 passed, 3 skipped, 0 failed**（171.7s；基线 1682 + RT 探针 9 = 1691，本轮 DD 零改文件）。门禁结论：**PASS**。

## 红线自查
- ✅ 禁 git 写：零 commit；✅ 禁改 mahjong/ 与 tests/：git status 确认（RT 在途改动非本角色所为）。
- ✅ 禁读 cache_dyn_280_320.pkl（两脚本 assert）；✅ 不跑真机；✅ 不写 corrections.db。
- ✅ 不造假 GT：升级 1 事件/D 臂微负/外推被证伪全部如实报告——本轮核心价值就是「宁漏勿错的数据验证 + 设计稿外推修正」。

## 下一步
1. 主线裁决：候选 2 接线与否（建议不单独接线；设计稿留档备用）；真机验收轮以 LABEL_HINT=1 为主实验臂（1400 裁决的真机 ABBA）。
2. 冲 0.8 的下一杠杆在「手牌行数变化但 multi_change 遮挡重排」证据层（本轮未展开，132 次事件量级但需新证据源，超出候选 2 范畴）。
3. RT K3 探针入库后，known 命中率提升会间接增加桌面新槽多数票供给——届时候选 2 升级门通过率可能自然上升，可复算本脚本复核。
4. 产物清单：report.md（本文件）、pending_upgrade_replay_1500.py/.json、four_arm_1500.py/.json、wiring_design_1500.md。
