# wiring_design_1500.md — 候选 2（pending 双证据）接线设计稿（给接线轮直接照做）

角色：DD　日期：2026-12-31　基线 HEAD=9bac34a（r25看门狗巡检）。**本轮零改 mahjong/ 与 tests/**。

## 0. 离线闭环结论摘要（接线可行性依据）

- 升级次数：稠密 **3**（三相位同一事件 t=81.4s "5条"，去重后实际 **+1 次真实召回**）、稀疏 **0**——**远低于 1400 设计稿外推的 ≈14/≈9**（外推把 pending 类漏检全部当作可升级，实际只有「存续 ≥2 帧 && 未确认 && 桌面新槽多数票同票」三者同时满足才升级；本双缓存仅 1 事件通过三重门）。
- 误升级率：**0/3 = 0%**（升级名 5条 == 该槽多数票 share=1.0；该槽最终未被归属冲突打回）。数据支持「宁漏勿错」：门足够窄，漏多错少。
- 确认时延：2.1s（挂起 81.4s → 桌面新槽 83.5s），在 hand_window=5s 内。
- D 臂端到端：稠密 D=0.5889 vs B=0.6000（**Δ−0.0111**）、稀疏 D=B=0.6957——**候选 2 单独接线的离线净收益 ≈ 0 甚至微负**（1 个新锚反而扰动了个别 pair：40|60 0.4286→0.4286、50|60 0.4815→0.3704）。结论：**召回修复路径的上限被三重门压死，候选 2 不值得单独接线冲 0.8**；回填开启（C 臂 +8.9pp/+6.0pp）仍是主线收益最大路径。接线轮执行与否交主线裁决，设计稿如下以备用。

## 1. `mahjong/tm_hand_lock.py` — pending_removed() getter

```python
# 位置：HandStabilizer 类内，reset() 之后、_result() 之前（约 :41 前）
def pending_removed(self) -> Optional[tuple[str, float]]:
    """当前挂起中的疑似出牌（候选 2 只读视图）：(牌名, 挂起起始t)；无挂起返回 None。

    只读不改动 pending 状态机；供上层做"桌面新槽多数票"交叉验证（MAHJONG_HAND_PENDING_EVIDENCE）。
    注意 removed 是挂起时按 Counter(current)-Counter(pending) 算出的首张；多张同时少的挂起
    （遮挡重排）这里返回首张，上层多数票对不上自然不升级，无需在本层展开。
    """
    with self._lock:
        if self._pending is None or not self.current:
            return None
        removed = sorted((Counter(self.current) - Counter(self._pending)).elements())
        if not removed:
            return None
        return removed[0], self._pending_t
```

配套：`__init__` 加 `self._pending_t: Optional[float] = None`；`_accept()` 置 `self._pending = None` 时同步清 `self._pending_t = None`；`update()` 挂 pending 处（:107 `self._pending = tiles`）同步 `self._pending_t = float(t)`。**挂起点只有一处**（tm_hand_lock.py:107），改动面 3 行。

## 2. live_server 升级路（伪代码，`_auto_worker` 第 6 步旁）

```python
# 开关：MAHJONG_HAND_PENDING_EVIDENCE（默认 "0"，flags.py 登记：
#   "MAHJONG_HAND_PENDING_EVIDENCE": "0",  # 2026-12-31 候选2 pending双证据升级：挂起≥2帧+桌面新槽多数票同票才升级为 discard（默认关=宁漏勿错）
# 位置：MAHJONG_HAND_LABEL_HINT 行后；读取用 env_flag（flags.py:39，缺省走 default 参数传 "0"））

_hs_pending_first_t = None   # _auto_worker 循环外
_hs_pending_name = None

# 循环内，第 6 步算出 hs_res 后、memory.update 前：
eff = hs_res.get("discard")   # 常规检出（现网逻辑不动）
if _env_flag("MAHJONG_HAND_PENDING_EVIDENCE", "0"):
    pend = hs.pending_removed()
    if pend is not None:
        name, t0 = pend
        if _hs_pending_name == name and _hs_pending_first_t is not None:
            # 同名挂起存续中；存续帧数以帧计数（帧 ≈ 缓存观测间隔，live 由调用节拍决定）
            _hs_pending_frames += 1
        else:
            _hs_pending_name, _hs_pending_first_t, _hs_pending_frames = name, t0, 1
        if eff is None and _hs_pending_frames >= 2:
            hit = _desktop_new_slot_majority_vote(name, t0, window=5.0, mem=mem)
            # _desktop_new_slot_majority_vote：mem._tracks 中 first_t ∈ [t0-0.5, t0+5.0]、
            # votes Top1 == name 的槽位（取 share 最高）；实现 ≤15 行，纯读，不写任何状态。
            if hit is not None:
                eff = name   # 升级：同帧常规检出缺位时以升级名喂入
    else:
        _hs_pending_name, _hs_pending_first_t, _hs_pending_frames = None, None, 0
memory.update(..., hand_discard=eff)
```

要点：
- **升级只补位不覆盖**：常规检出（discard）优先，`eff is None` 时才用升级名——不改变 one_swap/one_less 任何现有判定；
- 时效：`first_t ∈ [t0-0.5, t0+5.0]` 即 hand_window 同款 5s；升级喂入后由 `_hand_hint` 消费即清机制（table_memory.py:552-559）保证只锚一次；
- 与候选 1 场景互斥：候选 1（stable_min=1）未接线，升级路自带 stable 前置（挂起 ≥2 帧），两者不会同时生效；
- diagnostics 观测：升级命中时往 `auto_ignores` 同款旁路列表 append（`{"t","tile","share"}`，≤3 行），供真机审计升级/误升级。

## 3. 回归用例清单（tests/test_hand_pending_evidence.py，接线轮新建）

1. `test_default_off_byte_identical`：开关缺省 0，同驱动喂挂起+新槽序列，开启前 vs 开启后（env 显式 "0"）`history_rows()` 逐字节等价（1390 `test_no_spoiler...` 同款口径）；
2. `test_upgrade_requires_double_evidence`：挂起 ≥2 帧 + 多数票同票 → discard 喂入（zone_source=="hand"/ev_hand）；**任一缺位（存续 1 帧 / 票名不同）不喂**；
3. `test_single_evidence_observed_not_anchored`：挂起 ≥2 帧但无新槽同票 → 只记 diagnostics、不喂 discard（宁漏勿错）；
4. `test_hand_window_expiry`：新槽 first_t 在 t0+5s 外 → 不升级（hint 过期，_hint_active tm_turn.py:22-23 兜底双保险）;
5. `test_normal_detect_priority`：同帧常规检出与升级候选并存 → 常规检出胜出（升级只补位）；
6. `test_flags_registered_default_zero`：FLAG_DEFAULTS 含新键且 == "0"（test_strict_causal_river 语义同款）；
7. `test_getter_readonly`：`pending_removed()` 前后 `hs._pending`/`_stable` 不变（纯读）。

## 4. 守卫白名单预估（按 b3eefaa/1390 窄白名单先例）

| 守卫 | 触碰点 | 预估写法 |
|---|---|---|
| `test_server_arch_guards._auto_worker` | `_auto_worker` 内新增 if 块（升级路） | `MAHJONG_HAND_PENDING_EVIDENCE` 加入 `_DEFAULT_OFF_HOOKS`（+1 键）；升级 if 块整体在开关下 → 走现有顶层 If 豁免路，**无需新增 kwarg 归一**（hand_discard kwarg 仍是 `hs.get("discard")` 原表达式，未动 1390 豁免） |
| `test_strict_causal_river` | FLAG_DEFAULTS 断言 | 追加 1 行 `assert FLAG_DEFAULTS["MAHJONG_HAND_PENDING_EVIDENCE"] == "0"`（断言只增不减） |
| `test_table_arch_guards` | tm_hand_lock.py 不在 STAY 钉死清单（_accept/update 改 3 行 + getter） | 预先核对 `PINNED_STAY`/`PINNED_TABLE` 集合是否含 HandStabilizer 方法；若钉死则按"钉新基准"纪律出 r2x 快照重钉（改动 3 行 + 新 getter，逐字快照），**绝不放宽断言** |
| `flags.py` 登记 | FLAG_DEFAULTS +1 行 | 无守卫（描述行） |

接线轮工作量预估：tm_hand_lock 3+15 行、live_server ~20 行、flags.py 1 行、新测试文件 7 用例、守卫 2-3 处适配——与 1390 接线同量级。

## 5. 给主线的裁决建议（数据打头）

1. **候选 2 离线净收益 ≈ 0（D−B=−1.1pp/0.0pp）**，升级门三重过滤后仅 +1 事件/双缓存——**单独接线不推荐**；若接线，唯一价值口径是"真机 hand 质量低于缓存时 pending 漏检占比更高"（v5 §5 假设，离线无法验证），按选项保留设计稿。
2. **冲 0.8 的现实路径仍是 C 路径（回填开）**：C=0.6889/0.7561 已是离线可达上限，且 1400 已证错锁零沉淀。主线 1400 裁决"默认开须真机 ABBA+用户验收"——真机验收轮应把 LABEL_HINT=1 作为主实验臂，D 臂（候选2）最多作为附加观测臂。
3. 若主线坚持两路都上真机：先 C 后 D（D 的误升级率 0% 证明安全，但收益未证；C 收益已证）。
