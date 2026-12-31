# GEMMA 1400 轮报告——前端轮询提频接线

**结论：380→300、900→500 两行接线完成，全量 1682 passed / 3 skipped / 0 failed（基线 1678+新增 4），播放态轮询 +26.7% 无服务端争用风险，红线零违反。**

- 开工 HEAD：`5ad7289`（≥ b3eefaa ✅，git pull "Already up to date"）
- 全量回归：**1682 passed, 3 skipped, 0 failed**（431s；要求 ≥1679 达标）

## 改动清单（6 文件）

| 文件 | 改动 |
|---|---|
| `mahjong/templates/glasses_js.py:162` | 播放态 `ts - lastPollTs > 380` → `> 300` |
| `mahjong/templates/glasses_js.py:2764` | 暂停态 `setInterval(..., 900)` → `setInterval(..., 500)` |
| `tests/test_glasses_poll_rate.py` | 新增 4 测试：旧值不存在、新值存在、pollBusy 单飞行结构完好、`:2769` `setTimeout(openEntry, 900)` 仍在（防误改锚定） |
| `tests/test_view_arch_js.py:23,30` | 守卫重钉：`_GLASSES` 与渲染页 SHA256 |
| `tests/test_view_arch_html_split.py:29,31` | 守卫重钉：同上 |
| `tests/test_view_arch_templates.py:50,51` | 守卫重钉：同上 |

未动：后端路由、pollBusy 单飞行结构（:167-178）、`:2769` openEntry 入场动画、`:2766` autoplay 350、`_LANDING` 哈希（6547e061… 未变）。

## 阶段①口径核对与守卫发现（与 1390 结论的偏差）

- `:162`、`:2764` 确认在 `hud_js_poll` 子模块内；`:2769` `setTimeout(openEntry, 900)` 为入场动画延时，未动。
- **1390 轮"tests 0 覆盖"结论已过时**：全库 grep 发现 3 个测试文件将整个 `_GLASSES` 模板/渲染页钉死为 SHA256 指纹（`test_view_arch_js.py`、`test_view_arch_html_split.py`、`test_view_arch_templates.py`，共 6 处断言），改任何模板字节都会失效。
- **窄白名单纪律处理**（先例：b3eefaa"守卫重钉 r20 快照"）：仅重钉哈希常量值，断言结构、测试函数、比较方式零改动，断言未放宽。模板结构断言（拼接顺序、子模块符号同一性、`hud_js_poll.endswith("</script>\n")` 等）全部原样通过。

## 阶段④负载核算（只读估算）

- **播放态**：2.63 → 3.33 QPS（**+26.7%**），每客户端 +0.70 req/s；4 端同看 +2.8 req/s。
- **暂停态**：1.11 → 2.00 QPS（+80%）。
- **`record.auto_lock` 争用风险：无**。`_glasses_payload`（live_server.py:1838）在 auto_lock 临界区内仅做内存 dict 拷贝 + `_manual_hand_active` 微秒级属性/浮点比较，无 IO；识别 worker 对同一锁只做短暂 history 清空。临界区滞留微秒级，提频不改变锁竞争格局。
- **pollBusy 单飞行结构**（:167-178）天然串行化同客户端请求（并发 ≤1），后端 `_glasses_payload` 为轻量内存读，服务端无排队风险。
- **URL 参数化备选：不提供不实施**——增量 >20%（+26.7%）但按上两条判断无服务端风险，激进值成立；亦无低端设备风险证据，保守值 340/600 不采用。
- 佐证数据：1390 轮遥测复现（`outputs/handoff_1370/RT/telemetry.jsonl` 141 帧，处理帧间隔 dt p50=0.781s、p90=1.187s，与任务书口径一致）；处理 0.30s + 380ms 轮询 + RTT 的闪烁归因成立，本接线将轮询项压至 300ms/500ms，配合主线帧率线共同收窄 blink 暴露时长。

## 红线自查

- ✅ 禁 git 写（无 add/commit/push）
- ✅ 改动仅 `glasses_js.py` 两处常量 + 新测试文件 + 3 个指纹守卫重钉（窄白名单）
- ✅ 不动后端路由 / 不动 `:2769`
- ✅ 禁读 `cache_dyn_280_320.pkl`（未接触）
- ✅ 不跑真机、不写 `corrections.db`
- ✅ 断言不放宽（守卫仅重钉哈希值，结构断言原样）
- ✅ 已知 flaky 未干扰：本轮全量 0 failed
