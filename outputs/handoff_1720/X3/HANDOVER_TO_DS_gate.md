# HANDOVER_TO_DS：gt_checked 消费对接与判读前置门（新3 · 第六轮）

## DS 本线实跑入口（一条命令）

```
.venv\Scripts\python.exe -X utf8 tools\gt_review\ds_consumer_smoke.py --src outputs\handoff_1720\X3\user_first_run\gt_checked_60-160_gt_v1.json --report <DS侧日志路径>.json
```

当前实跑结果（第六轮，新3 已跑，**DS 侧请复跑留自己的日志**）：C1–C6 全 PASS、
gate=BLOCKED（owner 已核 3/未核 102）、存活 105、独立事件 92。

## gate 接入 DS 判读入口（技术约定）

DS 判读脚本（归属/账本指标计算）入口处加三行：

```python
import json, subprocess, sys
r = subprocess.run([r".venv\Scripts\python.exe", "-X", "utf8",
                    r"tools\gt_review\ds_consumer_smoke.py", "--src", GT_CHECKED_PATH,
                    "--report", r"<DS侧日志>\gt_gate_check.json"], capture_output=True, text=True, encoding="utf-8")
gate = json.load(open(r"<DS侧日志>\gt_gate_check.json", encoding="utf-8"))["counts"]["gate"]
assert r.returncode == 0 and gate["status"] == "OPEN", \
    f"判读前置门未放行: {gate['status']} 已核{gate['owner_verified_count']}/未核{gate['owner_unverified_count']}"
```

- **gate 语义（严格，对齐协议 §2 owner 逐条核无豁免）**：gt_checked 产物中任一条
  `owner_unverified=true` 即 BLOCKED；全核完（=0）才 OPEN，归属指标才出数。
- DS 侧日志 = 上述 `--report` JSON（含 checks C1–C6 + gate 数字 + 判读出数），每次判读留一份，
  与 GT 产物 sha256 一起归档，判读可追溯。

## 消费端读数要点

- `owner_distribution`（我/下家/对家/上家/unknown/other）：本家召回与错锚率分母来源。
- `arb_disputed`：仲裁存疑条目，协议 §4 保守口径——分母含之、分子不含之。
- `independent_events`：协议 §1 独立事件实算（判据级样本 ≥100 独立事件按此数累计）。
- **概念区分**：`judged_events_excluding_owner_unverified`（单产物校对完成度过滤）
  ≠ 双人对比的 owner 一致率分母（README 附录 A：双方都保留(keep/edit)且对齐条目对）。

## 产物文件名（第六轮精确化）

GT 产物文件名**恰为** `gt_checked_<seg>_<checked_version>.json`（C2 用全名精确相等校验，
带任何前缀的旧命名会被拒）。首跑产物路径：
`outputs/handoff_1720/X3/user_first_run/gt_checked_60-160_gt_v1.json`
（用户校对完成后同路径重导出覆盖，gate 转 OPEN。）
