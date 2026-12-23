# R4 归属真值修正后 ab_step5b.py 结果（40-100s）

命令：`.venv\Scripts\python.exe -X utf8 outputs/pkg_step5\ab_step5b.py`
修正内容：`owner_events_gt.jsonl` 中 t≈68.34 我/发财→我/白板，t≈69.24 下家/发财→下家/1条，新增 t=69.9 下家/1条 discard；另写 `hand_gt_20261223.json`。

| 版本 | owner_top1 | wrong_owner_rate | certain_rate |
|---|---|---|---|
| base | 0.0333 | 0.0 | 0.0333 |
| fix | 0.0333 | 0.0 | 0.0333 |

（原样抄录自 `ab_step5b.py` 输出的 `base["40-100s"]` 与 `fix["40-100s"]`；完整输出见 `r4_ab_step5b.log`。）
