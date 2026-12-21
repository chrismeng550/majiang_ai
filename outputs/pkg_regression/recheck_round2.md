# A3 独立复核 round2（2026-12-21）

复核人：辅助模型，只读复核，未改核心代码、未 git commit / push。
全部命令在 `D:\ai\majiang_ai` 执行，Python 为 `.venv/Scripts/python.exe -X utf8`。

## 1. 全量 pytest

命令：`.venv/Scripts/python.exe -X utf8 -m pytest -q`

原始输出（尾部）：
```
        assert res["hand_conf"] == pytest.approx(0.95, abs=0.01)
>       assert calls["n"] == 2  # 手牌首轮 1 张 + 桌面 0.3 置信度的东风 1 张
E       assert 9 == 2

tests/test_hand_analysis.py:291: AssertionError
=========================== short test summary info ============================
FAILED tests/test_diagnostics.py::test_top3_probs_and_refine_debug_does_not_change_trusted_row
FAILED tests/test_hand_analysis.py::test_vision_auto_analyze_frame_with_mocked_models
2 failed, 511 passed in 72.19s (0:01:12)
```

- **passed = 511，failed = 2**。
- 失败用例（2 个，均为已知环境失败）：
  1. `tests/test_diagnostics.py::test_top3_probs_and_refine_debug_does_not_change_trusted_row`
  2. `tests/test_hand_analysis.py::test_vision_auto_analyze_frame_with_mocked_models`（`assert calls["n"] == 2` → `9 == 2`）
- 无其他失败，按要求未修复。
- 临时文件检查：`data/uploads/_pytest_realtime_tmp.mp4` 不存在，无需清理。

## 2. eval_temporal_vote（recovery dump，输出到临时目录）

命令：`.venv/Scripts/python.exe -X utf8 scripts/eval_temporal_vote.py --dump outputs/eval_bench/dump/labeled_recovery_off-500_-250_0_250_500.jsonl --out-dir outputs/pkg_regression/_recheck_tmp`

原始输出（5 行 Top1）：
```
V0 单帧(生产口径,offset=0)                                 211/294 = 71.8%  (ΔV0 +0.0pp, Δ56.8 +15.0pp)
接入后：桌面记忆票数(lock_min_hits=3)+手牌TileVoter              222/294 = 75.5%  (ΔV0 +3.7pp, Δ56.8 +18.7pp)
对照：同上但 lock_min_hits=2                               219/294 = 74.5%  (ΔV0 +2.7pp, Δ56.8 +17.7pp)
对照：TileVoter 全量 5 帧 ±0.5s                            221/294 = 75.2%  (ΔV0 +3.4pp, Δ56.8 +18.4pp)
对照：TileVoter 全量 3 帧 {0,+250,+500}                    224/294 = 76.2%  (ΔV0 +4.4pp, Δ56.8 +19.4pp)
changes: gain 18, loss 7
report: outputs\pkg_regression\_recheck_tmp\report.md
```

五行数字：211 / 222 / 219 / 221 / 224，对应 71.8% / 75.5% / 74.5% / 75.2% / 76.2%——与任务预期完全一致。
复核后已删除 `outputs/pkg_regression/_recheck_tmp`，未覆盖 `outputs/temporal_vote_recovery/`。

## 3. 定向测试

命令：`.venv/Scripts/python.exe -X utf8 -m pytest tests/test_table_dedupe_recovery.py tests/test_det_remap.py tests/test_tile_vote.py tests/test_label_calibration.py -q`

原始输出：
```
..........................                                               [100%]
26 passed in 5.15s
```

- **26 passed，0 failed**（与预期一致）。

## 4. 结论：与主模型报告是否一致

对比 `outputs/temporal_vote_recovery/report.md` 与 `outputs/temporal_vote_recovery/summary.csv`：

| 口径 | 本次复核 | 主模型 report/summary.csv | 一致 |
|---|---:|---:|---|
| V0 单帧 | 211/294 = 71.8% | 211/294 = 71.8% | ✅ |
| 接入后（lock_min_hits=3 + TileVoter） | 222/294 = 75.5% | 222/294 = 75.5% | ✅ |
| 对照 lock_min_hits=2 | 219/294 = 74.5% | 219/294 = 74.5% | ✅ |
| TileVoter 全量 5 帧 ±0.5s | 221/294 = 75.2% | 221/294 = 75.2% | ✅ |
| TileVoter 全量 3 帧 {0,+250,+500} | 224/294 = 76.2% | 224/294 = 76.2% | ✅ |
| matched / missed | 277 / 17 | 277 / 17 | ✅ |

**结论：全部一致，无差异。** 全量 pytest 的 2 个失败与已知 2 个环境失败完全吻合，无新增失败；定向测试 26 passed 符合预期。
