# 复核批次（人工标注用）

> 由 `build_review_batches.py` 生成；每批只含选定的帧副本 + 该批预标注子集。

## 进度（2026-12-21 更新）

- **batch1_holdout 已完成**：用户实际标注 7 帧（300~312s：f0304/f0306/f0308/f0310/f0315/f0319/f0320）163 条，
  已合并进 `../labels_v2.jsonl`（457 行/66 帧）并重训探针头 v2（见 `outputs/pkg_finetune/report_v2.md`）。
  开局 8 帧（f0001~f0021）不在本次导出中；认不清的牌取消未标（不计入分母）。
- **batch2_train 已完成**（2026-12-21 下午）：28 帧 / 535 条 → `batch2_labels.jsonl`，合并进 `../labels_v3.jsonl`（992 行/94 帧），
  重训探针头 v3 并部署（见 `outputs/pkg_finetune/report_v3.md`）。
- **batch3_train 待回收导出**（19 帧 / 413 行，43~98s，push 7 / crowd 4 / rot 3 / meld 3 / occ 2）：
  用户 12-21 晚称已标完，但 12-22 在 `Downloads`、桌面/文档、Chrome LocalStorage（`mahjong_eval_bench_labels_v1` 仅 45 帧/698 条 = batch1+batch2）均未找到含这 19 帧的导出文件；
  需用户从标注页面再导出一次（或告知路径），再走 `merge_labels.py` → `eval_dump.py dump` → `build_features_v3.py` → `probe_v3.py` 并入 v4。帧清单 `batch3_train/frames.txt`，预标注 `batch3_train/preannot.jsonl`。

## batch1_holdout：15 帧 / 226 行预标注（high 175，mid/low 51）

- 目录：`outputs/pkg_annot/review/batch1_holdout/`（`frames/`、`preannot.jsonl`、`frames.txt`）
- 时间范围：0 ~ 311950 ms
- 场景：crowd 5、meld 5、rot 2、normal 2、push 1

## batch2_train：28 帧 / 546 行预标注（high 523，mid/low 23）

- 目录：`outputs/pkg_annot/review/batch2_train/`（`frames/`、`preannot.jsonl`、`frames.txt`）
- 时间范围：43340 ~ 98500 ms
- 场景：occ 8、push 6、rot 5、crowd 5、meld 4

## batch3_train：19 帧 / 413 行预标注（high 410，mid/low 3）

- 目录：`outputs/pkg_annot/review/batch3_train/`（`frames/`、`preannot.jsonl`、`frames.txt`）
- 时间范围：61196 ~ 98000 ms
- 场景：push 7、crowd 4、rot 3、meld 3、occ 2

