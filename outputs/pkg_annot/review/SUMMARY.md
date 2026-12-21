# 复核批次（人工标注用）

> 由 `build_review_batches.py` 生成；每批只含选定的帧副本 + 该批预标注子集。

## 进度（2026-12-21 更新）

- **batch1_holdout 已完成**：用户实际标注 7 帧（300~312s：f0304/f0306/f0308/f0310/f0315/f0319/f0320）163 条，
  已合并进 `../labels_v2.jsonl`（457 行/66 帧）并重训探针头 v2（见 `outputs/pkg_finetune/report_v2.md`）。
  开局 8 帧（f0001~f0021）不在本次导出中；认不清的牌取消未标（不计入分母）。
- **batch2_train / batch3_train 待标注**（28 帧 + 19 帧）。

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

