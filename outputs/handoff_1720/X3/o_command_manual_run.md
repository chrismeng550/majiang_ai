# o 命令真机人工验证 · 陪跑记录（新3 · 第四轮）

## 验证信息

| 项 | 值 |
|---|---|
| 验证时间 | 2027-01-01T16:26:36（调用与返回同秒完成） |
| 验证方式 | 真机实际调用 `ReviewSession.open_video()`（非 mock），真实视频文件 |
| 视频文件 | `data/uploads/麻将素材1.mp4`（2,519,282,895 字节 ≈ 2.35GB，2026-12-17 21:04） |
| 开关状态 | `MAHJONG_GT_REVIEW_TOOL=1` 临时设置，调用后已还原默认关 |
| 返回消息 | `[OK] 已用系统默认播放器打开: d:\AI-Projects\mahjong_ai_v1\data\uploads\麻将素材1.mp4（请手动拖到提示时间点）` |
| 桌面现象 | 系统默认播放器窗口弹出该视频（用户可在桌面看到；不需要时直接关闭窗口即可） |

## 与自检 mock 的关系

- selfcheck S14（mock `os.startfile`）已证明**调用路径与开关门控**：开关关→不调用；开→`startfile` 收到视频路径。
- 本记录为**真机端到端**补充：真实文件、真实系统播放器弹出成功，无异常抛出。
- 两者合计构成 o 命令完整验证链：逻辑路径（mock）+ 真实效果（本记录）。

## 复现命令

```
set MAHJONG_GT_REVIEW_TOOL=1
.venv\Scripts\python.exe -X utf8 tools\gt_review\gt_review.py review --work <work目录> --video data\uploads\麻将素材1.mp4
（review 界面按 o）
```
