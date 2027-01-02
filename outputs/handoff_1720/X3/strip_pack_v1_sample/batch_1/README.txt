盲判 strip 包 batch_1（strip_pack_v1，生成于 2027-01-02 18:13:55）

本批条目: 4 条（t_s 60~63.55s，seg 过滤=无，verdict 过滤=all）
条图窗口: t-1.5s ~ t+1.0s 共 5 帧（黄字时间戳，帧序时间递增）
work 来源: d:\AI-Projects\mahjong_ai_v1\tools\gt_review\user_first_run_work（只读未动）
视频: d:\AI-Projects\mahjong_ai_v1\data\uploads\麻将素材1.mp4

判定标准（第九/十轮沿用，AI 零代判）:
  留   = 人和牌名都看清了（条号填 keep）
  删   = 明确没有打牌动作（填 delete）
  不确定删 = 有动作但看不清牌名（填 不确定删）
  改   = 牌名或归属错了（填 edit + 改后牌名/改后owner 列；owner 存疑填 unknown）

填表规则: 只填 判定/改后牌名/改后owner/note 四列；前五列是落库防呆键，不要改。
条号是校对工作目录的全局序号（第几条），分批不重编。

落库命令（四元断言防呆）:
  .venv/Scripts/python.exe -X utf8 tools/gt_review/apply_verdicts.py --work d:\AI-Projects\mahjong_ai_v1\tools\gt_review\user_first_run_work --file <本目录>/判定表.csv --dry-run
  （dry-run 无误后去掉 --dry-run 正式落库）
