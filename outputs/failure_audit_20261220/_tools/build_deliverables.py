# -*- coding: utf-8 -*-
import cv2, json, csv, os
from PIL import Image, ImageDraw, ImageFont
OUT = "outputs/failure_audit_20261220"
SHOT = os.path.join(OUT, "screenshots")
os.makedirs(SHOT, exist_ok=True)
VIDEO = r"data/uploads/麻将素材1.mp4"
LOG = {"cda17f": "data/learning/diagnostics/麻将素材1_cda17f5394b0_20261219_201047.jsonl",
       "dc8007": "data/learning/diagnostics/麻将素材1_dc80071b47cc_20261219_212335.jsonl",
       "04cc5d": "data/learning/diagnostics/麻将素材1_04cc5d59d739_20261220_140244.jsonl"}
LOGROWS = {k: [json.loads(l) for l in open(v, encoding="utf-8") if l.strip()] for k, v in LOG.items()}
F = "C:/Windows/Fonts/msyh.ttc"
f_cap = ImageFont.truetype(F, 24); f_cap2 = ImageFont.truetype(F, 21); f_lab = ImageFont.truetype(F, 20)

cap = cv2.VideoCapture(VIDEO); FPS = cap.get(cv2.CAP_PROP_FPS)
def grab(t):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * FPS))); ok, img = cap.read(); return img

# no, ms, cat, phen, pred, tile, player, action, coll, occ, rot, shake, source, truth, note, shot, spec
R = []
def add(**kw): R.append(kw)

add(no=1, ms=43340, cat="牌名错判（手牌）",
 phen="手牌位竖立的西风被识别成南风；整手预测「5筒 5筒 7万 南风 2筒 8万 5条 白板」，人工整手纠正仅该位为西风。44.552s 同一错误再次出现。",
 pred="南风（手牌位）", tile="西风", player="未知", action="未知", coll="否", occ="否", rot="否", shake="否",
 source="corrections id=70,71,85（bbox 981.9,641.5,1116.7,823.9）；画面帧 43.34s", truth="人工确认（纠错库）",
 note="牌面正面完整可见、竖立未倒；0.8s 内全局位移 (-0.4,1.6)px，排除晃动/遮挡。",
 slug="hand_xifeng_as_nanfeng", spec=dict(t=43.34, rect=(560,560,1420,900)))

add(no=2, ms=47148, cat="牌名错判（手牌）",
 phen="同一张手牌西风再次被识别为南风；整手预测「7万 南风 2筒 8万 5条 白板 2万 8万 1筒 2万」，人工纠正为西风；47.148/47.965/48.082 三次复现。",
 pred="南风（手牌位）", tile="西风", player="未知", action="未知", coll="否", occ="否", rot="否", shake="否",
 source="corrections id=94,95,101,102,107,108（bbox 701.7,635.5,839.4,827.5）", truth="人工确认（纠错库）",
 note="牌面正面可见、竖立；与案例1为同一类系统性混淆（西↔南），非遮挡/旋转所致。",
 slug="hand_xifeng_as_nanfeng", spec=dict(t=47.148, rect=(680,610,900,850)))

add(no=3, ms=53051, cat="归属错误（牌名正确）",
 phen="桌面平躺斜放的西风牌名判对，但归属判为「对家」，人工改为「我」。",
 pred="西风 / 归属 对家", tile="西风", player="我", action="出牌（用户标记 52.332s 我打西风）", coll="否", occ="否", rot="是", shake="否",
 source="corrections id=84（bbox 916.3,404.0,1040.5,469.1）；cda17f T5 西风[917,404,1039,468] owner=我；marks id=10 t=52.332", truth="人工确认（纠错库+人工标记）",
 note="牌斜放约135°；分类器 top1 为南风(0.247)、西风仅0.089，牌名正确靠检测标签。",
 slug="xifeng_owner_wrong", spec=dict(t=53.051, rect=(916.3,404.0,1040.5,469.1)))

add(no=4, ms=57479, cat="牌名错判（斜放低置信度）",
 phen="桌面平躺斜放的西风先被读成「2万」(57.479)，再被读成「4筒」(58.832)；归属始终为下家。",
 pred="2万 / 4筒", tile="西风", player="下家", action="未知", coll="否", occ="否", rot="是", shake="否",
 source="corrections id=72,86（bbox 924.7,339.7,1017.5,402.2）；cda17f T8 西风 conf 0.155/0.152，det=4筒", truth="人工确认（纠错库）",
 note="分类器 top3 为南风0.155/4条0.119/西风0.089，西风不在首位；牌斜倒约135°。",
 slug="xifeng_as_2wan_4tong", spec=dict(t=57.479, rect=(924.7,339.7,1017.5,402.2)))

add(no=5, ms=61996, cat="误检（错牌名）",
 phen="紧贴绿墙、斜放的一张带绿红纹样的牌被识别为「白板」并挂归属「我」；人工标记忽略误检，62.531s 复现。",
 pred="白板", tile="未知（人工标记误检，非白板）", player="不适用", action="不适用", coll="否", occ="是", rot="是", shake="否",
 source="corrections id=96,82（table_hide，bbox 960.9,204.5,1053.6,273.6）", truth="人工确认（纠错库）",
 note="该牌靠绿墙、牌面斜放；白板是无字牌，说明“低对比/无字”先验在误判。",
 slug="fp_baiban_near_wall", spec=dict(t=61.996, rect=(960.9,204.5,1053.6,273.6)))

add(no=6, ms=61996, cat="牌名错判+归属错误（横倒）",
 phen="桌面平躺横倒的北风被识别为「西风」，归属在下家/上家/对家间反复变更；人工在 61.996/62.063/62.531/63.224/63.363 多次纠正为北风、对家。",
 pred="西风", tile="北风", player="对家", action="未知", coll="否", occ="否", rot="是", shake="否",
 source="corrections id=97,109,81,74,88,75,103（bbox 874,354,974,417）；cda17f T9/T8 北风 conf 0.547–0.642", truth="人工确认（纠错库）",
 note="牌横倒约90°；同一张牌在 西风/北风 间来回跳，角度鲁棒性不足。",
 slug="beifeng_as_xifeng", spec=dict(t=61.996, rect=(874.2,354.3,972.2,418.2)))

add(no=7, ms=63224, cat="归属错误（牌名正确）",
 phen="桌面平躺的西风牌名判对，归属由「我」改为「下家」。",
 pred="西风 / 归属 我", tile="西风", player="下家", action="未知", coll="否", occ="否", rot="是", shake="否",
 source="corrections id=87,73（bbox 986.7,354.0,1077.6,446.5）；cda17f T8 西风 conf 0.14 det=3条", truth="人工确认（纠错库）",
 note="牌横放约90°；检测标签=3条、分类 top1=西风0.14，二者冲突。",
 slug="xifeng_owner_wrong", spec=dict(t=63.224, rect=(986.7,354.0,1077.6,446.5)))

add(no=8, ms=63224, cat="牌名错判（倒置）",
 phen="桌面平躺倒置的北风被识别为「2条」「3条」；63.224–64.952 反复纠正为北风。",
 pred="2条 / 3条", tile="北风", player="上家", action="未知", coll="否", occ="否", rot="是", shake="否",
 source="corrections id=89,104,110,75,83（bbox 823,288,939,360）；cda17f T10 new 2条 conf 0.33 → 64.483 conf 0.141 det=2条 → 65.258 改北风", truth="人工确认（纠错库）",
 note="牌倒置约180°；det=2条 与 cls top1=3条 长期冲突，标签到 65.258 才变为北风。",
 slug="beifeng_as_2tiao_3tiao", spec=dict(t=63.224, rect=(823.1,287.9,938.8,360.2)))

add(no=9, ms=66002, cat="归属错误（牌名正确）",
 phen="北风牌名判对，归属由「上家」改为「对家」。",
 pred="北风 / 归属 上家", tile="北风", player="对家", action="未知", coll="否", occ="否", rot="是", shake="否",
 source="corrections id=111（bbox 823.2,289.0,938.4,358.5）；cda17f T10 北风 conf 0.16 det=2条", truth="人工确认（纠错库）",
 note="同一张倒置北风（与案例8同牌）。",
 slug="beifeng_owner_wrong", spec=dict(t=66.002, rect=(823.2,289.0,938.4,358.5)))

add(no=10, ms=66398, cat="误检（空桌面）",
 phen="绿墙边的空桌面被识别为「白板」，bbox 内并无牌；人工标记忽略误检。",
 pred="白板", tile="无牌", player="不适用", action="不适用", coll="否", occ="否", rot="不适用", shake="否",
 source="corrections id=90（table_hide，bbox 806.8,362.3,894.7,418.7）", truth="人工确认（纠错库）",
 note="裁剪图内只有桌面与墙沿；属纯背景误检。",
 slug="fp_baiban_empty_table", spec=dict(t=66.398, rect=(806.8,362.3,894.7,418.7)))

add(no=11, ms=70333, cat="牌名错判（碰撞）",
 phen="桌面平躺的发财被识别为「西风」(70.333) 与「3筒」(70.409)；轨迹 69.167 进入 collision，69.467 标签 发财→3筒，71.124 才改回发财。",
 pred="西风 / 3筒", tile="发财", player="我", action="未知", coll="是", occ="否", rot="是", shake="否",
 source="corrections id=105,91,76（bbox 956.6,322.1,1068.1,398.6）；cda17f T13 collision 69.167，tile_changed 69.467 conf 0.103", truth="人工确认（纠错库）",
 note="69.167 相邻位置新出现 T14(1条)，两牌靠拢触发碰撞；cls top3 白板0.103/3条0.091，置信度极低。",
 slug="facai_as_3tong_collision", spec=dict(t=70.333, rect=(956.6,322.1,1068.1,398.6)))

add(no=12, ms=70409, cat="牌名错判（碰撞相邻）",
 phen="桌面平躺的1条被识别为「西风」；与发财相邻，69.167 起同处碰撞区域。",
 pred="西风", tile="1条", player="下家", action="未知", coll="是", occ="否", rot="是", shake="否",
 source="corrections id=92,77（bbox 1063.1,337.5,1172.6,424.2）；cda17f T14 new 69.167 1条 conf 0.225 det=3筒", truth="人工确认（纠错库）",
 note="cls top3 白板0.225/3条0.067/9万0.065。",
 slug="1tiao_as_xifeng", spec=dict(t=70.409, rect=(1063.1,337.5,1172.6,424.2)))

add(no=13, ms=72102, cat="误检（遮挡牌）",
 phen="右下角被绿墙遮住下半部的牌被识别为「南风」并挂归属「我」；人工忽略误检。同位置 72.957 被纠正为西风（见案例16）。",
 pred="南风", tile="未知（同位置72.957人工确认为西风）", player="不适用", action="不适用", coll="否", occ="是", rot="是", shake="否",
 source="corrections id=78（table_hide，bbox 1193.0,403.2,1309.5,461.0）；cda17f T8 西风 conf 0.488 det=1条 top3 南风0.488", truth="人工确认（纠错库）",
 note="牌只露出上半部「西」字；分类器给南风0.488，半截字被补全成错字。",
 slug="nanfeng_fp_occluded", spec=dict(t=72.102, rect=(1193.0,403.2,1309.5,461.0)))

add(no=14, ms=72291, cat="轨迹串牌+牌名错判（遮挡）",
 phen="手推牌后牌位轻微左移：原在 [833,335,952,391] 的北风轨迹 T10 在 72.291 跳到 [729,347,825,415] 的9万牌上并保持「北风」；72.163 同位置另有新轨迹 T24 标「3万」；72.746 仍判「3万」，73.069/73.137 才改判9万，73.445 又回退「3万」。",
 pred="北风 / 西风 / 3万", tile="9万", player="对家", action="未知（画面可见手部推牌）", coll="是", occ="是", rot="是", shake="否",
 source="corrections id=106,93,112,83（移动后纠正，bbox 730.7,348.4,824.9,411.8）；cda17f moving T10 72.291 prev[833,335,952,391]→[729,347,825,415]；tile_changed 73.069 北风→9万 (top3 3万0.268/9万0.194)", truth="人工确认（纠错库）",
 note="9万下半部被绿墙遮挡；推牌使轨迹跳到相邻牌位，属典型“牌位轻微变化后串牌”。",
 slug="9wan_track_swap", spec=dict(t=72.291, rect=(690,285,1010,470)))

add(no=15, ms=72957, cat="牌名错判（移动后）",
 phen="推牌移动后，1条被识别为「北风」，人工纠正为1条。",
 pred="北风", tile="1条", player="下家", action="未知", coll="是", occ="否", rot="是", shake="否",
 source="corrections id=98（移动后纠正，bbox 1061.5,338.4,1171.9,424.2）；cda17f T14 1条 conf 0.344 det=3筒 top3 白板0.344/1筒0.183", truth="人工确认（纠错库）",
 note="与案例14同一推牌动作期间；检测标签=3筒、分类 top1=白板，均非真值。",
 slug="1tiao_as_beifeng", spec=dict(t=72.957, rect=(1061.5,338.4,1171.9,424.2)))

add(no=16, ms=72957, cat="牌名错判（遮挡）",
 phen="右下角被绿墙遮住下半部的西风被识别为「南风」，人工纠正为西风。",
 pred="南风", tile="西风", player="下家", action="未知", coll="否", occ="是", rot="是", shake="否",
 source="corrections id=99（bbox 1195.2,403.7,1309.2,460.4）；cda17f T8 西风 conf 0.209 det=1条 top3 南风0.209/3万0.16", truth="人工确认（纠错库）",
 note="半截字被补成南风；与案例13为同一张牌。",
 slug="xifeng_as_nanfeng_occluded", spec=dict(t=72.957, rect=(1195.2,403.7,1309.2,460.4)))

add(no=17, ms=74063, cat="轨迹串牌",
 phen="下家西风轨迹 T8 在 74.235 从 [1195,403,1309,460] 跨 2.9 张牌跳到 [859,348,990,435] 的红中牌上（jump dist_tiles=2.9），标签仍「西风」、归属仍「下家」；人工在 74.063 纠正为红中/上家。",
 pred="西风（轨迹落在红中牌上）", tile="红中", player="上家", action="未知（画面可见手正在放置该牌）", coll="是", occ="是", rot="是", shake="否",
 source="corrections id=79（bbox 859.6,349.2,989.0,433.3）；cda17f jump T8 74.235 dist_tiles=2.9；dc8007 T20 74.109 det=红中 cls top1 9万0.378", truth="人工确认（纠错库）",
 note="本批最典型的跨牌位串牌：轨迹整体搬到另一张牌上并沿用旧标签与旧归属。",
 slug="hongzhong_track_jump", spec=dict(t=74.063, rect=(859.6,349.2,989.0,433.3)))

add(no=18, ms=75662, cat="牌名错判（倒置）",
 phen="倒置的9万被识别为「北风」；T18 在 75.079 新建时标签「北风」，76.045 才 tile_changed 为9万（conf 0.667，det=6万）。",
 pred="北风", tile="9万", player="对家", action="未知", coll="否", occ="否", rot="是", shake="否",
 source="corrections id=113（bbox 831.2,345.7,941.6,419.8）；dc8007 T18 9万 reappeared conf 0.667 det=6万", truth="人工确认（纠错库）",
 note="牌倒置约180°；检测标签=6万、分类=9万、曾用标签=北风，三方不一致。",
 slug="9wan_as_beifeng", spec=dict(t=75.662, rect=(831.2,345.7,941.6,419.8)))

add(no=19, ms=76429, cat="牌名错判（遮挡）+轨迹身份漂移",
 phen="被绿墙遮住下部的白板：T16 74.835 新建时标「4筒」，76.487 改「白板」(conf 0.738，det=1条)；另一份日志同位置 T25 由「西风」→「白板」(77.007)。人工在 76.429 纠正为白板/我。",
 pred="北风 / 4筒 / 西风", tile="白板", player="我", action="未知", coll="否", occ="是", rot="是", shake="否",
 source="corrections id=114（bbox 1185.3,413.2,1313.6,508.8）；cda17f T16 4筒→白板 76.487；dc8007 T25 西风→白板 77.007", truth="人工确认（纠错库）",
 note="同一张牌先后挂过 4筒/西风/北风/白板 四个标签，身份不稳定。",
 slug="baiban_identity_drift", spec=dict(t=76.429, rect=(1185.3,413.2,1313.6,508.8)))

add(no=20, ms=81230, cat="牌名错判",
 phen="桌面平躺的9万被识别为「1条」（conf 0.123，det=6条）。",
 pred="1条", tile="9万", player="对家", action="未知", coll="否", occ="否", rot="是", shake="否",
 source="corrections id=80（bbox 1098.4,333.2,1182.7,386.8）；dc8007 T22 1条 conf 0.123 det=6条 top3 1筒0.123/8条0.097", truth="人工确认（纠错库）",
 note="牌横放；分类 top1 1筒0.123，与检测标签6条、最终标签1条均不同。",
 slug="9wan_as_1tiao", spec=dict(t=81.23, rect=(1098.4,333.2,1182.7,386.8)))

add(no=21, ms=64500, cat="轨迹断裂重建",
 phen="64.500 一帧内 5 条已确认轨迹同时 removed 并新建 5 条（北风/西风/北风/3条等），track_id 全部重置；牌位未变。",
 pred="5条新轨迹", tile="未知", player="未知", action="未知", coll="否", occ="否", rot="未知", shake="否",
 source="cda17f t=64.483→64.5 移除 T5/T8/T9/T10/T13/T14 并新建 T19–T22；dc8007 64.5 同样 5 条移除/4 条新建", truth="日志+画面（无人工真值）",
 note="整批重建而非单张漏检；对“串牌”而言这是另一种失败：身份靠重建而非继承。",
 slug="track_reset", spec=dict(t=64.483, rect=(600,250,1400,520), overlay="cda17f"))

add(no=22, ms=70800, cat="轨迹断裂重建",
 phen="70.800 一帧内移除 8 条轨迹（T7,T9,T12–T17）并新建 5 条（T18–T23）；此前 70.457 也发生过 T12/T13 重建。",
 pred="新轨迹 T18–T23", tile="未知", player="未知", action="未知", coll="否", occ="否", rot="未知", shake="否",
 source="cda17f 70.457 & 70.800 transitions", truth="日志+画面（无人工真值）",
 note="与案例21同为整批重建；此时牌面标签仍含 北风/西风/发财/1条/2万。",
 slug="track_reset", spec=dict(t=70.683, rect=(600,250,1400,520), overlay="cda17f"))

add(no=23, ms=71607, cat="漏检",
 phen="画面中心至少 6 张牌可见（9万、北、西、发财、1条、右下西风），日志仅 3 个目标（T19 西风、T20 发财、T22 1条）；北、9万、右下西风漏检。",
 pred="3个目标（漏3张）", tile="未知", player="未知", action="未知", coll="未知", occ="是", rot="未知", shake="否",
 source="dc8007 t=71.607 n_targets=3 raw=18；帧 71.607", truth="日志+画面（无人工真值）",
 note="对家手臂横过牌区，9万与右下西风被绿墙遮住下半部；raw_dets 18 但仅 3 个进入追踪。",
 slug="missed_3_tiles", spec=dict(t=71.607, rect=(600,250,1400,520), overlay="dc8007"))

add(no=24, ms=74710, cat="轨迹串牌",
 phen="T9（北风，bbox [1004,369,1102,452]）在 74.710 跳到 [1196,403,1308,491] 的西风牌上（jump dist_tiles=2.05），同时 T8 被移除。",
 pred="T9 北风→西风牌位", tile="未知（该位置画面可见西风牌，未经人工确认）", player="未知", action="未知", coll="未知", occ="是", rot="未知", shake="否",
 source="dc8007 jump T9 74.710 dist_tiles=2.05；cda17f 74.710 jump T9 dist 2.05 且 removed T8", truth="日志+画面（无人工真值）",
 note="与案例17同一秒级窗口内的第二起跳跃；牌区正被手部整理，属“牌位轻微变化后串牌”。",
 slug="track_jump_2tiles", spec=dict(t=74.709, rect=(600,250,1400,520), overlay="dc8007"))

add(no=25, ms=76187, cat="误检（非牌物体）",
 phen="画面右缘人手拿着的青色牌盒被识别为「2条」（bbox [1815,275,1919,430]），76.487 被移除。",
 pred="2条", tile="无牌（牌盒）", player="不适用", action="不适用", coll="否", occ="是", rot="不适用", shake="否",
 source="cda17f T17 2条 76.187 new → 76.487 removed；dc8007 同位置 T17 北风/2条", truth="日志+画面（无人工真值）",
 note="牌盒被手举着且有运动模糊；位置在桌面外右缘。",
 slug="cardbox_as_2tiao", spec=dict(t=76.187, rect=(1650,220,1920,480), overlay="cda17f"))

add(no=26, ms=80451, cat="漏检",
 phen="画面中心可见约 9–10 张牌，日志该帧仅 4 个目标（T14/T15 白板、T16 红中、T17 北风）；同一时间戳另一行日志才有 8 个目标。",
 pred="4个目标（漏≥5张）", tile="未知", player="未知", action="未知", coll="未知", occ="否", rot="未知", shake="否",
 source="dc8007 t=80.451 两行 n=4 / n=8；帧 80.451", truth="日志+画面（无人工真值）",
 note="漏检集中在 1条/九万/五万等斜放牌；同秒两行差异说明采样或两趟日志不一致，需人工复核。",
 slug="missed_many", spec=dict(t=80.451, rect=(560,250,1400,520)))

add(no=90, ms=68481, cat="轨迹串牌+牌名错判（移动后）",
 phen="手推牌后，原在 [823,288,939,359] 的北风轨迹 T10 于 67.314 移到 [993,283,1075,364] 的牌位，68.481 仍在 [1007,334,1115,384] 上标「北风」并挂归属「对家」；69.268 tile_changed 北风→发财、归属改「我」。人工在 68.481 按「移动后纠正」改为发财/我。",
 pred="北风", tile="发财", player="我", action="未知（画面可见手推牌）", coll="是", occ="否", rot="是", shake="否",
 source="corrections id=121（移动后纠正，bbox 1007.4,334.1,1114.7,383.9）；04cc5d moving T10 67.314 prev[823.5,288.5,938.8,359.3]→[993.2,282.6,1075.3,363.5]，tile_changed 北风→发财 69.268", truth="人工确认（纠错库）",
 note="轨迹从北风牌位滑到相邻发财牌位并沿用旧标签，属“牌位轻微变化后串牌”；69.268 才改判。",
 slug="facai_track_swap_after_push", spec=dict(t=68.481, rect=(930,270,1180,430), mark=(1007.4,334.1,1114.7,383.9)))

add(no=91, ms=68481, cat="牌名错判（相邻牌位）",
 phen="同一推牌动作后，[830,363,950,466] 处的牌（真值北风）被新建轨迹 T11 标成「9万」(67.914)，69.268 才 tile_changed 9万→北风；人工 68.481 纠正为北风/对家。",
 pred="9万", tile="北风", player="对家", action="未知（画面可见手推牌）", coll="是", occ="否", rot="是", shake="否",
 source="corrections id=120（bbox 829.2,363.3,951.2,468.7）；04cc5d T11 new 67.914 9万[828,364,952,468] → tile_changed 9万→北风 69.268", truth="人工确认（纠错库）",
 note="与案例27同一推牌窗口：一张牌被标成北风、另一张被标成9万，两个标签错位互换。",
 slug="beifeng_as_9wan_swap", spec=dict(t=68.481, rect=(780,330,1000,500), mark=(829.2,363.3,951.2,468.7)))

add(no=92, ms=74960, cat="轨迹串牌",
 phen="T12（北风，bbox [742,353,855,417]）在 74.960 跨 2.6 张牌跳到 [1036,378,1150,426] 的牌位（jump dist_tiles=2.6），标签仍「北风」；同帧 T18 红中→6万，T11/T16/T17 被移除。",
 pred="T12 北风→右侧牌位", tile="未知", player="未知", action="未知", coll="是", occ="未知", rot="未知", shake="否",
 source="04cc5d jump T12 74.960 dist_tiles=2.6 prev[742.1,352.7,855.4,417.2]→[1036.4,378.4,1149.9,425.8]；coll=1", truth="日志+画面（无人工真值）",
 note="D 盘新日志里的第二处大跨度跳跃（前两处为 cda17f T8 2.9 张、dc8007 T9 2.05 张）；该牌位画面可见另一张北风，真值未经人工确认。",
 slug="track_jump_2p6", spec=dict(t=74.96, rect=(600,250,1400,520), overlay="04cc5d"))

def make_shot(r):
    sp = r["spec"]; t = sp["t"]; x0, y0, x1, y1 = sp["rect"]; pad = 55 if "overlay" not in sp and r["no"] not in (1,) else 0
    if r["ms"] == 43340: cx0, cy0, cx1, cy1 = x0, y0, x1, y1
    else: cx0, cy0, cx1, cy1 = max(0, x0-pad), max(0, y0-pad), min(1920, x1+pad), min(1080, y1+pad)
    img = grab(t)
    crop = img[int(cy0):int(cy1), int(cx0):int(cx1)].copy()
    # draw bbox
    if "mark" in sp:
        mx0, my0, mx1, my1 = sp["mark"]
        cv2.rectangle(crop, (int(mx0-cx0), int(my0-cy0)), (int(mx1-cx0), int(my1-cy0)), (0, 255, 255), 3)
    elif "overlay" not in sp and r["ms"] != 43340:
        cv2.rectangle(crop, (int(x0-cx0), int(y0-cy0)), (int(x1-cx0), int(y1-cy0)), (0, 255, 255), 3)
    W = 1200
    sc = W / crop.shape[1]
    crop = cv2.resize(crop, (W, int(crop.shape[0]*sc)))
    im = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    band = 86
    canvas = Image.new("RGB", (W, im.height + band), (18, 18, 18))
    canvas.paste(im, (0, 0))
    d = ImageDraw.Draw(canvas)
    d.text((10, im.height + 6), f"案例{r['no']} | t={r['ms']} ms | {r['cat']}", font=f_cap, fill=(255, 255, 255))
    d.text((10, im.height + 40), f"识别: {r['pred']}  →  真值: {r['tile']}  (玩家: {r['player']})  |  碰撞:{r['coll']} 遮挡:{r['occ']} 旋转:{r['rot']} 晃动:{r['shake']}", font=f_cap2, fill=(140, 255, 190))
    # overlay targets if requested
    if "overlay" in sp:
        rows = LOGROWS[sp["overlay"]]; row = min(rows, key=lambda x: abs(x["t"]-t))
        od = ImageDraw.Draw(canvas)
        for tg in row.get("targets", []):
            b = tg["bbox"]; bx = [(b[0]-cx0)*sc, (b[1]-cy0)*sc, (b[2]-cx0)*sc, (b[3]-cy0)*sc]
            col = (255, 220, 0) if tg.get("confirmed") else (0, 220, 255)
            od.rectangle(bx, outline=col, width=3)
            od.text((bx[0]+2, max(0, bx[1]-22)), f"T{tg['track_id']} {tg['tile']}", font=f_lab, fill=col)
        od.rectangle([0, 0, 430, 26], fill=(15, 15, 15))
        od.text((6, 2), f"log={sp['overlay']} t={row['t']:.3f}s 目标{len(row['targets'])} raw={len(row['raw_dets'])}", font=f_lab, fill=(255, 255, 120))
    canvas.save(os.path.join(SHOT, r["shot"]), quality=90)

R.sort(key=lambda r:(r["ms"], r["no"]))
for i,r in enumerate(R,1):
    r["no"]=i; r["shot"]=f"case{i:02d}_{r['ms']}ms_{r['slug']}.jpg"
for fn in os.listdir(SHOT):
    if fn.endswith(".jpg"): os.remove(os.path.join(SHOT, fn))
for r in R: make_shot(r)

cols = ["序号", "视频名", "时间戳_毫秒", "失败类别", "错误现象", "识别输出", "真实牌名", "真实玩家", "真实动作",
        "轻微碰撞", "遮挡", "旋转", "头部晃动", "证据来源", "真值可靠度", "截图文件", "备注"]
csvp = os.path.join(OUT, "识别失败片段记录.csv")
with open(csvp, "w", encoding="utf-8-sig", newline="") as fh:
    w = csv.writer(fh); w.writerow(cols)
    for r in R:
        w.writerow([r["no"], "麻将素材1.mp4", r["ms"], r["cat"], r["phen"], r["pred"], r["tile"], r["player"], r["action"],
                    r["coll"], r["occ"], r["rot"], r["shake"], r["source"], r["truth"], "screenshots/" + r["shot"], r["note"]])
print("rows", len(R), "csv", csvp)
import collections
print(collections.Counter(r["cat"].split("（")[0] for r in R))
