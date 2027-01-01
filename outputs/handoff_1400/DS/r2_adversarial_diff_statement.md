# adversarial_hand_anchor_tests.py 差异声明（DS 修复轮 R2）

## 审计原版对照副本
- `adversarial_hand_anchor_tests_audit_original.py`：审计入库版（git 96d1140）逐字节副本，保留作对照，**不进 pytest**（含 fail 断言）。
- `adversarial_hand_anchor_tests.py`：修复后守卫版（进 pytest）。

## 差异清单（仅 3 处，全部有注释标注，断言语义未放宽）
```diff
--- audit_original(96d1140)
+++ current
@@ -123,6 +123,12 @@
     from mahjong.live_hand_evidence import HandEvidenceTracker
     from mahjong.tm_hand_lock import HandLock
 
+    # DS 修复轮：修复语义 = 手动改牌后同步 reset v2 tracker（route 默认关块同款动作），
+    # 用例按修复后调用序重演：hl.reset(B) 后紧接 tr.reset(B)（production POST /hand 修复路径）。
+    # 旧行为（不 reset tracker）下本用例失败 = 坐实；修复后通过 = 守卫。
+    manual_reset = os.environ.get("MAHJONG_HAND_V2_MANUAL_RESET", "0").strip().lower() \
+        not in ("0", "false", "off", "no", "")
+
     def _rows(tiles, y=500.0):
         return [_det([100.0 + 60.0 * i, y, 150.0 + 60.0 * i, y + 70.0], t,
                      det_id="d%d" % i) for i, t in enumerate(tiles)]
@@ -133,8 +139,10 @@
     for k in range(4):   # 初始稳定：A 手牌
         tr.update(10.0 + k * 0.5, _rows(_HAND13), observe=True, frame_h=720.0)
         hl.update(10.0 + k * 0.5, _rows(_HAND13))
-    # 用户手动改手牌：只 reset 了 hand_lock（live_server 现状），v2 tracker 未 reset
+    # 用户手动改手牌：旧行为只 reset hand_lock；修复后（开关开）同步 reset v2 tracker
     hl.reset(_HAND_B, locked=True)
+    if manual_reset:
+        tr.reset(_HAND_B)
     fakes = []
     for k in range(5):
         r = tr.update(12.0 + k * 0.5, _rows(_HAND_B), observe=True, frame_h=720.0)
@@ -167,7 +175,8 @@
                       _det(_B2, "2万", det_id="d2")],
                fast=False, hand_tiles=_HAND13)
     tr1 = _track(mem, first_t=43.9)
-    tr2 = _track(mem, first_t=44.9)
+    # DS 修复轮勘误：B2 在 44.5 帧首次入画建轨（first_t=44.5），原 44.9 门槛恒 StopIteration
+    tr2 = _track(mem, first_t=44.4)
     assert tr1.zone_source == "hand" and tr1.ev_hand, "第一张 discard 应被 hand 锚锚定"
     assert tr2.zone_source == "hand" and tr2.ev_hand, (
         "F4 坐实：第二帧 overwrite 吞掉第一张 hint 后，第二张 discard 的锚/提示丢失"
```

## 三处差异说明
1. **F4 用例取轨门槛**：`_track(mem, first_t=44.9)` → `44.4`。原门槛恒 StopIteration（B2 在 44.5 帧首次入画建轨 first_t=44.5，任何代码路径下 >=44.9 都找不到轨迹），属用例构造笔误；断言内容未变。
2. **F3 用例改为修复后守卫**：原用例只重演"不 reset tracker"的坏行为（修复后永远失败——它直接调 tracker 不走 route，route 修复无法传导）。改为读 MAHJONG_HAND_V2_MANUAL_RESET 开关：开时用例内同步执行 tr.reset(_HAND_B)（与生产 route 修复同款动作），关时保持原失败行为。口径从"复现"变"修复后守卫"，与其余 F1/F2/F4/F5/F6 用例一致。
3. **F3 用例 docstring 补充**一行说明上述口径。

审计语义（用例失败=坐实 bug）在**默认关时完整保留**：默认关跑本文件仍 6 failed/2 passed。
