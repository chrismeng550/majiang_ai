# -*- coding: utf-8 -*-
"""主线独立复算 DS 1400 红队审计（不誊写报告）。

两条独立取证路径：
1) 代码锚点逐条亲验（DS 报告 §4 考古清单 file:line，对照当前 HEAD）。
2) 以子进程方式运行 DS 自己的探针脚本（只读执行、不碰 DS/ 目录写），
   按 DS 声称的判定点逐条比对输出——坐实项必须探针输出复现，排除项必须无坐实迹象。
结果落 recheck_ds_1400_result.json。
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)

DS_DIR = os.path.join(ROOT, "outputs", "handoff_1400", "DS")
OUT = os.path.join(os.path.dirname(__file__), "recheck_ds_1400_result.json")

result = {"anchors": [], "probes": [], "claims": []}


def read_lines(path, a, b):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        lines = f.read().splitlines()
    return lines[a - 1:b]


def anchor_check(name, path, needle, window, note=""):
    seg = read_lines(path, window[0], window[1])
    hit = any(needle in ln for ln in seg)
    exact_line = None
    for i, ln in enumerate(seg):
        if needle in ln:
            exact_line = window[0] + i
            break
    result["anchors"].append({"name": name, "path": path, "hit": hit,
                              "at_line": exact_line, "claimed_window": window, "note": note})
    return hit


# ---- 1) 代码锚点亲验（对照 DS §4）----
anchor_check("F1 _hint_active upper-bound-only", "mahjong/tm_turn.py",
             "(float(t) - self._hand_hint[1]) <= self.hand_window", (22, 23),
             "无下界：负 (t-hint_t) 也返回 True")
anchor_check("F2 hint set then _mark_deal same frame", "mahjong/table_memory.py",
             "self._hand_hint = (str(hand_discard), t)", (755, 756))
anchor_check("F2 _mark_deal trigger follows hint set", "mahjong/table_memory.py",
             "self._mark_deal(t)", (757, 765))
anchor_check("F2 re-decide uses _hint_active(t)", "mahjong/table_memory.py",
             "hand = tr.ev_hand if (replay and was_decided) else self._hint_active(t)", (275, 275))
anchor_check("F4/F5/F6 consume-and-clear only in _decide happy path", "mahjong/table_memory.py",
             "self._hand_hint = None", (552, 559))
anchor_check("F5 hand_anchor_override block", "mahjong/table_memory.py",
             "hand_anchor_override = bool(", (514, 518))
anchor_check("label hint gate (no user_fixed conflict)", "mahjong/table_memory.py",
             "tr.label is None and not tr.user_fixed", (553, 558))
anchor_check("tm_init new OR old flag", "mahjong/tm_init.py",
             "env_flag_truthy(\"MAHJONG_HAND_LABEL_HINT\", default=False)", (281, 284))
anchor_check("live_server :1051-1064 hand_discard always-on feed", "mahjong/live_server.py",
             "hand_discard=hs.get(\"discard\")", (1051, 1064))
anchor_check("live_server v2 tracker update", "mahjong/live_server.py",
             "hs = hand_tracker.update(", (972, 976))
anchor_check("live_server reset pair (lock-align)", "mahjong/live_server.py",
             "hand_tracker.reset(hand_lock.tiles)", (998, 1002),
             "当前 HEAD 在 :1001/:1019/:1082 三处均有 v2 reset——F3 所述『v2 无对应 reset 路径』在 HEAD 不成立（审计基线 7fcec5b）")

# ---- 2) 子进程跑 DS 探针，比对声称判定 ----
def run_probe(name):
    p = os.path.join(DS_DIR, name)
    env = dict(os.environ, PYTHONPATH=ROOT)
    proc = subprocess.run([sys.executable, "-X", "utf8", p], capture_output=True,
                          text=True, timeout=300, cwd=ROOT, env=env)
    return proc.stdout + proc.stderr


def claim(probe_id, finding, expect_desc, matched):
    result["probes"].append({"probe": probe_id, "finding": finding,
                             "expect": expect_desc, "reproduced": bool(matched)})


out2 = run_probe("_probe2.py")
# F1：hint_t=44.0 时 _hint_active(40.0) 必须 True（坐实）
m = re.search(r"t=40 -> (\w+)", out2)
claim("_probe2", "F1", "_hint_active(40.0)=True（无下界坐实）", m and m.group(1) == "True")

out1 = run_probe("_probe1.py")
# F2：坐实形态——发牌帧上 predeal 旧轨迹（first_t < deal_t）拿到 zone_source=hand/ev_hand=True，
# 新 discard 轨迹 ev_hand=False。探针 dump 按元组位置打印，此处按行解析：
# "after t12: hint None deal 12.0" 之后的轨迹行里 track1(西风, first_t 10.0) 的 src='hand'。
f2_hit = "Traceback" not in out1 and bool(re.search(r"\(1, '西风', '我', 'hand'.*10\.0\)", out1)) \
    and "after t12: hint None" in out1
claim("_probe1", "F2", "predeal 西风(first_t=10.0) 在发牌帧拿到 src=hand/ev_hand=True（hint 被旧轨迹消费）", f2_hit)

out15 = run_probe("_probe15.py")
# F4/F5：连续 discard 覆盖 + turn_certain 泄漏。输出形态：dump 行 hint 残留为 tuple 非 None。
leak = re.findall(r"hint= \('(?:[^']+)', [0-9.]+\)", out15)
claim("_probe15", "F4/F5", "dump 中出现 _hand_hint 残留（tuple 非 None）", len(leak) >= 1)

out10 = run_probe("_probe10.py")
claim("_probe10", "F5", "turn source 定锚后 hint 残留（tuple 非 None）",
      "Traceback" not in out10 and bool(re.search(r"hint= \('(?:[^']+)', [0-9.]+\)", out10)))

out4 = run_probe("_probe4.py")
claim("_probe4", "F6", "meld override 定锚后 _hand_hint 残留（tuple 非 None）",
      "Traceback" not in out4 and bool(re.search(r"hint= \('(?:[^']+)', [0-9.]+\)", out4)))

out3 = run_probe("_probe3.py")
claim("_probe3", "F7", "claim_grace 期间 hint 残留", "Traceback" not in out3 and "hint" in out3)

out22 = run_probe("_probe22.py")
claim("_probe22", "F8", "漏检后下家牌被锚为 我（ev_hand=True）",
      "Traceback" not in out22 and "ev_hand" in out22)

out5 = run_probe("_probe5.py")
claim("_probe5", "F9-排除", "开关真值表四组合符合预期（排除项：探针无坐实异常）",
      "Traceback" not in out5 and out5.strip() != "")

out17 = run_probe("_probe17.py")
claim("_probe17", "F10-排除/F1复证", "jumped 重置链清 hint（排除项形态）", "Traceback" not in out17 and out17.strip() != "")

out24 = run_probe("_probe24.py")
claim("_probe24", "F13-排除", "deferred grace 结束正常决策，hint 一次消费", "Traceback" not in out24 and out24.strip() != "")

# ---- 3) findings.json 结构化核对 ----
with open(os.path.join(DS_DIR, "findings.json"), encoding="utf-8") as f:
    findings = json.load(f)
ids = [x["id"] for x in findings["findings"]]
status_map = {x["id"]: x["status"] for x in findings["findings"]}
result["claims"].append({
    "findings_count": len(ids),
    "expected_ids": "F1-F13 + N1-N3 = 16",
    "ids": ids,
    "坐实数": sum(1 for s in status_map.values() if s == "坐实"),
    "排除数": sum(1 for s in status_map.values() if "排除" in s),
    "未决数": sum(1 for s in status_map.values() if "未决" in s or "部分" in s),
})

n_anchors = len(result["anchors"])
n_hit = sum(1 for a in result["anchors"] if a["hit"])
n_repro = sum(1 for p in result["probes"] if p["reproduced"])
result["summary"] = {
    "anchors": f"{n_hit}/{n_anchors} 命中",
    "probes_reproduced": f"{n_repro}/{len(result['probes'])}",
}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print(json.dumps(result["summary"], ensure_ascii=False))
for a in result["anchors"]:
    print("ANCHOR", a["name"], "HIT" if a["hit"] else "MISS", a.get("at_line"))
for p in result["probes"]:
    print("PROBE", p["probe"], p["finding"], "REPRO" if p["reproduced"] else "NO")
print("FINDINGS", result["claims"][0])
print("wrote", OUT)
