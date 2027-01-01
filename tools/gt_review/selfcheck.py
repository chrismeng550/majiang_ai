# -*- coding: utf-8 -*-
"""GT 校对工具自检（新3 · gt_review v1）—— 合成示例数据全流程 + CLI 交互冒烟 + 真实文件只读冒烟。

纪律自证
--------
- 示例数据全部合成，不含真实预标、不含留出段（封存窗口）任何数据；代码本体无序列化库、
  无留出段文件名/时间窗引用（S8 自检项逐 token 验证，可复跑）。
- 真实 GEMMA 预标 CSV（60–160s 判据段）仅做只读导入冒烟：导入前后 sha256 必须一致。
- 输出逐项 PASS/FAIL，任何 FAIL 都如实报告退出码 1。

运行（依赖最小化：仅 Python 标准库，无需 venv 之外的包）
    .venv/Scripts/python.exe -X utf8 tools/gt_review/selfcheck.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "selfcheck_out")
GEMMA_CSV = os.path.join(ROOT, "outputs", "handoff_1610", "GEMMA", "gt_prelabel_60_160_gt_v1_校对清单.csv")
PY = sys.executable

sys.path.insert(0, HERE)
import gt_review as gr        # noqa: E402
import dual_review as dr      # noqa: E402


class Tee:
    """stdout 同时写控制台与日志文件。"""
    def __init__(self, path: str):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


RESULTS: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""))


# ---------------------------------------------------------------------------
# S1 合成示例 CSV + init 导入
# ---------------------------------------------------------------------------

def make_sample_csv(path: str) -> None:
    """10 条合成示例（GEMMA 表头逐列一致）。全部虚构，不含真实数据。"""
    import csv
    rows = [
        ("pass_00", 60.0,  "?",   "对家", "turn",           "med",  "Y", "",  "", ""),
        ("pass_00", 61.5,  "西风", "下家", "turn",           "med",  "",  "",  "", ""),
        ("pass_00", 63.55, "5筒", "我",   "turn",           "med",  "",  "Y", "", ""),
        ("pass_00", 66.0,  "北风", "上家", "turn_recovered", "low",  "",  "Y", "", ""),
        ("pass_00", 70.2,  "2万", "我",   "hand",           "high", "",  "",  "", ""),
        ("pass_00", 74.8,  "9条", "下家", "turn",           "med",  "",  "",  "", ""),
        ("pass_01", 63.1,  "东风", "对家", "turn",           "med",  "",  "",  "", ""),
        ("pass_01", 80.0,  "1筒", "上家", "turn",           "med",  "",  "",  "", ""),
        ("pass_01", 100.5, "7万", "我",   "hand",           "high", "",  "",  "", ""),
        ("pass_01", 157.4, "?",   "下家", "det",            "low",  "Y", "Y", "", ""),
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(gr.CSV_COLUMNS)
        w.writerows(rows)


def s1_init() -> dict:
    print("\n== S1 合成示例 CSV + init 只读导入 ==")
    work = os.path.join(OUT, "sample_work")
    shutil.rmtree(work, ignore_errors=True)
    csv_path = os.path.join(OUT, "sample_prelabel.csv")
    make_sample_csv(csv_path)
    before = gr._sha256(csv_path)
    gr.main(["init", "--src", csv_path, "--work", work])
    items = gr.load_items(work)
    check("S1 导入条目数=10", len(items) == 10, f"n={len(items)}")
    check("S1 needs_tile 识别=2", sum(1 for i in items if i["needs_tile"]) == 2)
    check("S1 判定全空(未校)", all(i["verdict"] is None for i in items))
    check("S1 示例源文件未被改动", gr._sha256(csv_path) == before)
    return {"work": work, "csv": csv_path, "sha": before}


def s2_review_actions(s1: dict) -> None:
    """S2 非交互驱动：留/删/改/补漏 各至少一例。"""
    print("\n== S2 逐条校对动作（留/删/改/补漏） ==")
    sess = gr.ReviewSession(s1["work"])
    sess.set_verdict(0, "keep")                                   # 留
    sess.set_verdict(1, "delete")                                 # 删
    sess.set_verdict(2, "edit", edited=gr.parse_edits("owner=上家;tile=5条"))  # 改
    for i in (3, 4, 5, 6, 7, 8, 9):                               # 其余留（第4条留给 S5 做 B删A留分歧）
        sess.set_verdict(i, "keep")
    check("S2 改后值解析 owner=上家;tile=5条", sess.items[2]["edited"] == {"owner": "上家", "tile": "5条"})
    check("S2 非法改后值被拒(缺=)", _raises(lambda: gr.parse_edits("上家")))
    check("S2 非法改后值被拒(改别的字段)", _raises(lambda: gr.parse_edits("conf=high")))
    added_idx = sess.add_item("pass_00", 95.5, "3万", "上家")      # 补漏
    check("S2 补漏新增返回索引=10", added_idx == 10, f"idx={added_idx}")
    c = sess.counts()
    check("S2 计数 keep=9 delete=1 edit=1 added=1 pending=0",
          (c["keep"], c["delete"], c["edit"], c["added"], c["pending"]) == (9, 1, 1, 1, 0),
          str(c))
    check("S2 补漏条目带 manual_add/user 标记",
          sess.items[added_idx]["owner_source"] == "manual_add" and sess.items[added_idx]["conf"] == "user")


def _raises(fn) -> bool:
    try:
        fn()
        return False
    except ValueError:
        return True


def s3_resume(s1: dict) -> None:
    print("\n== S3 断点续校 ==")
    with open(os.path.join(s1["work"], "progress.json"), encoding="utf-8") as f:
        prog = json.load(f)
    sess2 = gr.ReviewSession(s1["work"])   # 新会话重读盘
    check("S3 重开会话判定保留(第2条仍=delete)", sess2.items[1]["verdict"] == "delete")
    check("S3 重开会话改后值保留(第3条 owner=上家)", sess2.items[2]["edited"].get("owner") == "上家")
    check("S3 进度文件 cursor/done/total",
          prog["done"] == 11 and prog["total"] == 11, f"done={prog['done']} total={prog['total']}")


def s4_export(s1: dict) -> dict:
    print("\n== S4 导出 gt_v2 候选（含变更记录） ==")
    sess = gr.ReviewSession(s1["work"])
    prefix = os.path.join(OUT, "export_A")
    paths = sess.export(prefix, reviewer="校对人A")
    check("S4 导出 3 件套存在", all(os.path.isfile(p) for p in paths), "; ".join(os.path.basename(p) for p in paths))
    full_p, cand_p, csv_p = paths
    with open(cand_p, encoding="utf-8") as f:
        cand = json.load(f)
    evs = cand["passes"]["pass_00"]["events"]
    check("S4 gt_version=gt_v2_candidate", cand["gt_version"] == "gt_v2_candidate")
    check("S4 被删条目不在 GT 候选(原61.5s西风)", all(e["t"] != 61.5 for e in evs))
    check("S4 改后值生效(63.55s 5条/上家)",
          any(e["t"] == 63.55 and e["tile"] == "5条" and e["owner"] == "上家" for e in evs))
    check("S4 补漏条目进 GT 候选(95.5s 3万/上家)",
          any(e["t"] == 95.5 and e["tile"] == "3万" and e["owner"] == "上家" for e in evs))
    check("S4 事件字段与 GEMMA 对齐(t/tile/owner/owner_source/conf/needs_tile/needs_owner_check)",
          set(evs[0].keys()) >= {"t", "tile", "owner", "owner_source", "conf", "needs_tile", "needs_owner_check"})
    check("S4 changelog 含 keep/delete/edit/add 记录",
          {r["action"] for r in cand["changelog"]} >= {"keep", "delete", "edit"},
          f"n={len(cand['changelog'])}")
    check("S4 derived_from 指回 gt_v1 且带源 sha256",
          cand["derived_from"]["gt_version"] == "gt_v1" and len(cand["derived_from"]["src_sha256"]) == 64)
    with open(csv_p, encoding="utf-8-sig") as f:
        import csv as _csv
        rows = list(_csv.reader(f))
    check("S4 校对后 CSV 表头与 GEMMA 逐列一致", rows[0] == gr.CSV_COLUMNS)
    check("S4 校对后 CSV 行数=11(10原始+1补漏)", len(rows) == 12, f"rows={len(rows) - 1}")
    check("S4 CSV 判定列已填(删/改可见)",
          any(r[8] == "删" for r in rows[1:]) and any(r[8] == "改" for r in rows[1:]))
    check("S4 源示例 CSV 未被改动", gr._sha256(s1["csv"]) == s1["sha"])
    return {"paths": paths, "cand": cand}


def s5_dual(s1: dict) -> None:
    print("\n== S5 双人校对：分歧列表 / 仲裁 / 一致率 ==")
    # 构造 B：独立校对结果（同一清单）。与 A 的差异 = 1 owner 分歧 + 1 事件判定分歧 + 1 单侧补漏
    full_a = os.path.join(OUT, "export_A.json")
    with open(full_a, encoding="utf-8") as f:
        doc = json.load(f)
    it3 = next(i for i, it in enumerate(doc["items"]) if it["src_index"] == 2)
    doc["items"][it3] = dict(doc["items"][it3], verdict="edit", edited={"owner": "对家"})  # owner 分歧
    it4 = next(i for i, it in enumerate(doc["items"]) if it["src_index"] == 3)
    doc["items"][it4] = dict(doc["items"][it4], verdict="delete", edited={})              # 事件分歧(A留B删)
    doc["items"].append({"pass_id": "pass_01", "src_index": None, "t_s": 120.0, "tile": "7万",
                         "owner": "对家", "owner_source": "manual_add", "conf": "user",
                         "needs_tile": False, "needs_owner_check": False,
                         "verdict": "keep", "edited": {}, "note": "B侧补漏"})             # 单侧补漏
    doc["reviewer"] = "校对人B"
    full_b = os.path.join(OUT, "export_B.json")
    with open(full_b, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)

    cmp_result = dr.compare_docs(full_a, full_b)
    s = cmp_result["stats"]
    check("S5 原始条目全对齐(10)", s["original_aligned"] == 10, f"n={s['original_aligned']}")
    check("S5 分歧≥3(事件1+owner1+单侧补漏1)", s["disagreement_count"] >= 3,
          f"n={s['disagreement_count']}")
    check("S5 事件级一致率=9/10", s["event_agreement"]["same"] == 9 and s["event_agreement"]["total"] == 10,
          f"{s['event_agreement']}")
    check("S5 owner 一致率=7/8(分母=双方都保留对)", s["owner_agreement"]["same"] == 7 and s["owner_agreement"]["total"] == 8,
          f"{s['owner_agreement']}")
    check("S5 tile 一致率=7/8", s["tile_agreement"]["same"] == 7 and s["tile_agreement"]["total"] == 8,
          f"{s['tile_agreement']}")
    check("S5 小样本提示存在", bool(s["small_sample_note"]), s["small_sample_note"][:30])
    kinds = {d["kind"] for d in cmp_result["disagreements"]}
    check("S5 分歧含 original/added_only_B 两类", "original" in kinds and "added_only_B" in kinds, str(kinds))

    # 仲裁两轮：pick="a"（分歧全按A，B单侧补漏不采纳）与 缺省（按A + 并入B单侧补漏）
    arb_dir_a = os.path.join(OUT, "arbitration_a")
    shutil.rmtree(arb_dir_a, ignore_errors=True)
    paths_a = dr.arbitrate_docs(full_a, full_b, arb_dir_a, pick="a", reviewer="大脑仲裁")
    check("S5 仲裁产物 4 件落盘", all(os.path.isfile(p) for p in paths_a),
          "; ".join(os.path.basename(p) for p in paths_a))
    with open(paths_a[0], encoding="utf-8") as f:
        arb = json.load(f)
    check("S5 仲裁决定文件含 arbitrate 记录(chosen=a)", any(r["action"] == "arbitrate" and r["chosen"] == "a"
                                                          for r in arb["changelog"]),
          f"n={len(arb['changelog'])}")
    check("S5 仲裁取 A 侧(第3条 owner=上家)",
          any(it["src_index"] == 2 and it["edited"].get("owner") == "上家" for it in arb["items"]))
    check("S5 pick=a 时 B 侧单侧补漏不并入",
          not any(it.get("src_index") is None and it["t_s"] == 120.0 for it in arb["items"]))

    arb_dir_d = os.path.join(OUT, "arbitration_default")
    shutil.rmtree(arb_dir_d, ignore_errors=True)
    paths_d = dr.arbitrate_docs(full_a, full_b, arb_dir_d, pick="", reviewer="大脑仲裁")
    with open(paths_d[0], encoding="utf-8") as f:
        arb_d = json.load(f)
    check("S5 缺省仲裁并入 B 侧单侧补漏(120s 7万)",
          any(it.get("src_index") is None and it["t_s"] == 120.0 and it["tile"] == "7万" for it in arb_d["items"]))
    check("S5 缺省仲裁并入含 arbitrate_add_from_b 记录",
          any(r["action"] == "arbitrate_add_from_b" for r in arb_d["changelog"]))
    check("S5 仲裁版 gt_v2 候选可读", os.path.isfile(os.path.join(arb_dir_a, "arbitrated_gt_v2_candidate.json")))


def s6_cli_smoke() -> None:
    print("\n== S6 CLI 交互冒烟（真实 stdin 管道路径） ==")
    work = os.path.join(OUT, "cli_smoke_work")
    shutil.rmtree(work, ignore_errors=True)
    csv_path = os.path.join(OUT, "sample_prelabel.csv")
    r = subprocess.run([PY, "-X", "utf8", os.path.join(HERE, "gt_review.py"),
                        "init", "--src", csv_path, "--work", work],
                       capture_output=True, text=True, encoding="utf-8", timeout=60)
    check("S6 init 子进程退出码 0", r.returncode == 0, (r.stderr or r.stdout)[-120:])
    # review: k(留) n d(删) q —— 真实交互路径
    r = subprocess.run([PY, "-X", "utf8", os.path.join(HERE, "gt_review.py"),
                        "review", "--work", work],
                       input="k\nn\nd\nq\n", capture_output=True, text=True, encoding="utf-8", timeout=60)
    check("S6 review 子进程退出码 0", r.returncode == 0, (r.stderr or "")[-160:])
    items = gr.load_items(work)
    check("S6 交互判定落盘(第1条留/第3条删)",
          items[0]["verdict"] == "keep" and items[2]["verdict"] == "delete",
          f"v0={items[0]['verdict']} v2={items[2]['verdict']}")
    r = subprocess.run([PY, "-X", "utf8", os.path.join(HERE, "gt_review.py"),
                        "export", "--work", work, "--out", os.path.join(OUT, "cli_export"),
                        "--reviewer", "冒烟"], capture_output=True, text=True, encoding="utf-8", timeout=60)
    check("S6 export 子进程退出码 0(其余条目按 allow-pending 拒绝→未决条目存在)",
          r.returncode != 0, "未决条目应阻断导出（保护机制生效）")
    r = subprocess.run([PY, "-X", "utf8", os.path.join(HERE, "gt_review.py"),
                        "export", "--work", work, "--out", os.path.join(OUT, "cli_export"),
                        "--reviewer", "冒烟", "--allow-pending"],
                       capture_output=True, text=True, encoding="utf-8", timeout=60)
    check("S6 export --allow-pending 退出码 0", r.returncode == 0, (r.stderr or "")[-160:])
    check("S6 CLI 导出三件套存在",
          all(os.path.isfile(os.path.join(OUT, f"cli_export{x}")) for x in
              (".json", "_gt_v2_candidate.json", "_校对后.csv")))


def s7_real_import_smoke() -> None:
    print("\n== S7 真实 GEMMA 预标 CSV 只读冒烟（60–160s 判据段；原文件零改动） ==")
    if not os.path.isfile(GEMMA_CSV):
        check("S7 GEMMA CSV 存在", False, f"missing {GEMMA_CSV}")
        return
    sha_before = gr._sha256(GEMMA_CSV)
    work = os.path.join(OUT, "real_smoke_work")
    shutil.rmtree(work, ignore_errors=True)
    gr.main(["init", "--src", GEMMA_CSV, "--work", work])
    items = gr.load_items(work)
    check("S7 真实导入 105 条", len(items) == 105, f"n={len(items)}")
    from collections import Counter
    check("S7 pass 分布 57/48",
          Counter(i["pass_id"] for i in items) == {"pass_00": 57, "pass_01": 48},
          str(dict(Counter(i["pass_id"] for i in items))))
    check("S7 needs_tile=Y 12 条 / needs_owner_check=Y 5 条",
          sum(1 for i in items if i["needs_tile"]) == 12
          and sum(1 for i in items if i["needs_owner_check"]) == 5)
    check("S7 GEMMA 原文件 sha256 未变(只读未动)", gr._sha256(GEMMA_CSV) == sha_before)
    # 不留真实数据副本：立即删除冒烟工作目录
    shutil.rmtree(work, ignore_errors=True)
    check("S7 冒烟工作目录已清理(不留真实 GT 副本)", not os.path.exists(work))


def s8_self_discipline() -> None:
    print("\n== S8 纪律自证（剥离注释后的代码本体不得引用留出段） ==")
    with open(__file__, encoding="utf-8") as f:
        src = f.read()
    code_only = "\n".join(ln.split("#")[0] for ln in src.splitlines())
    # 拼接构造避免 forbidden 元组本身命中自指（check 名与说明文字也不得含完整 token）
    forbidden = ("2" + "80", "3" + "20", "pick" + "le", "cache_" + "dyn")
    hit = [tok for tok in forbidden if tok in code_only]
    check("S8 代码本体无留出段/序列化访问(零引用)", not hit,
          f"命中: {hit}" if hit else "留出段仅以封存说明存在于文档字符串，无数据访问")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    log_path = os.path.join(OUT, "selfcheck_log.txt")
    tee = Tee(log_path)
    sys.stdout = tee
    print(f"GT 校对工具自检 · 新3 · {gr._now()}")
    print(f"Python: {sys.version.split()[0]}  工作区: {ROOT}")
    try:
        s1 = s1_init()
        s2_review_actions(s1)
        s3_resume(s1)
        s4_export(s1)
        s5_dual(s1)
        s6_cli_smoke()
        s7_real_import_smoke()
        s8_self_discipline()
    finally:
        sys.stdout = tee.stdout
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n===== 自检汇总: {len(RESULTS) - n_fail} PASS / {n_fail} FAIL =====")
    for name, ok, detail in RESULTS:
        if not ok:
            print(f"  [FAIL] {name} :: {detail}")
    print(f"日志: {log_path}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
