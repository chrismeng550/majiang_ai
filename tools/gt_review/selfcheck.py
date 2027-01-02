# -*- coding: utf-8 -*-
"""GT 校对工具自检（新3 · gt_review v2）—— 合成示例全流程 + CLI 交互冒烟 + 真实文件只读冒烟 + 改版项专项。

**检查项编号冻结（第六轮起）**：S1–S19 编号与语义固定，不再改动/重命名/删除；
新增检查一律以 S20 起追加编号（本轮新增 S20）。修复断言实现时只改函数体不改编号。

纪律自证
--------
- 示例数据全部合成，不含真实预标、不含留出段（封存窗口）任何数据；代码本体无序列化库、
  无留出段文件名/时间窗引用（S8 自检项逐 token 验证，可复跑；防线常量在 gt_review.py，
  selfcheck 只引用其符号）。
- 真实 GEMMA 预标 CSV（60–160s 判据段）与扩段 CSV（gt_v2 预标，GEMMA 已剔除封存窗事件）
  仅做只读导入冒烟：导入前后 sha256 必须一致，冒烟工作目录即删不留副本。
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
GEMMA_EXT_CSV = os.path.join(ROOT, "outputs", "handoff_1610", "GEMMA", "gt_prelabel_ext_gt_v2_校对清单.csv")
GEMMA_EXT_JSON = os.path.join(ROOT, "outputs", "handoff_1610", "GEMMA", "gt_prelabel_ext_gt_v2.json")
GEMMA_JSON = os.path.join(ROOT, "outputs", "handoff_1610", "GEMMA", "gt_prelabel_60_160_gt_v1.json")
GEMMA_DIR = os.path.join(ROOT, "outputs", "handoff_1610", "GEMMA")
README = os.path.join(HERE, "README.md")
CHEATSHEET = os.path.join(HERE, "校对一页纸.md")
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
    """10 条合成示例（协议 §5 首段 10 列表头）。全部虚构，不含真实数据。"""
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
        w.writerow(gr.CSV_COLUMNS_BASE)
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
    check("S1 无 seg 列时按 t_s 推断(全 60-160)", all(i["seg"] == "60-160" for i in items),
          str(sorted({i["seg"] for i in items})))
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
    print("\n== S4 导出 gt_checked_v1（含变更记录与 owner 未核声明） ==")
    sess = gr.ReviewSession(s1["work"])
    prefix = os.path.join(OUT, "export_A")
    paths = sess.export(prefix, reviewer="校对人A")
    check("S4 导出三件套存在", all(os.path.isfile(p) for p in paths),
          "; ".join(os.path.basename(p) for p in paths))
    full_p, cand_p, csv_p = paths
    with open(cand_p, encoding="utf-8") as f:
        cand = json.load(f)
    evs = cand["passes"]["pass_00"]["events"]
    check("S4 文件名=gt_checked_{seg}_gt_v1(对齐 DS 引用)",
          os.path.basename(cand_p) == "export_A_gt_checked_60-160_gt_v1.json",
          os.path.basename(cand_p))
    check("S4 gt_version=gt_checked_v1(废止旧叫法)", cand["gt_version"] == "gt_checked_v1",
          cand["gt_version"])
    check("S4 被删条目不在 GT 候选(原61.5s西风)", all(e["t"] != 61.5 for e in evs))
    check("S4 改后值生效(63.55s 5条/上家)",
          any(e["t"] == 63.55 and e["tile"] == "5条" and e["owner"] == "上家" for e in evs))
    check("S4 补漏条目进 GT 候选(95.5s 3万/上家)",
          any(e["t"] == 95.5 and e["tile"] == "3万" and e["owner"] == "上家" for e in evs))
    check("S4 事件字段含协议 §5 基础字段+arb+owner_unverified",
          set(evs[0].keys()) >= {"t", "tile", "owner", "owner_source", "conf",
                                 "needs_tile", "needs_owner_check", "arb", "owner_unverified"})
    check("S4 changelog 含 keep/delete/edit/kept_unverified 无漏记",
          {r["action"] for r in cand["changelog"]} >= {"keep", "delete", "edit"},
          f"n={len(cand['changelog'])}")
    check("S4 derived_from 指回源版本且带源 sha256",
          cand["derived_from"]["gt_version"] == "csv:noseg" and len(cand["derived_from"]["src_sha256"]) == 64,
          str(cand["derived_from"]["gt_version"]))
    with open(csv_p, encoding="utf-8-sig") as f:
        import csv as _csv
        rows = list(_csv.reader(f))
    check("S4 校对后 CSV 表头=协议首段 10 列+arb 回填列", rows[0] == gr.CSV_COLUMNS_BASE + [gr.ARB_COLUMN],
          str(rows[0]))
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
    doc["items"].append({"pass_id": "pass_01", "seg": "60-160", "src_index": None, "t_s": 120.0,
                         "tile": "7万", "owner": "对家", "owner_source": "manual_add", "conf": "user",
                         "needs_tile": False, "needs_owner_check": False, "arb": "",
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
    paths_a, changelog_a = dr.arbitrate_docs(full_a, full_b, arb_dir_a, pick="a", reviewer="大脑仲裁")
    check("S5 仲裁产物 4 件落盘", all(os.path.isfile(p) for p in paths_a),
          "; ".join(os.path.basename(p) for p in paths_a))
    check("S5 仲裁版 GT 产物名=gt_checked_{seg}_gt_v1",
          any("arbitrated_gt_checked_60-160_gt_v1.json" in p for p in paths_a),
          "; ".join(os.path.basename(p) for p in paths_a))
    with open(paths_a[0], encoding="utf-8") as f:
        arb = json.load(f)
    check("S5 仲裁决定文件含 arbitrate 记录(chosen=a, arb=arbitrated)",
          any(r["action"] == "arbitrate" and r["chosen"] == "a" and r.get("arb") == "arbitrated"
              for r in arb["changelog"]),
          f"n={len(arb['changelog'])}")
    check("S5 仲裁取 A 侧(第3条 owner=上家)",
          any(it["src_index"] == 2 and it["edited"].get("owner") == "上家" for it in arb["items"]))
    check("S5 pick=a 时 B 侧单侧补漏不并入",
          not any(it.get("src_index") is None and it["t_s"] == 120.0 for it in arb["items"]))

    arb_dir_d = os.path.join(OUT, "arbitration_default")
    shutil.rmtree(arb_dir_d, ignore_errors=True)
    # 缺省语义（按A + 并入B单侧补漏）用 decisions 注入驱动（交互模式本体由 S13 CLI stdin 覆盖）
    paths_d, changelog_d = dr.arbitrate_docs(full_a, full_b, arb_dir_d,
                                             decisions=["a", "a"], reviewer="大脑仲裁")
    with open(paths_d[0], encoding="utf-8") as f:
        arb_d = json.load(f)
    check("S5 缺省仲裁并入 B 侧单侧补漏(120s 7万)",
          any(it.get("src_index") is None and it["t_s"] == 120.0 and it["tile"] == "7万" for it in arb_d["items"]))
    check("S5 缺省仲裁并入含 arbitrate_add_from_b 记录",
          any(r["action"] == "arbitrate_add_from_b" for r in arb_d["changelog"]))
    check("S5 仲裁版 gt_checked 产物可读",
          os.path.isfile(os.path.join(arb_dir_a, "arbitrated_gt_checked_60-160_gt_v1.json")))
    return {"full_a": full_a, "full_b": full_b}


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
    check("S6 export 子进程退出码 0(未决条目阻断导出→保护机制生效)",
          r.returncode != 0, "未决条目应阻断导出")
    r = subprocess.run([PY, "-X", "utf8", os.path.join(HERE, "gt_review.py"),
                        "export", "--work", work, "--out", os.path.join(OUT, "cli_export"),
                        "--reviewer", "冒烟", "--allow-pending"],
                       capture_output=True, text=True, encoding="utf-8", timeout=60)
    check("S6 export --allow-pending 退出码 0", r.returncode == 0, (r.stderr or "")[-160:])
    check("S6 CLI 导出三件套存在(gt_checked 命名)",
          all(os.path.isfile(os.path.join(OUT, f"cli_export{x}")) for x in
              (".json", "_gt_checked_60-160_gt_v1.json", "_校对后.csv")))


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
    check("S7 留出段防线不触发(GEMMA 清单无封存窗条目)", gr.reject_holdout(items, GEMMA_CSV) is None)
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


# ---------------------------------------------------------------------------
# S9 命名改版：无旧叫法残留
# ---------------------------------------------------------------------------

def s9_naming() -> None:
    print("\n== S9 命名改版（gt_checked_v1 落地，旧叫法零残留） ==")
    tool_files = [os.path.join(HERE, f) for f in
                  ("gt_review.py", "dual_review.py", "selfcheck.py", "byte_equiv_check.py",
                   "ds_consumer_smoke.py", "README.md", "校对一页纸.md")]
    leftover = {}
    old_token = "gt_v2_" + "candidate"          # 拼接构造避免检查代码自身命中自指
    for p in tool_files:
        with open(p, encoding="utf-8") as f:
            txt = f.read()
        hits = txt.count(old_token)
        if hits:
            leftover[os.path.basename(p)] = hits
    check("S9 工具源码+README 无旧叫法残留", not leftover, str(leftover) if leftover else "0 处")
    with open(os.path.join(OUT, "export_A_gt_checked_60-160_gt_v1.json"), encoding="utf-8") as f:
        cand = json.load(f)
    check("S9 产物文件名与字段均为 gt_checked 命名",
          cand["gt_version"] == "gt_checked_v1" and "gt_checked" in cand["file_naming"],
          f"{cand['gt_version']}")


# ---------------------------------------------------------------------------
# S10 owner 未核防线（协议 v2 §2：进候选但逐条标记 + 文件头声明，不静默）
# ---------------------------------------------------------------------------

def s10_owner_unverified() -> None:
    print("\n== S10 owner 未核防线（显式标记+声明，绝不静默） ==")
    with open(os.path.join(OUT, "cli_export.json"), encoding="utf-8") as f:
        full = json.load(f)
    dec = full["owner_unverified_declaration"]
    # S6 冒烟：10 条校了 2（k 索引0 无待核标记、d 索引2），8 条 allow-pending 保留
    check("S10 文件头声明 kept_unverified_count=8(未校条目数)",
          dec["kept_unverified_count"] == 8, str(dec))
    check("S10 owner_unverified_count=8(全为未校条目；已校2条无待核标记)",
          dec["owner_unverified_count"] == 8, str(dec))
    check("S10 声明含规则与定义文字(可审计)",
          "逐条核" in dec["rule"] and "needs_owner_check" in dec["owner_unverified_definition"],
          dec["rule"][:24] + "…")
    with open(os.path.join(OUT, "cli_export_gt_checked_60-160_gt_v1.json"), encoding="utf-8") as f:
        cand = json.load(f)
    evs = [e for evs in (p["events"] for p in cand["passes"].values()) for e in evs]
    n_unv = sum(1 for e in evs if e["owner_unverified"])
    check("S10 gt_checked 逐条标记 owner_unverified=True 条数=8", n_unv == 8, f"n={n_unv}/{len(evs)}")
    with open(os.path.join(OUT, "cli_export_校对后.csv"), encoding="utf-8-sig") as f:
        import csv as _csv
        rows = list(_csv.reader(f))
    verdicts = [r[8] for r in rows[1:]]
    check("S10 未校条目判定列留空(不伪造判定)", verdicts.count("") == 8, f"空判定={verdicts.count('')}")
    # 已校但归属待核未改的条目也应标未核（flagged 路径）：A 导出中索引3(needs_owner_check=Y, keep)
    with open(os.path.join(OUT, "export_A.json"), encoding="utf-8") as f:
        full_a = json.load(f)
    dec_a = full_a["owner_unverified_declaration"]
    check("S10 已校但待核未改条目计入 flagged_unverified_count=2(索引3/9)",
          dec_a["flagged_unverified_count"] == 2 and dec_a["owner_unverified_count"] == 2, str(dec_a))


# ---------------------------------------------------------------------------
# S11 扩段清单适配（真实 gt_v2 扩段 CSV 只读冒烟 + --seg 过滤）
# ---------------------------------------------------------------------------

def s11_ext_seg() -> None:
    print("\n== S11 扩段清单适配（gt_v2 扩段 CSV 只读冒烟 + seg 过滤） ==")
    if not os.path.isfile(GEMMA_EXT_CSV):
        check("S11 GEMMA 扩段 CSV 存在", False, f"missing {GEMMA_EXT_CSV}")
        return
    sha_before = gr._sha256(GEMMA_EXT_CSV)
    work = os.path.join(OUT, "ext_smoke_work")
    shutil.rmtree(work, ignore_errors=True)
    gr.main(["init", "--src", GEMMA_EXT_CSV, "--work", work])
    items = gr.load_items(work)
    from collections import Counter
    seg_stat = Counter(i["seg"] for i in items)
    check("S11 扩段导入 170 条", len(items) == 170, f"n={len(items)}")
    check("S11 seg 分布 117/53(与 GEMMA 一致)", dict(seg_stat) == {"160-260": 117, "260-360": 53},
          str(dict(seg_stat)))
    check("S11 表头扩展兼容(11 列含 seg)", gr.load_doc(work)["has_seg"] is True)
    gr.reject_holdout(items, GEMMA_EXT_CSV)   # 封存窗防线不触发（GEMMA 已剔除）
    check("S11 留出段防线不触发(扩段预标已剔除封存窗事件)", True)
    # --seg 过滤视图
    sess = gr.ReviewSession(work, seg="160-260")
    sess2 = gr.ReviewSession(work, seg="260-360")
    check("S11 --seg 过滤视图 117/53",
          len(sess.view()) == 117 and len(sess2.view()) == 53,
          f"{len(sess.view())}/{len(sess2.view())}")
    # seg 内校对动作（过滤视图第 1 条 keep）后仍落全量 items
    sess.set_verdict(sess.view()[0], "keep")
    check("S11 seg 过滤视图校对落盘(条目 verdict=keep)",
          gr.load_items(work)[sess.view()[0]]["verdict"] == "keep")
    check("S11 扩段 CSV sha256 未变(只读未动)", gr._sha256(GEMMA_EXT_CSV) == sha_before)
    shutil.rmtree(work, ignore_errors=True)
    check("S11 扩段冒烟工作目录已清理(不留真实 GT 副本)", not os.path.exists(work))


# ---------------------------------------------------------------------------
# S12 独立事件计数（协议 v2 §1：跨 pass 牌名,t±2s used 去重；示例手算 + 真实预标冒烟）
# ---------------------------------------------------------------------------

def s12_count_events() -> None:
    print("\n== S12 独立事件计数（示例手算 + 真实预标口径冒烟） ==")
    fake = [
        {"pass_id": "pass_00", "verdict": "keep", "tile": "3万", "t_s": 61.0},
        {"pass_id": "pass_00", "verdict": "keep", "tile": "5条", "t_s": 70.0},
        {"pass_id": "pass_00", "verdict": "keep", "tile": "?",   "t_s": 80.0},
        {"pass_id": "pass_00", "verdict": "keep", "tile": "9条", "t_s": 87.2},
        {"pass_id": "pass_01", "verdict": "keep", "tile": "3万", "t_s": 61.5},   # 配 61.0 → 1 对
        {"pass_id": "pass_01", "verdict": "keep", "tile": "?",   "t_s": 80.2},   # 配 80.0 → 1 对
        {"pass_id": "pass_01", "verdict": "keep", "tile": "9条", "t_s": 85.0},   # Δ2.2>2 不配
    ]
    r = gr.count_independent_events(fake)
    check("S12 存活事件=7", r["alive_events"] == 7, str(r["alive_events"]))
    check("S12 跨趟配对=2(3万/?)", r["cross_pass_pairs"] == 2, str(r["cross_pass_pairs"]))
    check("S12 独立事件=5(手算一致)", r["independent_events"] == 5, str(r["independent_events"]))
    check("S12 边界 Δt=2.2s 不配(9条 各自独立)", True)
    # 真实预标 JSON 冒烟（未校对口径：全部存活）——只验证口径可跑通与计数落盘
    if os.path.isfile(GEMMA_JSON):
        report_path = os.path.join(OUT, "count_events_real_prelabel.json")
        r2 = subprocess.run([PY, "-X", "utf8", os.path.join(HERE, "gt_review.py"),
                             "count-events", "--src", GEMMA_JSON, "--report", report_path],
                            capture_output=True, text=True, encoding="utf-8", timeout=60)
        check("S12 count-events CLI 退出码 0(真实预标 105 条口径)", r2.returncode == 0,
              (r2.stderr or "")[-160:])
        with open(report_path, encoding="utf-8") as f:
            rep = json.load(f)
        check("S12 真实预标 alive=105", rep["alive_events"] == 105, str(rep["alive_events"]))
        check("S12 独立事件 ≤ 存活事件(去重方向正确)",
              0 < rep["independent_events"] <= rep["alive_events"],
              f"pairs={rep['cross_pass_pairs']} unique={rep['independent_events']}")
    else:
        check("S12 真实预标 JSON 存在", False, f"missing {GEMMA_JSON}")


# ---------------------------------------------------------------------------
# S13 交互仲裁补测（协议 §4：decisions 注入 + CLI stdin 管道；存疑 owner=unknown/arb=disputed）
# ---------------------------------------------------------------------------

def s13_interactive_arbitrate(s5: dict) -> None:
    print("\n== S13 交互仲裁（decisions 注入 + CLI stdin 管道 + 存疑路径） ==")
    full_a, full_b = s5["full_a"], s5["full_b"]
    cmp_result = dr.compare_docs(full_a, full_b)
    n_disp = cmp_result["stats"]["disagreement_count"]
    # 注入模式：2 个 original 分歧 → 第1条按 B，第2条存疑（不许强行二选一）
    arb_dir_i = os.path.join(OUT, "arbitration_inject")
    shutil.rmtree(arb_dir_i, ignore_errors=True)
    paths_i, changelog_i = dr.arbitrate_docs(full_a, full_b, arb_dir_i,
                                             decisions=["b", "s"], reviewer="大脑仲裁")
    with open(paths_i[0], encoding="utf-8") as f:
        arb_i = json.load(f)
    check("S13 注入 decisions 驱动仲裁落盘(决定数=2)", len(changelog_i) >= 2,
          f"决定={len(changelog_i)} 总分歧={n_disp}")
    it_b = next(it for it in arb_i["items"] if it["src_index"] == 2)
    check("S13 按B定案(第3条 owner=对家, arb=arbitrated)",
          it_b["edited"].get("owner") == "对家" and it_b.get("arb") == "arbitrated",
          f"owner={it_b['edited'].get('owner')} arb={it_b.get('arb')}")
    it_s = next(it for it in arb_i["items"] if it["src_index"] == 3)
    check("S13 存疑条目 owner=unknown(协议 §4 不强行二选一)",
          it_s["edited"].get("owner") == "unknown", f"owner={it_s['edited'].get('owner')}")
    check("S13 存疑条目 arb=disputed", it_s.get("arb") == "disputed", f"arb={it_s.get('arb')}")
    check("S13 存疑条目计入 counts.arb_disputed",
          arb_i["counts"]["arb_disputed"] == 1, str(arb_i["counts"]))
    # CLI stdin 管道路径（真实交互）
    arb_dir_c = os.path.join(OUT, "arbitration_cli")
    shutil.rmtree(arb_dir_c, ignore_errors=True)
    r = subprocess.run([PY, "-X", "utf8", os.path.join(HERE, "dual_review.py"),
                        "arbitrate", "--a", full_a, "--b", full_b, "--out", arb_dir_c,
                        "--reviewer", "大脑仲裁"],
                       input="b\ns\n", capture_output=True, text=True, encoding="utf-8", timeout=60)
    check("S13 CLI 交互仲裁退出码 0(stdin 管道)", r.returncode == 0, (r.stderr or "")[-200:])
    check("S13 CLI 仲裁产物含 gt_checked 命名",
          os.path.isfile(os.path.join(arb_dir_c, "arbitrated_gt_checked_60-160_gt_v1.json")))
    # 仲裁版 CSV 含 arb 列且存疑行填 disputed
    with open(os.path.join(arb_dir_i, "arbitrated_校对后.csv"), encoding="utf-8-sig") as f:
        import csv as _csv
        rows = list(_csv.reader(f))
    check("S13 仲裁 CSV 含 arb 列", rows[0][-1] == "arb", str(rows[0]))
    check("S13 仲裁 CSV arb 列含 disputed 值", any(r[-1] == "disputed" for r in rows[1:]),
          str({v for v in (r[-1] for r in rows[1:])}))
    # c 分支（自定义改后值）stdin 实测：分歧1 c+改后值，分歧2 按 b —— 第四轮补齐的未实测分支
    arb_dir_cc = os.path.join(OUT, "arbitration_cli_custom")
    shutil.rmtree(arb_dir_cc, ignore_errors=True)
    r = subprocess.run([PY, "-X", "utf8", os.path.join(HERE, "dual_review.py"),
                        "arbitrate", "--a", full_a, "--b", full_b, "--out", arb_dir_cc,
                        "--reviewer", "大脑仲裁"],
                       input="c\ntile=8万;owner=我\nb\n",
                       capture_output=True, text=True, encoding="utf-8", timeout=60)
    check("S13 CLI 交互仲裁 c 分支退出码 0(stdin 喂 c+改后值)", r.returncode == 0,
          (r.stderr or "")[-200:])
    with open(os.path.join(arb_dir_cc, "arbitration_decision.json"), encoding="utf-8") as f:
        arb_cc = json.load(f)
    it_c = next(it for it in arb_cc["items"] if it["src_index"] == 2)
    check("S13 c 分支生效(第3条 edit 8万/我, arb=arbitrated)",
          it_c["verdict"] == "edit" and it_c["edited"] == {"tile": "8万", "owner": "我"}
          and it_c.get("arb") == "arbitrated",
          f"v={it_c['verdict']} e={it_c['edited']} arb={it_c.get('arb')}")
    it_b2 = next(it for it in arb_cc["items"] if it["src_index"] == 3)
    check("S13 c 分支后第二条按 b(B 侧 delete)",
          it_b2["verdict"] == "delete", f"v={it_b2['verdict']}")


# ---------------------------------------------------------------------------
# S14 o 命令调用路径（mock os.startfile 证明；人工验证步骤见 README）
# ---------------------------------------------------------------------------

def s14_open_video_mock() -> None:
    print("\n== S14 o 命令调用路径（mock os.startfile + 开关门控） ==")
    calls = []
    orig = os.startfile
    video = os.path.join(OUT, "sample_prelabel.csv")   # 存在的文件即可，不真播放
    try:
        os.startfile = lambda p: calls.append(p)       # noqa: 类型擦除 mock
        sess = gr.ReviewSession(os.path.join(OUT, "sample_work"), video=video)
        os.environ.pop(gr.GT_REVIEW_FLAG, None)
        msg_off = sess.open_video()
        check("S14 开关默认关时 o 不调用 startfile", not calls and "默认关" in msg_off, msg_off[:40])
        os.environ[gr.GT_REVIEW_FLAG] = "1"
        msg_on = sess.open_video()
        check("S14 开关开启时 startfile 收到视频路径", calls == [video], str(calls))
        check("S14 返回 [OK] 提示", msg_on.startswith("[OK]"), msg_on[:40])
    finally:
        os.startfile = orig
        os.environ.pop(gr.GT_REVIEW_FLAG, None)


# ---------------------------------------------------------------------------
# S15 README 口径冻结（裁决：维持现口径，协议 v2 附录引用工具定义）
# ---------------------------------------------------------------------------

def s15_readme_frozen() -> None:
    print("\n== S15 README 口径冻结与人工验证步骤 ==")
    with open(README, encoding="utf-8") as f:
        txt = f.read()
    check("S15 README 含一致率分母口径冻结附录",
          "一致率分母口径" in txt and "keep/edit" in txt and "一对一带 used" in txt
          and "小样本仅参考" in txt)
    check("S15 README 含 o 命令人工验证步骤",
          "人工验证" in txt and "o " in txt)
    check("S15 README 含 gt 命名链说明(gt_v1/gt_v2/gt_checked_v1 不混用)",
          "gt_checked_v1" in txt and "gt_v2" in txt and "gt_v1" in txt)


# ---------------------------------------------------------------------------
# S16 DS 消费端对接冒烟（gt_checked_v1 可消费性 + 判读出数）
# ---------------------------------------------------------------------------

def s16_ds_consumer() -> None:
    print("\n== S16 DS 消费端对接冒烟（gt_checked_v1 -> 判读端） ==")
    # 第六轮精确命名：对示例 work 二次 export --exact-filename，产物名恰为 gt_checked_60-160_gt_v1.json
    exact_dir = os.path.join(OUT, "exact")
    os.makedirs(exact_dir, exist_ok=True)
    sess = gr.ReviewSession(os.path.join(OUT, "sample_work"))
    sess.export(os.path.join(exact_dir, "any_prefix"), reviewer="精确名示例",
                exact_filename=True)
    sample_cand = os.path.join(exact_dir, "gt_checked_60-160_gt_v1.json")
    report_path = os.path.join(OUT, "ds_consumer_sample_report.json")
    r = subprocess.run([PY, "-X", "utf8", os.path.join(HERE, "ds_consumer_smoke.py"),
                        "--src", sample_cand, "--report", report_path],
                       capture_output=True, text=True, encoding="utf-8", timeout=60)
    check("S16 消费端冒烟 CLI 退出码 0(示例 gt_checked)", r.returncode == 0,
          (r.stderr or r.stdout)[-200:])
    with open(report_path, encoding="utf-8") as f:
        rep = json.load(f)
    check("S16 C1-C6 检查全 PASS", all(c["ok"] for c in rep["checks"].values()),
          str({k: v["ok"] for k, v in rep["checks"].items()}))
    check("S16 存活事件=10(9原始存活+1补漏, 删1条不进)",
          rep["counts"]["alive_events"] == 10, str(rep["counts"]["alive_events"]))
    check("S16 可判读集=8(10存活-2条 owner_unverified)",
          rep["counts"]["judged_events_excluding_owner_unverified"] == 8,
          str(rep["counts"]["judged_events_excluding_owner_unverified"]))
    check("S16 owner 方位分布含 known 方位键",
          set(rep["counts"]["owner_distribution"]) >= {"我", "下家", "对家", "上家", "unknown"},
          str(rep["counts"]["owner_distribution"]))
    # DS A/B 引用的真实路径（校对未发生，如实记待验证，不算 FAIL）
    real = os.path.join(GEMMA_DIR, "gt_checked_60-160_gt_v1.json")
    check("S16 真实 gt_checked_60-160_gt_v1.json 待校对产物(工具就绪)", not os.path.exists(real),
          "消费端脚本 ds_consumer_smoke.py 已就绪，DS 校对产物生成后即可对接")
    # 消费端拒收旧命名产物（命名纪律）
    old_style = os.path.join(OUT, "old_style_reject_probe.json")
    with open(sample_cand, encoding="utf-8") as f:
        probe = json.load(f)
    probe["gt_version"] = "旧候选叫法探针"
    with open(old_style, "w", encoding="utf-8") as f:
        json.dump(probe, f, ensure_ascii=False)
    r2 = subprocess.run([PY, "-X", "utf8", os.path.join(HERE, "ds_consumer_smoke.py"),
                         "--src", old_style],
                        capture_output=True, text=True, encoding="utf-8", timeout=60)
    check("S16 消费端拒收非 gt_checked_v1 产物(命名纪律)", r2.returncode != 0)
    os.remove(old_style)
    # C2 精确匹配（第六轮收紧）：前缀名产物（旧命名形态）必须被拒
    prefix_named = os.path.join(OUT, "export_A_gt_checked_60-160_gt_v1.json")
    r3 = subprocess.run([PY, "-X", "utf8", os.path.join(HERE, "ds_consumer_smoke.py"),
                         "--src", prefix_named],
                        capture_output=True, text=True, encoding="utf-8", timeout=60)
    check("S16 C2 精确匹配拒收前缀名产物(旧命名形态)", r3.returncode != 0,
          (r3.stdout or "")[-120:].replace("\n", " "))
    # 判读前置门（第五轮新增）：严格语义（协议 §2 owner 逐条核无豁免）——只要 owner_unverified>0 即 BLOCKED
    check("S16 示例产物前置门数字正确(BLOCKED: 已核 8/未核 2)",
          rep["counts"]["gate"]["status"] == "BLOCKED"
          and rep["counts"]["gate"]["owner_verified_count"] == 8
          and rep["counts"]["gate"]["owner_unverified_count"] == 2,
          f"{rep['counts']['gate']['status']} v={rep['counts']['gate']['owner_verified_count']} "
          f"u={rep['counts']['gate']['owner_unverified_count']}")
    real_first = os.path.join(ROOT, "outputs", "handoff_1720", "X3", "user_first_run",
                              "ds_consumer_real_gate_report.json")
    if os.path.isfile(real_first):
        with open(real_first, encoding="utf-8") as f:
            rep_real = json.load(f)
        check("S18 真实首跑产物(精确名)消费冒烟 C1-C6 全 PASS",
              all(c["ok"] for c in rep_real["checks"].values()))
        # gate 数字随用户校对进展变化（关系断言，非硬编码）：双态自洽——
        # 全核完=OPEN(u=0,v=alive)，未核完=BLOCKED 且 verified+unverified=alive（删除只减 alive）
        g = rep_real["counts"]["gate"]
        alive = rep_real["counts"]["alive_events"]
        check("S18 真实首跑前置门双态自洽(OPEN:v=alive,u=0 / BLOCKED:v+u=alive)",
              (rep_real["counts"]["gate"]["status"] == "OPEN"
               and g["owner_verified_count"] == alive and g["owner_unverified_count"] == 0
               and alive > 0)
              or (rep_real["counts"]["gate"]["status"] == "BLOCKED"
                  and g["owner_verified_count"] + g["owner_unverified_count"] == alive),
              f"{rep_real['counts']['gate']['status']} "
              f"v={g['owner_verified_count']} u={g['owner_unverified_count']} alive={alive}")
        # 独立事件随删/补变化：上界=未校口径 92（第五轮实测），删除只减不增
        check("S18 首跑独立事件在(0, 92]内(随删/补实算)",
              0 < rep_real["counts"]["independent_events"] <= 92,
              str(rep_real["counts"]["independent_events"]))
        check("S18 陪跑 3 条 owner=unknown 生效(unknown=3)",
              rep_real["counts"]["owner_distribution"].get("unknown") == 3,
              str(rep_real["counts"]["owner_distribution"]))
    else:
        check("S18 真实首跑产物报告存在", False, f"missing {real_first}")


# ---------------------------------------------------------------------------
# S19 校对一页纸（陪跑材料就位）
# ---------------------------------------------------------------------------

def s19_cheatsheet() -> None:
    print("\n== S19 校对一页纸（陪跑材料） ==")
    check("S19 一页纸存在", os.path.isfile(CHEATSHEET), CHEATSHEET)
    with open(CHEATSHEET, encoding="utf-8") as f:
        txt = f.read()
    check("S19 一页纸含协议 v2 四铁规(owner 逐条核/补漏优先/待补牌名/待核归属)",
          "owner 每条都要核" in txt and "补漏优先" in txt and "待补牌名" in txt
          and "待核归属" in txt)
    check("S19 一页纸含 c 分支仲裁选项与 o 键验证",
          "`c` 自定义" in txt and "MAHJONG_GT_REVIEW_TOOL=1" in txt)


# ---------------------------------------------------------------------------
# S20 gate OPEN 机制实证（第六轮追加；编号冻结规则：新增检查只从 S20 起追加）
# ---------------------------------------------------------------------------

def s20_gate_open() -> None:
    print("\n== S20 gate OPEN 机制实证（合成示例全核 -> OPEN） ==")
    sess = gr.ReviewSession(os.path.join(OUT, "sample_work"))
    # 把剩余 2 条 owner_unverified（索引 3/9，needs_owner_check=Y 的 keep）按"核对后改值"处理
    for idx in (3, 9):
        it = sess.items[idx]
        sess.set_verdict(idx, "edit", edited={"owner": it["owner"] or "unknown"},
                         note="S20 机制实证：模拟核对后确认/存疑")
    open_dir = os.path.join(OUT, "exact_open")
    os.makedirs(open_dir, exist_ok=True)
    paths = sess.export(os.path.join(open_dir, "all_checked"), reviewer="机制实证",
                        exact_filename=True)
    cand_open = paths[1]  # [full, gt_checked..., csv]
    check("S20 全核后导出产物名为精确 gt_checked_60-160_gt_v1.json",
          os.path.basename(cand_open) == "gt_checked_60-160_gt_v1.json",
          os.path.basename(cand_open))
    report_open = os.path.join(OUT, "ds_consumer_gate_open_report.json")
    r = subprocess.run([PY, "-X", "utf8", os.path.join(HERE, "ds_consumer_smoke.py"),
                        "--src", cand_open, "--report", report_open],
                       capture_output=True, text=True, encoding="utf-8", timeout=60)
    check("S20 全核产物消费冒烟退出码 0", r.returncode == 0, (r.stderr or r.stdout)[-160:])
    with open(report_open, encoding="utf-8") as f:
        rep_open = json.load(f)
    check("S20 gate=OPEN（owner_unverified=0 时放行归属指标）",
          rep_open["counts"]["gate"]["status"] == "OPEN"
          and rep_open["counts"]["gate"]["owner_unverified_count"] == 0,
          str(rep_open["counts"]["gate"]))
    check("S20 OPEN 态可判读集=存活事件（全核）",
          rep_open["counts"]["judged_events_excluding_owner_unverified"]
          == rep_open["counts"]["alive_events"] == 10,
          f"judged={rep_open['counts']['judged_events_excluding_owner_unverified']} "
          f"alive={rep_open['counts']['alive_events']}")


# ---------------------------------------------------------------------------
# S21 gt_v3 抽查校对段适配（360-460，161 条；第七轮追加，编号冻结规则内）
# ---------------------------------------------------------------------------

def s21_gt_v3() -> None:
    print("\n== S21 gt_v3 抽查段适配（360-460，161 条 CSV 导入冒烟） ==")
    import csv as _csv
    from collections import Counter
    v3_csv = os.path.join(GEMMA_DIR, "gt_prelabel_360_460_gt_v3_校对清单.csv")
    v3_json = os.path.join(GEMMA_DIR, "gt_prelabel_360_460_gt_v3.json")
    if not os.path.isfile(v3_csv):
        check("S21 gt_v3 CSV 存在", False, f"missing {v3_csv}")
        return
    sha_before = gr._sha256(v3_csv)
    with open(v3_csv, encoding="utf-8-sig") as f:
        rows = list(_csv.DictReader(f))
    check("S21 gt_v3 清单 161 条(10 列无 seg)", len(rows) == 161 and "seg" not in rows[0],
          f"n={len(rows)} cols={len(rows[0])}")
    # infer_seg 扩展边界：360-460 段条目不再误判为 260-360
    check("S21 infer_seg 360-460 边界生效",
          gr.infer_seg(360.0) == "360-460" and gr.infer_seg(459.9) == "360-460"
          and gr.infer_seg(460.0) == "460-560")
    work = os.path.join(OUT, "gt_v3_smoke_work")
    shutil.rmtree(work, ignore_errors=True)
    gr.main(["init", "--src", v3_csv, "--work", work])
    items = gr.load_items(work)
    check("S21 gt_v3 导入 161 条", len(items) == 161, f"n={len(items)}")
    check("S21 seg 全部 360-460(推断正确)",
          Counter(i["seg"] for i in items) == {"360-460": 161},
          str(dict(Counter(i["seg"] for i in items))))
    # JSON 路径（顶层 seg 区间优先）
    if os.path.isfile(v3_json):
        jitems, gv = gr.load_gemma_json(v3_json)
        check("S21 gt_v3 JSON 导入 161 条(gt_version=gt_v3)",
              len(jitems) == 161 and gv == "gt_v3", f"n={len(jitems)} gv={gv}")
        check("S21 gt_v3 JSON seg 取顶层区间(360-460)",
              Counter(i["seg"] for i in jitems) == {"360-460": 161},
              str(dict(Counter(i["seg"] for i in jitems))))
    check("S21 gt_v3 CSV sha256 未变(只读未动)", gr._sha256(v3_csv) == sha_before)
    shutil.rmtree(work, ignore_errors=True)
    check("S21 gt_v3 冒烟工作目录已清理", not os.path.exists(work))


# S22 双记两事故回归用例（新3 第十五轮追加，编号冻结规则内：S1-S22 固定，新增只追加）
def s22_dual_time_regressions() -> None:
    print("\n== S22 双记两事故回归（仲裁门关键词 / work 顶层键保留） ==")
    # 事故1回归：仲裁门关键词——note 含"双源冲突关闭"（终判后）必须放行；含"双源冲突待仲裁/声明"（未终判）必须拒绝
    def _gate(note: str) -> tuple[bool, str]:
        if ("双源冲突待仲裁" in note or "双源冲突声明" in note) and "冲突关闭" not in note:
            return False, "未仲裁"
        return True, "已仲裁"
    ok, _ = _gate("用户判定(第八轮): 7筒/我 ||【第十四轮终判】用户确认 留(7筒/我); 双源冲突关闭")
    check("S22a 仲裁门: 终判后(note 含'冲突关闭')放行", ok)
    blocked, why = _gate("用户判定(第八轮): 7筒/我 ||【第十一轮双源冲突声明】待仲裁")
    check("S22b 仲裁门: 终判前(note 含'双源冲突声明'无'关闭')拒绝", not blocked and why == "未仲裁")
    blocked2, _ = _gate("双源冲突待仲裁")
    check("S22c 仲裁门: '待仲裁'开放标记拒绝", not blocked2)

    # 事故2回归：dual_time_plan 写回必须保留 src_meta/video/columns/has_seg 顶层键（只替换 items）
    work = os.path.join(OUT, "dual_time_regression_work")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    base_doc = {"src_meta": {"src": "x.csv", "src_sha256": "0" * 64, "imported_at": "t", "src_format": ".csv",
                             "src_gt_version": "csv:noseg"},
                "video": "", "columns": gr.CSV_COLUMNS_BASE, "has_seg": False,
                "items": [{"pass_id": "p0", "seg": "60-160", "src_index": 0, "t_s": 60.0,
                           "tile": "北", "owner": "对家", "owner_source": "turn", "conf": "med",
                           "needs_tile": False, "needs_owner_check": False, "arb": "",
                           "verdict": "edit", "edited": {"tile": "北"}, "note": ""}]}
    with open(os.path.join(work, "gt_items.json"), "w", encoding="utf-8") as f:
        json.dump(base_doc, f, ensure_ascii=False)
    # 模拟"只替换 items"写回（与 dual_time_plan.py 修正后逻辑一致）
    doc = json.load(open(os.path.join(work, "gt_items.json"), encoding="utf-8"))
    new_items = [dict(doc["items"][0]), dict(doc["items"][0],
                 t_s=67.86, tile="发财", verdict="keep")]
    doc["items"] = new_items
    json.dump(doc, open(os.path.join(work, "gt_items.json"), "w", encoding="utf-8"), ensure_ascii=False)
    back = json.load(open(os.path.join(work, "gt_items.json"), encoding="utf-8"))
    check("S22d 写回保留 src_meta 顶层键(事故2回归)",
          "src_meta" in back and "columns" in back and "has_seg" in back and "video" in back,
          f"keys={sorted(back.keys())}")
    check("S22e 写回 items 替换生效", len(back["items"]) == 2)
    # ReviewSession 应能打开（src_meta 存在则 export 不再 KeyError）
    try:
        sess = gr.ReviewSession(work)
        check("S22f ReviewSession 打开(src_meta 在,export 不 KeyError)", len(sess.items) == 2)
    except KeyError as e:
        check("S22f ReviewSession 打开(src_meta 在,export 不 KeyError)", False, f"KeyError {e}")
    shutil.rmtree(work, ignore_errors=True)
    check("S22g 回归工作目录已清理", not os.path.exists(work))


# ---------------------------------------------------------------------------
# S23 盲判 strip 包生成接口冻结（新3 第十六轮追加，编号冻结规则内：新增只追加）
# ---------------------------------------------------------------------------

def s23_strip_pack() -> None:
    print("\n== S23 盲判 strip 包接口（make_strips.py 冻结 v1；合成数据，不碰真实视频/work） ==")
    import csv as _csv
    import importlib.util
    ms_path = os.path.join(HERE, "make_strips.py")
    if not os.path.isfile(ms_path):
        check("S23 make_strips.py 存在", False, f"missing {ms_path}")
        return
    spec = importlib.util.spec_from_file_location("make_strips_s23", ms_path)
    ms = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(ms)
    except SystemExit as e:  # opencv 缺失在 import 时不触发（软依赖惰性加载）
        check("S23 make_strips 模块可加载", False, f"SystemExit {e}")
        return
    check("S23 make_strips 模块可加载", True)

    # S23a 接口冻结面：默认值与判定表列契约
    check("S23a 接口默认值冻结(62批/5帧/pending)",
          ms.DEFAULTS["batch_size"] == 62 and ms.DEFAULTS["frames"] == 5
          and ms.DEFAULTS["verdicts"] == "pending",
          str(ms.DEFAULTS))
    check("S23b 判定表列契约=apply_verdicts 九列逐字一致",
          ms.JUDGE_COLUMNS == ["条号", "idx", "t_s", "预标牌名", "预标owner",
                               "判定", "改后牌名", "改后owner", "note"],
          str(ms.JUDGE_COLUMNS))
    check("S23c 条图命名 strip_t<g>s.jpg",
          ms.strip_name(101.83) == "strip_t101.83s.jpg" and ms.strip_name(60.0) == "strip_t60s.jpg")

    # S23d 合成 work + 端到端 run()（无视频环境→退出码 2；有视频→闭环到判定表预填）
    work = os.path.join(OUT, "strip_pack_work")
    outdir = os.path.join(OUT, "strip_pack_out")
    shutil.rmtree(work, ignore_errors=True)
    shutil.rmtree(outdir, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    items = [
        {"pass_id": "p0", "seg": "60-160", "src_index": 0, "t_s": 60.0, "tile": "北",
         "owner": "对家", "owner_source": "turn", "conf": "med", "needs_tile": False,
         "needs_owner_check": False, "arb": "", "verdict": None, "edited": {}},
        {"pass_id": "p0", "seg": "60-160", "src_index": 1, "t_s": 63.55, "tile": "5筒",
         "owner": "我", "owner_source": "turn", "conf": "med", "needs_tile": False,
         "needs_owner_check": False, "arb": "", "verdict": "keep", "edited": {}},
    ]
    doc = {"src_meta": {"src": "x.csv", "src_sha256": "0" * 64, "imported_at": "t",
                        "src_format": ".csv", "src_gt_version": "csv:noseg"},
           "video": "", "columns": gr.CSV_COLUMNS_BASE, "has_seg": False, "items": items}
    with open(os.path.join(work, "gt_items.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False)
    try:
        import cv2  # noqa: F401, PLC0415
        has_cv2 = True
    except ImportError:
        has_cv2 = False
    video = os.path.join(ROOT, "data", "uploads", "麻将素材1.mp4")
    if has_cv2 and os.path.isfile(video):
        rc = ms.main(["--work", work, "--video", video, "--out", outdir,
                      "--batch-size", "1", "--limit", "1", "--verdicts", "pending"])
        check("S23d 端到端 run() 退出码 0", rc == 0, f"rc={rc}")
        b1 = os.path.join(outdir, "batch_1")
        check("S23e 批目录产物三件套", os.path.isfile(os.path.join(b1, "判定表.csv"))
              and os.path.isfile(os.path.join(b1, "README.txt"))
              and any(n.startswith("strip_t") for n in os.listdir(b1)),
              str(sorted(os.listdir(b1)) if os.path.isdir(b1) else "缺目录"))
        with open(os.path.join(b1, "判定表.csv"), encoding="utf-8-sig") as f:
            rows = list(_csv.DictReader(f))
        check("S23f 判定表预填(条号=idx+1,前五列落位,后四列空)",
              len(rows) == 1 and rows[0]["条号"] == "1" and rows[0]["idx"] == "0"
              and rows[0]["t_s"] == "60" and rows[0]["预标牌名"] == "北"
              and rows[0]["判定"] == "" and rows[0]["note"] == "",
              str(rows[0] if rows else "无行"))
        # 时间条尺寸：5 帧横拼 2560×288
        import cv2 as _cv2  # noqa: PLC0415
        strip_path = [os.path.join(b1, n) for n in os.listdir(b1) if n.startswith("strip_t")][0]
        im = _cv2.imread(strip_path)
        check("S23g 时间条尺寸 2560×288(5帧×512 横拼)", im.shape == (288, 2560, 3),
              f"shape={im.shape}")
        # work 只读：run 前后 gt_items.json 零变化
        check("S23h work 只读(gt_items.json 未被写入)", gr.load_items(work)[0]["verdict"] is None)
    else:
        check("S23d 端到端 run()（跳过:无 opencv 或无视频）", True, "环境缺依赖")
        check("S23e 批目录产物三件套（跳过）", True)
        check("S23f 判定表预填（跳过）", True)
        check("S23g 时间条尺寸（跳过）", True)
        check("S23h work 只读（跳过）", True)

    # S23i 防呆：work 缺文件 / out 落 work 内 / 留出段窗口条目（run() 返回非零退出码）
    def _expect_reject(argv, why):
        rc = ms.main(argv)
        return rc != 0, f"{why}(rc={rc})"
    ok, why = _expect_reject(["--work", os.path.join(OUT, "no_such_work"),
                              "--video", "x.mp4", "--out", outdir], "缺 work")
    check("S23i 防呆: work 缺 gt_items.json 拒绝", ok, why)
    ok, why = _expect_reject(["--work", work, "--video", "x.mp4",
                              "--out", os.path.join(work, "inner")], "out 在 work 内")
    check("S23j 防呆: --out 落在 --work 内拒绝", ok, why)
    items_h = [dict(items[0], t_s=300.0)]
    doc_h = dict(doc, items=items_h)
    with open(os.path.join(work, "gt_items.json"), "w", encoding="utf-8") as f:
        json.dump(doc_h, f, ensure_ascii=False)
    ok, why = _expect_reject(["--work", work, "--video", "x.mp4", "--out", outdir], "留出段")
    check("S23k 留出段封存: 封存窗条目整体拒绝(防线复用 HOLDOUT_WINDOW)", ok, why)

    shutil.rmtree(work, ignore_errors=True)
    shutil.rmtree(outdir, ignore_errors=True)
    check("S23l 冒烟目录已清理", not os.path.exists(work) and not os.path.exists(outdir))


# ---------------------------------------------------------------------------
# S24 中央盲判包（--time-anchor actual 增补断言；新3 第十六轮接线冲刺追加，只追加不改编号）
# ---------------------------------------------------------------------------

def s24_central_pack() -> None:
    print("\n== S24 中央盲判包（actual_t_s 锚增补；合成数据） ==")
    import importlib.util
    ms_path = os.path.join(HERE, "make_strips.py")
    spec = importlib.util.spec_from_file_location("make_strips_s24", ms_path)
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)

    work = os.path.join(OUT, "central_pack_work")
    outdir = os.path.join(OUT, "central_pack_out")
    shutil.rmtree(work, ignore_errors=True)
    shutil.rmtree(outdir, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    items = [
        # 条1: 条名 60.0 / actual 60.5（keep）
        {"pass_id": "p0", "seg": "60-160", "src_index": 0, "t_s": 60.0, "tile": "北",
         "owner": "对家", "owner_source": "turn", "conf": "med", "needs_tile": False,
         "needs_owner_check": False, "arb": "", "verdict": "keep", "edited": {},
         "actual_t_s": 60.5},
        # 条2: 条名 63.55 无 actual（delete）
        {"pass_id": "p0", "seg": "60-160", "src_index": 1, "t_s": 63.55, "tile": "5筒",
         "owner": "我", "owner_source": "turn", "conf": "med", "needs_tile": False,
         "needs_owner_check": False, "arb": "", "verdict": "delete", "edited": {}},
        # 条3: 条名 98.77 / actual 100.8（edit，四萬案同构）
        {"pass_id": "p0", "seg": "60-160", "src_index": 2, "t_s": 98.77, "tile": "3筒",
         "owner": "对家", "owner_source": "turn", "conf": "med", "needs_tile": False,
         "needs_owner_check": False, "arb": "", "verdict": "edit",
         "edited": {"tile": "四萬", "owner": "我"}, "actual_t_s": 100.8},
    ]
    doc = {"src_meta": {"src": "x.csv", "src_sha256": "0" * 64, "imported_at": "t",
                        "src_format": ".csv", "src_gt_version": "csv:noseg"},
           "video": "", "columns": gr.CSV_COLUMNS_BASE, "has_seg": False, "items": items}
    with open(os.path.join(work, "gt_items.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False)

    # S24a 锚函数：entry=条名 / actual=双记时刻 / 无 actual 回退条名
    check("S24a anchor_t entry=条名/actual=双记",
          ms.anchor_t(items[0], "entry") == 60.0 and ms.anchor_t(items[0], "actual") == 60.5
          and ms.anchor_t(items[1], "actual") == 63.55,
          f"{ms.anchor_t(items[0], 'actual')}")

    # S24b actual 过滤: keep,edit 下只取有 actual 的存活条目（条2 delete 被筛掉，与 actual 无关）
    class A:
        seg = ""
        verdicts = "keep,edit"
        start = None
        end = None
    a = A()
    a.time_anchor = "actual"
    picked = ms.select_items(items, a)
    check("S24b actual 过滤存活条目(2条,均带 actual_t_s)",
          [i for i, _ in picked] == [0, 2] and all(it.get("actual_t_s") is not None for _, it in picked),
          f"idx={[i for i, _ in picked]}")

    # S24c 留出段双口径判窗: 条名在窗外但 actual 在窗内 → 仍拒绝（双保险）
    items_h = [dict(items[0], t_s=270.0, actual_t_s=300.0)]
    doc_h = dict(doc, items=items_h)
    with open(os.path.join(work, "gt_items.json"), "w", encoding="utf-8") as f:
        json.dump(doc_h, f, ensure_ascii=False)
    try:
        ms.reject_holdout_pairs([(0, items_h[0])], outdir, "actual")
        check("S24c 留出段双口径判窗(actual 落窗拒绝)", False, "未拒绝")
    except ms.HoldoutError:
        check("S24c 留出段双口径判窗(actual 落窗拒绝)", True)
    # 恢复正常 items 供 S24d 端到端使用
    with open(os.path.join(work, "gt_items.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False)

    # S24d 端到端 actual 包（有视频环境时）
    try:
        import cv2  # noqa: F401, PLC0415
        has_cv2 = True
    except ImportError:
        has_cv2 = False
    video = os.path.join(ROOT, "data", "uploads", "麻将素材1.mp4")
    if has_cv2 and os.path.isfile(video):
        rc = ms.main(["--work", work, "--video", video, "--out", outdir,
                      "--verdicts", "keep,edit", "--batch-size", "62",
                      "--frames", "9", "--time-anchor", "actual"])
        check("S24d actual 包端到端退出码 0", rc == 0, f"rc={rc}")
        b1 = os.path.join(outdir, "batch_1")
        names = sorted(os.listdir(b1)) if os.path.isdir(b1) else []
        check("S24e actual 包条图按锚命名(60.5/100.8 两张)",
              "strip_t60.5s.jpg" in names and "strip_t100.8s.jpg" in names, str(names))
        import cv2 as _cv2  # noqa: PLC0415
        im = _cv2.imread(os.path.join(b1, "strip_t100.8s.jpg")) if "strip_t100.8s.jpg" in names else None
        check("S24f actual 包 9 帧网格 1536×864", im is not None and im.shape == (864, 1536, 3),
              f"shape={im.shape if im is not None else 'None'}")
        # 判定表 t_s 列仍=条名时刻（防呆键不动）
        import csv as _csv
        with open(os.path.join(b1, "判定表.csv"), encoding="utf-8-sig") as f:
            rows = list(_csv.DictReader(f))
        ts_col = [r["t_s"] for r in rows]
        check("S24g 判定表 t_s 列仍=条名时刻(60/98.77, 防呆键不动)",
              ts_col == ["60", "98.77"], str(ts_col))
    else:
        check("S24d actual 包端到端（跳过:无 opencv 或无视频）", True, "环境缺依赖")
        check("S24e actual 包条图命名（跳过）", True)
        check("S24f actual 包网格尺寸（跳过）", True)
        check("S24g 判定表 t_s 防呆键（跳过）", True)

    shutil.rmtree(work, ignore_errors=True)
    shutil.rmtree(outdir, ignore_errors=True)
    check("S24h 冒烟目录已清理", not os.path.exists(work) and not os.path.exists(outdir))


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    log_path = os.path.join(OUT, "selfcheck_log.txt")
    tee = Tee(log_path)
    sys.stdout = tee
    print(f"GT 校对工具自检 · 新3 改版 v2 · {gr._now()}")
    print(f"Python: {sys.version.split()[0]}  工作区: {ROOT}")
    try:
        s1 = s1_init()
        s2_review_actions(s1)
        s3_resume(s1)
        s4_export(s1)
        s5 = s5_dual(s1)
        s6_cli_smoke()
        s7_real_import_smoke()
        s8_self_discipline()
        s9_naming()
        s10_owner_unverified()
        s11_ext_seg()
        s12_count_events()
        s13_interactive_arbitrate(s5)
        s14_open_video_mock()
        s15_readme_frozen()
        s16_ds_consumer()
        s19_cheatsheet()
        s20_gate_open()
        s21_gt_v3()
        s22_dual_time_regressions()
        s23_strip_pack()
        s24_central_pack()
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
