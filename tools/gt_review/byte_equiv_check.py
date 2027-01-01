# -*- coding: utf-8 -*-
"""新3 1720轮：MAHJONG_GT_REVIEW_TOOL 登记行的"默认关逐字节等价"证据生成器。

方法（对齐 DS 修复轮 ds_byte_equiv_check.py 的证据模式，按本轮增量性质裁剪）
----------------------------------------------------------------------------
本轮增量 = flags.py FLAG_DEFAULTS 新增 1 行登记（默认 "0"）+ tools/gt_review/ 全新目录，
无任何生产代码改动。因此等价性主张与证据分三层：

  E1 静态零消费：grep 生产代码（mahjong/ + app.py + glasses_page.py），
     MAHJONG_GT_REVIEW_TOOL 零引用 -> 登记行无任何生产消费点，行为面不可被触发。
  E2 动态 payload 对比：同一工作区代码，flags.py "含登记行" vs "临时移除登记行" 两态，
     各跑同一组 TableMemory 生产场景重放（覆盖 update 返回值 + tracks/melds/public/
     turn 全量状态 dump），序列化字节 + sha256 逐字节对比，必须全等。
     （TableMemory 是 /state API payload 的主要数据来源；工作区含并行在途改动，
      对比两态为同一工作区仅差登记行，故公平覆盖。）
  E3 登记面差异精确核对：describe_flags() 两态差异必须恰好 = {MAHJONG_GT_REVIEW_TOOL}
     一个 key（default="0"、无环境变量时 current=None），不得有其他任何差异。

安全性：脚本临时移除登记行前先备份 flags.py，finally 强制还原，还原后 sha256 必须与
原始值一致（校验失败即 FAIL 并保留备份路径）。

运行：
    .venv/Scripts/python.exe -X utf8 tools/gt_review/byte_equiv_check.py
产物：
    outputs/handoff_1720/X3/byte_equiv_evidence_1720.json + stdout 日志
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "outputs", "handoff_1720", "X3")
FLAGS_PATH = os.path.join(ROOT, "mahjong", "flags.py")
MARKER = "MAHJONG_GT_REVIEW_TOOL"

sys.path.insert(0, ROOT)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def scenario_dump() -> dict:
    """代表性生产场景：TableMemory 重放（正常流 + 手牌证据 + 副露守卫路径），dump 全量状态。"""
    from mahjong.table_memory import TableMemory
    from mahjong.tiles import TILE_NAMES

    def det(box, tile, conf=0.95, det_id="d"):
        return {"box": list(box), "tile": tile, "conf": conf, "det_conf": conf,
                "cls_tile": tile, "cls_conf": conf, "det_tile": tile, "cls_skipped": False,
                "det_id": det_id, "zone": "我"}

    mem = TableMemory({str(t): 4 for t in TILE_NAMES},
                      turn_order=("我", "下家", "对家", "上家"), start_player="我",
                      lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True,
                      quality_weighting=True, live_turn_recovery=True, turn_recover_streak=2,
                      occlude_after=4, live_meld_turn=True, live_ambiguity_pass=True,
                      live_flag_release_hits=3, origin_strong_conf=0.80, origin_weak_mode=True,
                      live_recovery_require_anchor=True, live_rotation_counting=True,
                      live_tracking=True, assoc_margin=0.20, row_box_mode="current",
                      ownership=True)
    updates = []
    for i in range(4):  # 常规牌河建立
        updates.append(mem.update(10.0 + i * 0.5, [det([300, 300, 380, 350], "西风", det_id="d0")], fast=False))
    updates.append(mem.update(21.0, [det([300, 300, 380, 350], "西风", det_id="d0"),
                                     det([420, 300, 500, 350], "1万", det_id="d1")],
                              fast=False, hand_tiles=("1万",) * 13, hand_discard="1万"))
    updates.append(mem.update(24.0, [det([300, 300, 380, 350], "西风", det_id="d0"),
                                     det([420, 300, 500, 350], "1万", det_id="d1"),
                                     det([540, 300, 620, 350], "2万", det_id="d2")],
                              fast=False, hand_tiles=("1万",) * 12, hand_discard="2万"))
    updates.append(mem.update(26.0, [det([300, 300, 380, 350], "西风", det_id="d0"),
                                     det([420, 300, 500, 350], "1万", det_id="d1"),
                                     det([540, 300, 620, 350], "2万", det_id="d2"),
                                     det([660, 300, 740, 350], "3万", det_id="d3")],
                              fast=False, hand_tiles=("1万",) * 11))
    tracks = {tid: {k: v for k, v in vars(tr).items() if isinstance(v, (int, float, str, bool, list, type(None)))}
              for tid, tr in getattr(mem, "tracks", {}).items()}
    state = {"updates": updates, "tracks": tracks,
             "public_tiles": sorted(map(str, getattr(mem, "public_tiles", []))),
             "identified": getattr(mem, "identified_tiles", None)}
    txt = json.dumps(state, ensure_ascii=False, sort_keys=True, default=str)
    return {"sha256": sha256_bytes(txt.encode("utf-8")), "bytes": len(txt.encode("utf-8")), "text": txt}


def run_state_subprocess() -> dict:
    """子进程跑场景（隔离 flags 状态），返回 sha256/bytes/text。"""
    code = (
        "import json,sys;sys.path.insert(0, r%r);"
        "from tools.gt_review.byte_equiv_check import scenario_dump;"
        "print(json.dumps(scenario_dump(), ensure_ascii=False))" % (ROOT,)
    )
    env = dict(os.environ)
    env.pop(MARKER, None)
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", code],
                       capture_output=True, text=True, encoding="utf-8", timeout=180, cwd=ROOT, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"场景子进程失败: {r.stderr[-800:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def remove_marker_line(src: str) -> str:
    lines = src.splitlines(keepends=True)
    kept = [ln for ln in lines if MARKER not in ln]
    assert len(kept) == len(lines) - 1, "应恰好移除 1 行登记行"
    return "".join(kept)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    log_lines: list = []

    def log(s: str) -> None:
        print(s)
        log_lines.append(s)

    log(f"字节等价证据生成 · 新3 1720轮 · {datetime.now().isoformat(timespec='seconds')}")
    flags_src = open(FLAGS_PATH, "rb").read()
    flags_sha_before = sha256_bytes(flags_src)
    log(f"E0 flags.py 原始 sha256 = {flags_sha_before[:16]}…")

    # E1 静态零消费
    prod_files: list = []
    for base in ("mahjong",):
        for dirpath, _dirs, files in os.walk(os.path.join(ROOT, base)):
            for fn in files:
                if fn.endswith(".py"):
                    prod_files.append(os.path.join(dirpath, fn))
    for extra in ("app.py", "glasses_page.py"):
        p = os.path.join(ROOT, extra)
        if os.path.isfile(p):
            prod_files.append(p)
    consumers = []
    for p in prod_files:
        if os.path.abspath(p) == os.path.abspath(FLAGS_PATH):
            continue  # 登记文件自身除外
        txt = open(p, encoding="utf-8", errors="ignore").read()
        if MARKER in txt:
            consumers.append(os.path.relpath(p, ROOT))
    log(f"E1 生产代码({len(prod_files)} 个 .py)中 {MARKER} 消费点: {consumers or '零'}")
    e1_ok = not consumers

    # E2/E3 两态对比
    with tempfile.TemporaryDirectory() as td:
        backup = os.path.join(td, "flags_backup.py")
        open(backup, "wb").write(flags_src)
        try:
            open(FLAGS_PATH, "wb").write(remove_marker_line(flags_src.decode("utf-8")).encode("utf-8"))
            state_without = run_state_subprocess()
            import importlib
            import mahjong.flags as fl
            importlib.reload(fl)
            desc_without = {k: v for k, v in fl.describe_flags().items()}
        finally:
            open(FLAGS_PATH, "wb").write(flags_src)
        flags_after = open(FLAGS_PATH, "rb").read()
        restore_ok = sha256_bytes(flags_after) == flags_sha_before
        log(f"E0 flags.py 还原校验: {'一致(sha256 相同)' if restore_ok else 'FAIL! 备份在 ' + backup}")
        state_with = run_state_subprocess()
        import importlib
        import mahjong.flags as fl2
        importlib.reload(fl2)
        desc_with = {k: v for k, v in fl2.describe_flags().items()}

    e2_ok = state_with["sha256"] == state_without["sha256"]
    log(f"E2 TableMemory 场景 payload 两态字节对比: "
        f"with={state_with['bytes']}B/{state_with['sha256'][:16]}… "
        f"without={state_without['bytes']}B/{state_without['sha256'][:16]}… "
        f"-> {'逐字节全等' if e2_ok else 'FAIL'}")

    only_in_with = set(desc_with) - set(desc_without)
    only_in_without = set(desc_without) - set(desc_with)
    val_diff = [k for k in set(desc_with) & set(desc_without)
                if {x: y for x, y in desc_with[k].items() if x != "current"}
                != {x: y for x, y in desc_without[k].items() if x != "current"}]
    e3_ok = (only_in_with == {MARKER} and not only_in_without and not val_diff)
    log(f"E3 describe_flags 两态差异: 仅含行态多 {sorted(only_in_with)} / 仅无行态多 {sorted(only_in_without)} "
        f"/ 其余 key 值差异 {val_diff} -> {'恰为登记行1项' if e3_ok else 'FAIL'}")

    verdict = e1_ok and e2_ok and e3_ok and restore_ok
    log(f"结论: {'PASS 默认关生产链路逐字节等价（E1+E2+E3+还原校验全过）' if verdict else 'FAIL 如实上报'}")

    evidence = {
        "round": "新3_1720",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "flag": MARKER,
        "flags_py_sha256": flags_sha_before,
        "e1_static_zero_consumers": {"production_py_count": len(prod_files), "consumers": consumers, "ok": e1_ok},
        "e2_payload_byte_equal": {"with": {"bytes": state_with["bytes"], "sha256": state_with["sha256"]},
                                  "without": {"bytes": state_without["bytes"], "sha256": state_without["sha256"]},
                                  "ok": e2_ok},
        "e3_describe_flags_diff": {"only_with": sorted(only_in_with),
                                   "only_without": sorted(only_in_without),
                                   "value_diff": val_diff, "ok": e3_ok},
        "flags_restore_ok": restore_ok,
        "verdict": "PASS" if verdict else "FAIL",
    }
    out_json = os.path.join(OUT, "byte_equiv_evidence_1720.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(evidence, f, ensure_ascii=False, indent=1)
    log_path = os.path.join(OUT, "byte_equiv_check_stdout.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    print(f"产物: {out_json}\n日志: {log_path}")
    sys.exit(0 if verdict else 1)


if __name__ == "__main__":
    main()
