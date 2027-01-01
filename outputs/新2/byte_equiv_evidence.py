# -*- coding: utf-8 -*-
"""新2 C 线字节等价证据：新开关默认关时生产链路（含 API payload 面）逐字节等价。

做什么：
1. 断言 flags.FLAG_DEFAULTS 里新增的两个开关默认 "0"；
2. 断言生产模块（mahjong/*.py 除 gang_candidate.py / flags.py 外）没有任何引用 gang_candidate
   或两个新开关名（纯 grep 级取证 → 无消费点 = 生产链路上零新增调用）；
3. 用 tests/test_view_arch_assemble.py 同款最小 doc 构造一份完整的眼镜 API view payload
   （``build_glasses_view`` 输出，含 own_hand/river/tile_counter 等），JSON 序列化取 sha256；
   在「默认（未设 env）」「显式=0」「=1」三种情况下各跑一次，要求三份 payload sha256 完全相等；
4. 用 ``flags.describe_flags()`` 导出新增开关的默认值（"0"）+ 生产路径零调用点。

输出：outputs/新2/byte_equiv_evidence.json
运行：.venv/Scripts/python.exe -X utf8 outputs/新2/byte_equiv_evidence.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

NEW_FLAGS = ("MAHJONG_GANG_CANDIDATE_SHADOW", "MAHJONG_F8_HINT_DECAY_SHADOW")


def _grep_no_prod_reference() -> dict:
    """生产模块（mahjong/ 下，除 gang_candidate.py 与 flags.py）引用审计（区分代码 token 与注释/文档串）。

    - 代码命中（NAME/STRING token）：必须位于 DD 的默认关闸门（``MAHJONG_GANG_SOURCE_LEDGER``，
      默认 "0"）内（tm_melds.meld_ledger_rows 的 gang_source 五值联调，DD 1730 轮采纳）；
      任何闸门之外/无条件代码命中都算不干净（会破坏默认关逐字节等价）。
    - 注释/文档串里提到 gang_candidate（如 Qwen 1810 的"同式内置副本"说明）只记 comment_mentions，
      不算代码依赖。
    """
    import ast
    import io
    import tokenize

    tokens_target = ("gang_candidate", "GangCandidateGenerator", "run_shadow") + NEW_FLAGS
    hits = []
    comment_mentions = []
    files = sorted((ROOT / "mahjong").rglob("*.py"))
    for p in files:
        if p.name in ("gang_candidate.py", "flags.py"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if not any(t in txt for t in tokens_target):
            continue
        tree = ast.parse(txt)
        gated_lines: set[int] = set()
        doc_lines: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                test_src = ast.unparse(node.test)
                if "gang_source_ledger_on" in test_src or "MAHJONG_GANG_SOURCE_LEDGER" in test_src:
                    for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                        gated_lines.add(ln)
            body = getattr(node, "body", None)
            if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                    and isinstance(getattr(body[0], "value", None), ast.Constant) \
                    and isinstance(body[0].value.value, str):
                for ln in range(body[0].lineno, (body[0].end_lineno or body[0].lineno) + 1):
                    doc_lines.add(ln)
        code_line_hit: set[tuple[int, str]] = set()
        try:
            for tok in tokenize.generate_tokens(io.StringIO(txt).readline):
                if tok.type == tokenize.NAME and tok.string in (
                        "gang_candidate", "GangCandidateGenerator", "run_shadow"):
                    code_line_hit.add((tok.start[0], tok.string))
                elif tok.type == tokenize.STRING and tok.string.strip("'\"") in NEW_FLAGS:
                    code_line_hit.add((tok.start[0], tok.string.strip("'\"")))
        except (tokenize.TokenError, IndentationError):
            pass
        for ln, token in sorted(code_line_hit):
            hits.append({"file": str(p.relative_to(ROOT)), "line": ln, "token": token,
                         "gated_by_ledger_flag": ln in gated_lines})
        # 注释/文档串提及（非代码依赖）：raw 文本命中但不在 code_line_hit 的行
        lines = txt.splitlines()
        code_lines = {ln for ln, _ in code_line_hit}
        for i, line in enumerate(lines, start=1):
            if i not in code_lines and any(t in line for t in tokens_target):
                comment_mentions.append({"file": str(p.relative_to(ROOT)), "line": i,
                                         "text": line.strip()[:160]})
    ungated = [h for h in hits if not h["gated_by_ledger_flag"]]
    return {"checked_files": len(files) - 2, "hits": hits,
            "ungated_hits": ungated,
            "comment_mentions": comment_mentions,
            "clean_when_default_off": len(ungated) == 0}


def _flag_lines_check() -> dict:
    """flags.py 里两条新开关行必须各恰出现 1 次，且 FLAG_DEFAULTS 值为 "0"。"""
    from mahjong import flags
    txt = (ROOT / "mahjong" / "flags.py").read_text(encoding="utf-8")
    counts = {k: txt.count('"' + k + '"') for k in NEW_FLAGS}
    defaults = {k: flags.FLAG_DEFAULTS.get(k) for k in NEW_FLAGS}
    return {"counts": counts, "defaults": defaults,
            "ok": all(c == 1 for c in counts.values()) and all(v == "0" for v in defaults.values())}


def _flag_off_no_consume() -> dict:
    """默认关时 run_shadow 不得迭代帧流（用一迭代就抛错的探针验证零消费）。"""
    from mahjong import gang_candidate as GC

    class _SpyFrames:
        def __iter__(self):
            raise AssertionError("flag-off run_shadow must not iterate frames")

    try:
        res = GC.run_shadow(_SpyFrames(), env={})
        ok = (res.get("enabled") is False and res.get("candidates") == [])
        err = ""
    except AssertionError as exc:
        ok, err = False, str(exc)
    return {"ok": ok, "error": err}


def _payload_sha() -> str:
    """用固定 doc 构造眼镜 view payload，返回其规范化 JSON 的 sha256。"""
    from mahjong import glasses as G
    from mahjong.events import Event
    from mahjong.game_io import GameDocument
    from mahjong.glasses import load_ruleset_config
    from mahjong.live import SYNC_MODE, LiveAnalysisSession

    rules = load_ruleset_config("hainan_mahjong")
    doc = GameDocument.create_new(rules)
    doc.add_event(Event(timestamp=1.0, player="我", action="discard", tile="5万", seq=1))
    sess = LiveAnalysisSession(doc, 0.0, 60.0, mode=SYNC_MODE, video_name="x.mp4")
    meta = {"session_id": "s", "video_name": "x.mp4", "start_time": 0.0, "end_time": 60.0,
            "mode": SYNC_MODE, "is_simulated": False,
            "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136,
                     "tile_set": "basic_136", "tiles": list(rules.get("tiles") or [])}}
    own = ["1万", "1万", "2万", "3万", "4筒", "5筒", "6筒", "7条", "8条", "9条", "东风", "东风", "红中"]
    auto = {"ok": True, "t": 5.0, "hand_tiles": own,
            "hand": [{"tile": x, "box": [100 + 40 * i, 700, 135 + 40 * i, 850]} for i, x in enumerate(own)],
            "table_history": [], "table": [], "turn": {}, "melds": []}
    view = G.build_glasses_view(doc, doc.effective_rules(), sess.analysis_at(5.0), own, 5.0, meta,
                                auto_result=auto)
    blob = json.dumps(view, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def main() -> int:
    from mahjong import flags
    defaults = {k: flags.FLAG_DEFAULTS.get(k) for k in NEW_FLAGS}
    assert all(v == "0" for v in defaults.values()), defaults

    # 三态 payload 哈希（先删环境变量再测）
    saved = {k: os.environ.get(k) for k in NEW_FLAGS}
    saved_gate = os.environ.get("MAHJONG_GANG_SOURCE_LEDGER")
    try:
        for k in NEW_FLAGS:
            os.environ.pop(k, None)
        hash_unset = _payload_sha()
        for k in NEW_FLAGS:
            os.environ[k] = "0"
        hash_zero = _payload_sha()
        for k in NEW_FLAGS:
            os.environ[k] = "1"
        hash_one = _payload_sha()
        # 额外：DD 联调闸门开（MAHJONG_GANG_SOURCE_LEDGER=1）时，本线开关 0/1 仍须等价
        os.environ["MAHJONG_GANG_SOURCE_LEDGER"] = "1"
        for k in NEW_FLAGS:
            os.environ[k] = "0"
        hash_gate_on_my0 = _payload_sha()
        for k in NEW_FLAGS:
            os.environ[k] = "1"
        hash_gate_on_my1 = _payload_sha()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        if saved_gate is None:
            os.environ.pop("MAHJONG_GANG_SOURCE_LEDGER", None)
        else:
            os.environ["MAHJONG_GANG_SOURCE_LEDGER"] = saved_gate

    audit = _grep_no_prod_reference()
    ledger_gate_default = flags.FLAG_DEFAULTS.get("MAHJONG_GANG_SOURCE_LEDGER")
    res = {
        "new_flags_default": defaults,
        "ledger_gate_flag_default": ledger_gate_default,
        "flag_lines_check": _flag_lines_check(),
        "payload_sha256": {"unset": hash_unset, "env_0": hash_zero, "env_1": hash_one,
                           "ledger_gate_on_my_0": hash_gate_on_my0,
                           "ledger_gate_on_my_1": hash_gate_on_my1},
        "byte_identical": hash_unset == hash_zero == hash_one,
        "byte_identical_under_ledger_gate": hash_gate_on_my0 == hash_gate_on_my1,
        "prod_reference_check": audit,
        "run_shadow_flag_off_no_consume": _flag_off_no_consume(),
        "note": "新模块零无条件生产调用点（唯一引用在 DD 默认关闸门 MAHJONG_GANG_SOURCE_LEDGER='0' 内）；"
                "默认关（'0'）与显式开（'1'）下 API payload 逐字节相同；默认关时 run_shadow 不迭代帧流（零消费）。",
    }
    res["all_ok"] = bool(
        res["byte_identical"]
        and res["byte_identical_under_ledger_gate"]
        and audit["clean_when_default_off"]
        and ledger_gate_default in (None, "0")   # 基线无 DD 行时为 None（无消费方）；有则须默认 "0"
        and res["flag_lines_check"]["ok"]
        and res["run_shadow_flag_off_no_consume"]["ok"]
    )
    out = ROOT / "outputs" / "新2" / "byte_equiv_evidence.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
