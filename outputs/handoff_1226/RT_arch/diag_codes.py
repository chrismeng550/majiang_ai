# -*- coding: utf-8 -*-
import importlib.util
import sys
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
sys.path.insert(0, str(ROOT))
from mahjong import live_server as LS  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "mahjong._rtarch_ls_bak2", ROOT / "outputs/handoff_1226/RT_arch/_bak_live_server_mod.py")
BAK = importlib.util.module_from_spec(spec)
sys.modules["mahjong._rtarch_ls_bak2"] = BAK
spec.loader.exec_module(BAK)

for n in ("_hand_band_ref", "_filter_hand_rows", "_compute_fast"):
    a, b = getattr(BAK, n), getattr(LS, n)
    ca, cb = a.__code__, b.__code__
    print(n,
          "co_code_eq", ca.co_code == cb.co_code,
          "consts_eq", ca.co_consts == cb.co_consts,
          "names_eq", ca.co_names == cb.co_names,
          "varnames_eq", ca.co_varnames == cb.co_varnames,
          "flags_eq", ca.co_flags == cb.co_flags,
          "firstlineno_eq", ca.co_firstlineno == cb.co_firstlineno)
    if ca.co_consts != cb.co_consts:
        for i, (x, y) in enumerate(zip(ca.co_consts, cb.co_consts)):
            if x != y:
                print("  const diff idx", i, repr(x)[:80], "VS", repr(y)[:80])

# 链序检查（源码区域法，避开 PowerShell 引号问题）
src = (ROOT / "mahjong/live_server.py").read_text(encoding="utf-8")
i = src.find('_hist_raw = memory.history_rows(')
assert i > 0
region = src[i:i + 2600]
pats = [
    "_drop_stale_occluded_history(",
    "filter_dead_history_rows(",
    "_filter_hand_band_history(",
    "apply_fp_filter(",
    "_exclude_meldzone_ledger_rows(",
    'res["table_history"] =',
]
pos = [(p, region.find(p)) for p in pats]
print("chain positions:", pos)
ok = all(x[1] >= 0 for x in pos) and pos == sorted(pos, key=lambda x: x[1])
print("chain order ok:", ok)
