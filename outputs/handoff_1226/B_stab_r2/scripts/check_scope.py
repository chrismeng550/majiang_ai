import difflib, hashlib
from pathlib import Path

a = Path("outputs/handoff_1226/B_stab_r2/live_server.py.bak_before").read_text(encoding="utf-8").splitlines(True)
b = Path("mahjong/live_server.py").read_text(encoding="utf-8").splitlines(True)
d = list(difflib.unified_diff(a, b, n=0))
print("hunks:", [x.strip() for x in d if x.startswith("@@")])
text = "".join(b)
print("default off present:", 'os.environ.get("MAHJONG_TIME_GRID", "0")' in text)
for name in ["mahjong/vision_auto.py", "mahjong/table_memory.py", "mahjong/glasses_page.py"]:
    p = Path(name)
    print(name, "md5", hashlib.md5(p.read_bytes()).hexdigest()[:12])
