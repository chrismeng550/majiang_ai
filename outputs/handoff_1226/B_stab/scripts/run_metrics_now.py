# -*- coding: utf-8 -*-
"""B_stab：等重活锁 → 记录 vision_auto 哈希 → 跑 metrics_live 1x 实测 40-100s → 再验哈希。

只读复用 E 盘 metrics_live.py，输出与证据全部落在 outputs/handoff_1226/B_stab/。
"""
import os, time, json, hashlib, subprocess, contextlib, sys
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
LOCK = ROOT / "outputs/pkg_live/_rt_locks/heavy_eval.lockdir"
ME = ROOT / "mahjong/vision_auto.py"
SCRIPTS = ROOT / "outputs/handoff_1226/B_stab/scripts"
OUT = ROOT / "outputs/handoff_1226/B_stab/out"
PY = str(ROOT / ".venv/Scripts/python.exe")

@contextlib.contextmanager
def heavy_lock(role: str, timeout_s: float = 3600):
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            os.mkdir(LOCK)
            (LOCK / "owner.json").write_text(json.dumps({"role": role, "pid": os.getpid(), "t0": t0}, ensure_ascii=False), encoding="utf-8")
            break
        except FileExistsError:
            if time.time() - t0 > timeout_s:
                raise TimeoutError(f"重活锁等待超时（未强删）: {LOCK}")
            time.sleep(5)
    try:
        yield
    finally:
        for f in LOCK.glob("*"):
            f.unlink()
        LOCK.rmdir()

def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pre = md5(ME)
    meta = {"vision_auto_md5_before": pre, "start_wall": time.strftime("%F %T")}
    (SCRIPTS / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    with heavy_lock("B_stab_metrics_now", timeout_s=3600):
        meta["lock_acquired"] = time.strftime("%F %T")
        cmd = [PY, "-X", "utf8",
               "E:/QwenWork/2026-12-24/my1ka3eqiczz2hdc/work/metrics_live.py",
               "--tag", "now_1226", "--segments", "40:100", "--speed", "1.0",
               "--out-dir", str(OUT)]
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", timeout=1200)
        meta["exit"] = r.returncode
        (OUT / "stdout.json").write_text(r.stdout, encoding="utf-8")
        (OUT / "stderr.log").write_text(r.stderr, encoding="utf-8")
    meta["vision_auto_md5_after"] = md5(ME)
    meta["end_wall"] = time.strftime("%F %T")
    (SCRIPTS / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))
    return meta["exit"]

if __name__ == "__main__":
    sys.exit(main())
