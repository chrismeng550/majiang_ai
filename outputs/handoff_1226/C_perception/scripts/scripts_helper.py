# -*- coding: utf-8 -*-
"""C_perception 共用的重活互斥锁（与模型 B 同路径）。"""
import contextlib, json, os, time
from pathlib import Path

LOCK = Path("D:/AI-Projects/mahjong_ai_v1/outputs/pkg_live/_rt_locks/heavy_eval.lockdir")


@contextlib.contextmanager
def heavy_lock(role: str, timeout_s: float = 3600):
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            os.mkdir(LOCK)
            (LOCK / "owner.json").write_text(
                json.dumps({"role": role, "pid": os.getpid(), "t0": t0}, ensure_ascii=False), encoding="utf-8")
            break
        except FileExistsError:
            owner = json.loads((LOCK / "owner.json").read_text(encoding="utf-8")) if (LOCK / "owner.json").exists() else {}
            print("waiting lock held by", owner, flush=True)
            if time.time() - t0 > timeout_s:
                raise TimeoutError("lock timeout")
            time.sleep(5)
    try:
        yield
    finally:
        with contextlib.suppress(FileNotFoundError):
            for f in LOCK.glob("*"):
                f.unlink()
            LOCK.rmdir()
