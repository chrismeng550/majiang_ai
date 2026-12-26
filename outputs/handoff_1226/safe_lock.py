# -*- coding: utf-8 -*-
"""安全互斥锁：兼容旧目录锁（自动清理死 pid 锁），并用 msvcrt 内核文件锁兜底（进程退出 OS 自动释放）。"""
import os, time, json, contextlib, msvcrt
from pathlib import Path

LOCK_DIR = Path("D:/AI-Projects/mahjong_ai_v1/outputs/pkg_live/_rt_locks/heavy_eval.lockdir")
LOCK_FILE = Path("D:/AI-Projects/mahjong_ai_v1/outputs/pkg_live/_rt_locks/heavy_eval_os.lock")


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        import subprocess
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, timeout=5)
        return str(pid) in r.stdout
    except Exception:
        return False


@contextlib.contextmanager
def safe_lock(role: str, timeout_s: float = 1800):
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    fh = open(LOCK_FILE, "a+b")
    t0 = time.time()
    # 1) 内核文件锁（防强杀死锁）
    while True:
        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            break
        except OSError:
            if time.time() - t0 > timeout_s:
                fh.close()
                raise TimeoutError("os lock timeout")
            time.sleep(2)
    # 2) 兼容旧目录锁（同时避开还在用旧目录锁的其它模型，并清死锁）
    my_dir_lock = False
    try:
        while True:
            try:
                os.mkdir(LOCK_DIR)
                (LOCK_DIR / "owner.json").write_text(json.dumps({"role": role, "pid": os.getpid(), "t0": time.time()}), encoding="utf-8")
                my_dir_lock = True
                break
            except FileExistsError:
                # 检查是否死锁
                dead = False
                owner = LOCK_DIR / "owner.json"
                try:
                    if owner.exists():
                        info = json.loads(owner.read_text(encoding="utf-8"))
                        pid = int(info.get("pid") or 0)
                        if pid != os.getpid() and not _pid_alive(pid):
                            dead = True
                    else:
                        # 没有 owner.json 的目录存在超过 60 秒 → 写入方早已死亡
                        if time.time() - LOCK_DIR.stat().st_mtime > 60:
                            dead = True
                except Exception:
                    if time.time() - LOCK_DIR.stat().st_mtime > 60:
                        dead = True
                if dead:
                    try:
                        for f in LOCK_DIR.glob("*"):
                            f.unlink()
                        LOCK_DIR.rmdir()
                    except OSError:
                        pass
                    continue
                if time.time() - t0 > timeout_s:
                    raise TimeoutError("dir lock timeout")
                time.sleep(3)
        yield
    finally:
        if my_dir_lock:
            try:
                for f in LOCK_DIR.glob("*"):
                    f.unlink()
                LOCK_DIR.rmdir()
            except OSError:
                pass
        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        fh.close()
