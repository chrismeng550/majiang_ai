import sys, subprocess
sys.path.insert(0, "D:/AI-Projects/mahjong_ai_v1/outputs/handoff_1226")
from safe_lock import safe_lock

with safe_lock("ML_r9_diag_1x", 1800):
    subprocess.run([r"D:\AI-Projects\mahjong_ai_v1\.venv\Scripts\python.exe", "-X", "utf8", "-u",
                    r"D:\AI-Projects\mahjong_ai_v1\outputs\handoff_1226\ML_r9\scripts\diag_1x_reasons.py"],
                   check=True, cwd=r"D:\AI-Projects\mahjong_ai_v1")
