
import sys, os, time, tempfile
sys.path.insert(0, ".")
import mahjong.live_worker as LW
import mahjong.live_server as LS
from mahjong.live_server import LiveServer
from mahjong.video import VideoFrameReader
from mahjong.vision_classify import GlassesVisionClassifyMixin as CV
from mahjong.vision_auto import get_vision_engine

cur = {}
orig_pick = LW._pick_target_and_run_t
def wrapped_pick(record_, a, b):
    out = orig_pick(record_, a, b)
    cur["t"] = float(out[0])
    return out
LW._pick_target_and_run_t = wrapped_pick
orig_read = VideoFrameReader.read_at
def wrapped_read(self, ts):
    return orig_read(self, ts)
VideoFrameReader.read_at = wrapped_read
orig_cls = CV._classify_tensors
def wrapped_cls_t(self, tensors, *a, **kw):
    return orig_cls(self, tensors, *a, **kw)
CV._classify_tensors = wrapped_cls_t
orig_mem = LS.TableMemory.update
def wrapped_mem(self, t, rows, **kw):
    return orig_mem(self, t, rows, **kw)
LS.TableMemory.update = wrapped_mem
orig_store = LW._store_stage
def wrapped_store(record_, res, bucket, fast, t=None, input_t=None):
    return orig_store(record_, res, bucket, fast, t, input_t)
LW._store_stage = wrapped_store
orig_analyze = LW._analyze_stage
def wrapped_analyze(engine_, record_, frame, rules, fast, *a, **kw):
    return orig_analyze(engine_, record_, frame, rules, fast, *a, **kw)
LW._analyze_stage = wrapped_analyze
engine = get_vision_engine()
orig_detect = engine._detect
def wrapped_detect(frame):
    return orig_detect(frame)
engine._detect = wrapped_detect

tmp = tempfile.mkdtemp(prefix="mj_sub_")
server = LiveServer("127.0.0.1", 0, uploads_dir="data/uploads",
                    games_dir=os.path.join(tmp,"games"), learning_dir=os.path.join(tmp,"learning"))
sid = server.create_glasses_session("hainan_mahjong", video_name="麻将素材1.mp4", start=60.0, end=62.0, auto_enabled=True)
rec = server.get_session(sid)
t0 = time.monotonic()
while rec.auto_status not in ("running","error","unavailable") and time.monotonic()-t0 < 60:
    time.sleep(0.5)
wall0 = time.monotonic()
while time.monotonic()-wall0 < 4:
    rec.target_t = 60.0 + (time.monotonic()-wall0)
    time.sleep(0.3)
print("STATUS:", rec.auto_status, "ERR:", (rec.auto_error or "")[:300])
server.stop()
