# -*- coding: utf-8 -*-
"""手动框选标注（annotations）与“我教过的牌”样本复核测试。"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from mahjong.learning import (
    ANNOTATION_CONTEXTS,
    AnnotationLearner,
    annotations_count,
    apply_annotation_overrides,
    delete_annotation,
    list_annotations,
    record_annotation,
)


def _crop(color, size=50):
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :] = color
    # 加一点纹理，避免外观描述子退化
    img[::4, :, :] = (color[0] // 2, color[1] // 2, color[2] // 2)
    return img


def _fake_embed(crop):
    """按平均颜色给一个 3 维特征（测试用，替代分类模型概率特征）。"""
    if crop is None or getattr(crop, "size", 0) == 0:
        return None
    v = np.asarray(crop, dtype=np.float32).mean(axis=(0, 1))
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else None


def test_record_list_delete_annotation_roundtrip(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"0" * 16)
    ldir = tmp_path / "learning"
    frame = np.full((180, 320, 3), 120, dtype=np.uint8)
    box = [40, 40, 120, 150]

    saved = record_annotation(
        video, 3.0, box, tile="9筒", zone="对家", kind="tile", context="collision",
        frame=frame, learning_dir=ldir,
    )
    assert saved["id"] > 0 and saved["crop_path"] and Path(saved["crop_path"]).exists()
    rows = list_annotations(video, learning_dir=ldir)
    assert len(rows) == 1
    r = rows[0]
    assert r["tile"] == "9筒" and r["zone"] == "对家" and r["kind"] == "tile"
    assert r["context"] == "collision" and r["context_label"] == "碰撞后"
    assert r["bbox"] == [40.0, 40.0, 120.0, 150.0]
    assert annotations_count(video, learning_dir=ldir) == 1
    assert set(ANNOTATION_CONTEXTS) == {"normal", "collision", "tilted", "occluded"}

    # “不是牌”标注
    nt = record_annotation(
        video, 4.0, [200, 40, 260, 100], kind="non_tile", frame=frame, learning_dir=ldir,
    )
    assert nt["kind"] == "non_tile" and nt["tile"] == ""
    assert annotations_count(video, learning_dir=ldir) == 2
    assert len(list_annotations(video, learning_dir=ldir, kind="non_tile")) == 1

    # 撤销只删这一条（含裁剪图），不影响其他
    crop = Path(saved["crop_path"])
    assert delete_annotation(saved["id"], learning_dir=ldir) is True
    assert not crop.exists()
    assert annotations_count(video, learning_dir=ldir) == 1
    assert delete_annotation(saved["id"], learning_dir=ldir) is False


def test_annotation_learner_matches_same_video_and_stricter_cross_video(tmp_path):
    video_a = tmp_path / "a.mp4"
    video_b = tmp_path / "b.mp4"
    video_a.write_bytes(b"a" * 16)
    video_b.write_bytes(b"b" * 16)
    ldir = tmp_path / "learning"
    red = _crop((40, 40, 220))      # BGR 偏红
    green = _crop((40, 200, 40))    # BGR 偏绿
    frame = np.full((200, 200, 3), 100, dtype=np.uint8)
    frame[50:100, 50:100] = red
    record_annotation(video_a, 5.0, [50, 50, 100, 100], tile="9筒", context="normal",
                      frame=frame, learning_dir=ldir)
    learner = AnnotationLearner(ldir, embed_fn=_fake_embed)
    assert learner.count() == 1

    # 同一视频、同颜色裁剪 → 命中 9筒
    m = learner.match(red, video_key=learner_vkey(video_a))
    assert m is not None and m["label"] == "9筒" and m["same_video"] is True
    # 不同颜色 → 不命中
    assert learner.match(green, video_key=learner_vkey(video_a)) is None
    # 跨视频：阈值更严（同一特征 1.0 仍可命中；接近但不完全像的用构造向量验证）
    learner2 = AnnotationLearner(tmp_path / "empty_learning",
                                 embed_fn=lambda c: np.array([1.0, 0.0], dtype=np.float32))
    learner2._ensure_loaded()
    learner2._items = [{
        "id": 99, "video_key": "other", "t": 1.0, "bbox": None, "label": "东风", "zone": "",
        "kind": "tile", "context": "normal", "vec": np.array([0.92, 0.3919], dtype=np.float32),
    }]
    learner2._sig = learner2._signature()
    # 别的视频来查：0.92 < 0.95 → 不命中；同一个视频：0.92 ≥ 0.90 → 命中
    assert learner2.match(_crop((1, 1, 1)), video_key="mine") is None
    hit = learner2.match(_crop((1, 1, 1)), video_key="other")
    assert hit is not None and hit["label"] == "东风" and hit["same_video"] is True


def learner_vkey(video_path):
    from mahjong.learning import video_key

    return video_key(video_path)


def test_annotation_learner_non_tile_uses_appearance_descriptor(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"0" * 16)
    ldir = tmp_path / "learning"
    rng = np.random.default_rng(7)
    noise = rng.integers(0, 255, size=(60, 60, 3), dtype=np.uint8)
    frame = np.full((120, 120, 3), 100, dtype=np.uint8)
    frame[20:80, 20:80] = noise
    record_annotation(video, 2.0, [20, 20, 80, 80], kind="non_tile", frame=frame, learning_dir=ldir)
    learner = AnnotationLearner(ldir, embed_fn=_fake_embed)
    assert learner.count("non_tile") == 1
    m = learner.match(noise, video_key=learner_vkey(video), kind="non_tile")
    assert m is not None and m["kind"] == "non_tile"
    assert learner.match(_crop((200, 200, 200)), video_key=learner_vkey(video), kind="non_tile") is None


def test_apply_annotation_overrides_fixes_low_conf_row_and_notes_source(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"0" * 16)
    ldir = tmp_path / "learning"
    red = _crop((40, 40, 220))
    frame = np.full((300, 300, 3), 90, dtype=np.uint8)
    frame[100:150, 100:150] = red
    record_annotation(video, 5.0, [100, 100, 150, 150], tile="9筒", context="normal",
                      frame=frame, learning_dir=ldir)
    result = {"table": [{
        "tile": "6万", "conf": 0.30, "box": [100, 100, 150, 150], "zone": "对家",
    }]}
    learner = AnnotationLearner(ldir, embed_fn=_fake_embed)
    changed = apply_annotation_overrides(result, frame, video, learner=learner)
    assert changed == 1
    row = result["table"][0]
    assert row["tile"] == "9筒" and row["model_tile"] == "6万"
    assert row["learned"] is True and row["learned_source"] == "annotation"
    assert row["learned_note"] == "按你教过的样本"
    assert row["zone"] == "对家"   # 样本只改牌名，不改“谁打的”
    # 高置信度、不在教过的位置附近的行不复核（避免过度干预）
    result2 = {"table": [{
        "tile": "5万", "conf": 0.92, "box": [220, 200, 270, 250], "zone": "下家",
    }]}
    assert apply_annotation_overrides(result2, frame, video, learner=learner) == 0
    assert result2["table"][0]["tile"] == "5万"


# ---------------------------------------------------------------------------
# 服务端 /annotate 与 /annotate_delete（用临时学习库，不碰用户数据）
# ---------------------------------------------------------------------------

def _make_tiny_video(path: Path, frames: int = 60, fps: float = 10.0, size=(320, 180)) -> Path:
    cv2 = pytest.importorskip("cv2")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        pytest.skip("当前 OpenCV 无法写入测试视频")
    for i in range(frames):
        frame = np.full((size[1], size[0], 3), (40, 110 + (i % 30), 60), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_annotate_endpoint_applies_to_memory_and_can_be_undone(tmp_path, monkeypatch):
    monkeypatch.setenv("MAHJONG_USER_TIER", "intermediate")  # 阶段 1：归属展示属中级及以上权益
    from mahjong.live_server import LiveServer

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _make_tiny_video(uploads / "tiny.mp4")
    games = tmp_path / "games"
    ldir = tmp_path / "learning"
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=games, learning_dir=ldir)
    base = server.base_url
    try:
        sid = server.create_glasses_session("hainan_mahjong", "tiny.mp4", 0.0, 5.0, auto_enabled=False)
        server.get_session(sid).owner_enabled = True  # 本用例断言“待确认归属”，显式开启归属

        def post(path, data):
            req = urllib.request.Request(
                base + path, data=json.dumps(data).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=20) as response:
                    return response.status, json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                return exc.code, json.loads(exc.read().decode("utf-8"))

        def get(path):
            with urllib.request.urlopen(base + path, timeout=20) as response:
                return json.loads(response.read().decode("utf-8"))

        # 手动框一张模型漏掉的牌（不指定归属 → 待确认）
        status, res = post(f"/api/glasses/{sid}/annotate", {
            "t": 1.0, "box": [60, 50, 130, 140], "tile": "9筒", "zone": "",
            "kind": "tile", "context": "collision",
        })
        assert status == 200, res
        assert "已标注" in res["message"] and "已教 1 张" in res["message"]
        view = res["view"]
        assert view["annotations_total"] == 1
        tiles = [r for r in view["table_tiles"] if r["tile"] == "9筒"]
        assert tiles and tiles[0]["zone_uncertain"] is True and tiles[0]["user"] is True
        assert any(p["tile"] == "9筒" for p in view["pending"])
        assert view["annotations_total"] == 1

        # 标注记录与裁剪图都在学习库 annotations 表（与 corrections 分开）
        anns = get(f"/api/glasses/{sid}/annotations")["annotations"]
        assert len(anns) == 1 and anns[0]["tile"] == "9筒" and anns[0]["context"] == "collision"
        assert anns[0]["crop_path"] and Path(anns[0]["crop_path"]).exists()
        ann_id = anns[0]["id"]

        # 撤销 → 标注删除、牌桌记忆恢复自动（不再有用户确认的 9筒）
        status, res2 = post(f"/api/glasses/{sid}/annotate_delete", {"t": 1.0, "id": ann_id})
        assert status == 200 and "已撤销" in res2["message"]
        assert res2["view"]["annotations_total"] == 0
        assert not any(r["tile"] == "9筒" and r.get("user") for r in res2["view"]["table_tiles"])
        assert get(f"/api/glasses/{sid}/annotations")["annotations"] == []

        # “不是牌”标注：隐藏、不进牌河/待确认
        status, res3 = post(f"/api/glasses/{sid}/annotate", {
            "t": 1.0, "box": [180, 60, 240, 120], "kind": "non_tile", "context": "normal",
        })
        assert status == 200 and "不是牌" in res3["message"]
        assert not any(r["tile"] == "非牌" for r in res3["view"]["table_tiles"])
        assert res3["view"]["annotations_total"] == 1
    finally:
        server.stop()
