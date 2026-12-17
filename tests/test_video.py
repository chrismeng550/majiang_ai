# -*- coding: utf-8 -*-
"""视频抽帧、变换与帧清单测试（需要本机安装 OpenCV）。"""
import json
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from mahjong.video import (  # noqa: E402
    FRAME_MANIFEST_SCHEMA,
    apply_transform,
    extract_frames,
    extract_frames_detailed,
    load_frame_manifest,
    read_frame_at_time,
    save_frame_image,
    video_info,
)


@pytest.fixture(scope="module")
def synthetic_video(tmp_path_factory):
    """生成 2 秒、10fps、20 帧的合成测试视频。"""
    folder = tmp_path_factory.mktemp("video")
    path = folder / "synthetic.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    if not writer.isOpened():
        pytest.skip("当前 OpenCV 构建无法写入 mp4v 视频")
    for i in range(20):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        frame[:, :] = ((i * 12) % 256, 60, 120)
        cv2.putText(frame, str(i), (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    if not path.exists() or path.stat().st_size == 0:
        pytest.skip("测试视频写入失败")
    return path


def test_video_info(synthetic_video):
    info = video_info(synthetic_video)
    assert info["fps"] == pytest.approx(10.0, abs=0.5)
    assert info["frames"] == 20
    assert info["width"] == 160
    assert info["height"] == 120
    assert info["duration_seconds"] == pytest.approx(2.0, abs=0.1)
    assert "codec" in info


def test_video_info_missing_file(tmp_path):
    with pytest.raises(RuntimeError, match="不存在"):
        video_info(tmp_path / "missing.mp4")


def test_extract_frames_interval_and_manifest(synthetic_video, tmp_path):
    out = tmp_path / "frames"
    paths = extract_frames(synthetic_video, out, 0.5)
    assert len(paths) == 4
    for path in paths:
        assert path.exists() and path.stat().st_size > 0
    manifest_path = out / "frames_manifest.json"
    assert manifest_path.exists()
    manifest = load_frame_manifest(manifest_path)
    assert manifest["schema"] == FRAME_MANIFEST_SCHEMA
    assert len(manifest["frames"]) == 4
    timestamps = [frame["timestamp"] for frame in manifest["frames"]]
    assert timestamps == pytest.approx([0.0, 0.5, 1.0, 1.5], abs=0.05)
    assert [frame["frame_index"] for frame in manifest["frames"]] == [0, 5, 10, 15]
    assert manifest["extract"]["step_frames"] == 5
    # 目录形式也能读取
    assert load_frame_manifest(out)["schema"] == FRAME_MANIFEST_SCHEMA


def test_extract_frames_fractional_interval(synthetic_video, tmp_path):
    result = extract_frames_detailed(synthetic_video, tmp_path / "frac", 0.3, save_manifest=False)
    assert result["manifest_path"] is None
    assert len(result["paths"]) == 7  # 帧 0,3,6,9,12,15,18
    timestamps = [record.timestamp for record in result["records"]]
    assert timestamps == pytest.approx([0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8], abs=0.05)


def test_extract_frames_max_frames_and_transforms(synthetic_video, tmp_path):
    out = tmp_path / "transformed"
    result = extract_frames_detailed(
        synthetic_video, out, 0.5, max_frames=2, rotation=90,
        crop=(0, 0, 120, 100), resize=(60, 40), save_manifest=True,
    )
    assert len(result["paths"]) == 2
    for record in result["records"]:
        assert record.width == 60 and record.height == 40
    manifest = json.loads((out / "frames_manifest.json").read_text(encoding="utf-8"))
    assert manifest["extract"]["rotation"] == 90
    assert manifest["extract"]["crop"] == [0, 0, 120, 100]
    assert manifest["extract"]["resize"] == [60, 40]


def test_apply_transform_dimensions():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    assert apply_transform(frame, rotation=90).shape[:2] == (160, 120)
    assert apply_transform(frame, rotation=180).shape[:2] == (120, 160)
    assert apply_transform(frame, rotation=270).shape[:2] == (160, 120)
    assert apply_transform(frame, crop=(10, 20, 50, 40)).shape[:2] == (40, 50)
    assert apply_transform(frame, resize=(80, 60)).shape[:2] == (60, 80)
    assert apply_transform(frame, rotation=90, crop=(0, 0, 100, 50), resize=(50, 25)).shape[:2] == (25, 50)


@pytest.mark.parametrize("kwargs, expected", [
    ({"rotation": 45}, "rotation"),
    ({"crop": (0, 0, 0, 10)}, "裁剪框"),
    ({"crop": (100, 100, 100, 100)}, "超出当前画面"),
    ({"crop": (0, 0, 10)}, "四个整数"),
    ({"resize": (0, 10)}, "宽高必须为正整数"),
    ({"resize": (10,)}, "两个整数"),
])
def test_apply_transform_invalid(kwargs, expected):
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match=expected):
        apply_transform(frame, **kwargs)


def test_extract_frames_invalid_parameters(synthetic_video, tmp_path):
    with pytest.raises(ValueError, match="正数"):
        extract_frames(synthetic_video, tmp_path / "x", 0)
    with pytest.raises(ValueError, match="正数"):
        extract_frames(synthetic_video, tmp_path / "x", -1)
    with pytest.raises(ValueError, match="max_frames"):
        extract_frames(synthetic_video, tmp_path / "x", 1, max_frames=0)
    with pytest.raises(ValueError, match="quality"):
        extract_frames(synthetic_video, tmp_path / "x", 1, quality=101)


def test_save_frame_unicode_path(tmp_path):
    frame = np.full((30, 40, 3), 200, dtype=np.uint8)
    path = tmp_path / "中文目录" / "帧.jpg"
    saved = save_frame_image(path, frame)
    assert saved.exists() and saved.stat().st_size > 0
    decoded = cv2.imdecode(np.fromfile(str(saved), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape[:2] == (30, 40)


def test_read_frame_at_time(synthetic_video):
    frame = read_frame_at_time(synthetic_video, 1.0)
    assert frame is not None and frame.shape[:2] == (120, 160)
    with pytest.raises(ValueError, match="非负"):
        read_frame_at_time(synthetic_video, -0.1)
    with pytest.raises(RuntimeError, match="无法读取"):
        read_frame_at_time(synthetic_video, 99.0)


def test_load_manifest_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_frame_manifest(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="不支持的帧清单格式"):
        load_frame_manifest(bad)


def test_cli_extract_command(synthetic_video, tmp_path, capsys):
    from mahjong.cli import main

    out = tmp_path / "cli_frames"
    rc = main(["extract", "--video", str(synthetic_video), "--out", str(out),
               "--interval", "0.5", "--rotate", "90", "--max-frames", "3"])
    text = capsys.readouterr().out
    assert rc == 0
    assert "抽帧完成：3 张" in text
    manifest = load_frame_manifest(out)
    assert len(manifest["frames"]) == 3
    assert manifest["extract"]["rotation"] == 90
    # 旋转 90 度后宽高互换
    assert manifest["frames"][0]["width"] == 120
    assert manifest["frames"][0]["height"] == 160
