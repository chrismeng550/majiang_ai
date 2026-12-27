"""感知层后端 / 模型会话加载层（PERC_arch 第六步）。

从 mahjong/vision_auto.py 逐字搬入 ONNX Runtime providers、CUDA DLL 注册、
模型会话延迟加载、预热与单引擎单例；共享常量与辅助在模块末尾从 vision_auto 单一来源导入。
唯一例外：default_classifier_path 中两处权重常量改为运行期从 vision_auto 动态读取，
以保住既有 monkeypatch(vision_auto, "PROBE_CLASSIFIER_MODEL") 契约（返回语义完全不变）。
_register_cuda_dll_dirs / _ort_providers / _ensure_loaded / warmup /
get_vision_engine / reset_vision_engine 一字未改。
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------- 分类器权重选择
def default_classifier_path() -> Path:
    """分类器权重选择：环境变量 MAHJONG_CLS_MODEL > 本地探针头模型 > 原版模型。"""
    env = str(os.environ.get("MAHJONG_CLS_MODEL") or "").strip()
    if env:
        return Path(env)
    _va = sys.modules["mahjong.vision_auto"]
    if _va.PROBE_CLASSIFIER_MODEL.exists():
        return _va.PROBE_CLASSIFIER_MODEL
    return _va.CLASSIFIER_MODEL


def _register_cuda_dll_dirs() -> None:
    """把 pip 装的 nvidia-*-cu12 运行库目录注册进 DLL 搜索路径（Windows）。

    onnxruntime-gpu 的 CUDA provider 在创建 session 时才加载 cudnn/cublas DLL，
    必须在建 session 之前注册，否则报 "cublasLt64_12.dll is missing"。
    """
    import os as _os
    import site as _site
    from pathlib import Path as _Path

    dirs = []
    for getter in ("getsitepackages", "getusersitepackages"):
        fn = getattr(_site, getter, None)
        if not callable(fn):
            continue
        try:
            bases = fn() if getter == "getsitepackages" else [fn()]
        except Exception:
            continue
        for base in bases:
            nv = _Path(base) / "nvidia"
            if not nv.exists():
                continue
            for sub in nv.iterdir():
                b = sub / "bin"
                if b.exists():
                    dirs.append(str(b))
    for d in dirs:
        try:
            _os.add_dll_directory(d)
        except Exception:
            pass
        if d not in _os.environ.get("PATH", ""):
            _os.environ["PATH"] = d + _os.pathsep + _os.environ.get("PATH", "")


def _ort_providers() -> list[str]:
    """ONNX Runtime 执行提供程序：优先 CUDA，否则 CPU。

    说明：
    - 检测器（D-FINE）必须走 CUDA；DirectML 上 GridSample 数值错误（框宽高符号翻转、分数塌陷），不可用。
    - 环境变量 MAHJONG_ORT_EP=cpu 可强制回退 CPU（排查/对照用）。
    """
    import os as _os
    if str(_os.environ.get("MAHJONG_ORT_EP", "auto")).strip().lower() == "cpu":
        return ["CPUExecutionProvider"]
    try:
        _register_cuda_dll_dirs()
        import onnxruntime as _ort
        if "CUDAExecutionProvider" in _ort.get_available_providers():
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    except Exception:
        pass
    return ["CPUExecutionProvider"]


class GlassesVisionBackendMixin:
    """模型会话加载与预热方法集合；不定义 __init__，共享宿主实例状态。"""

    def _ensure_loaded(self) -> None:
        if self._detector is not None and self._classifier is not None:
            return
        if not self.available:
            raise RuntimeError(
                "自动识别模型文件缺失：请确认 models/ 下存在 "
                f"{self.detector_path.name} 与 {self.classifier_path.name}"
            )
        from easydetect import Detector  # 延迟导入
        import onnxruntime as ort

        self._detector = Detector(str(self.detector_path), verbose=False)
        self._classifier = ort.InferenceSession(
            str(self.classifier_path), providers=_ort_providers()
        )
        # 分类器默认再编译一份 OpenVINO CPU 版本（实测 88 张桌面牌 4 方向裁片 641ms → 344ms，
        # 输出与 ONNX Runtime 逐元素一致 maxdiff<1e-5）；OpenVINO 不可用/编译失败自动只用 ORT。
        # MAHJONG_CLS_BACKEND=onnx 可强制关闭 OpenVINO（排查/对照用）。
        self._ov_cls = None
        self._ov_out = None
        backend = str(os.environ.get("MAHJONG_CLS_BACKEND", "auto")).strip().lower()
        if backend != "onnx":
            try:
                import openvino as ov  # type: ignore
                core = ov.Core()
                model = core.read_model(str(self.classifier_path))
                compiled = core.compile_model(model, "CPU")
                self._ov_cls = compiled
                self._ov_out = compiled.output(0)
            except Exception:
                self._ov_cls = None
                self._ov_out = None
        if HAND_DETECTOR_MODEL.exists():
            self._hand_detector = ort.InferenceSession(
                str(HAND_DETECTOR_MODEL), providers=_ort_providers()
            )

    def warmup(self) -> bool:
        """预热模型（首次推理 ONNX 需要数秒），可在后台线程调用。"""
        if self._warmed:
            return True
        if not self.available:
            return False
        try:
            with self._lock:
                self._ensure_loaded()
                blank = np.zeros((640, 640, 3), dtype=np.uint8)
                with _muted_stdout():
                    self._detector(blank, conf=DETECT_CONF)
                if self._ov_cls is not None:
                    self._ov_cls(np.zeros((1, 3, 224, 224), dtype=np.float32))
                else:
                    self._classifier.run(None, {"image": np.zeros((1, 3, 224, 224), dtype=np.float32)})
                if self._hand_detector is not None:
                    self._hand_detector.run(
                        None, {"images": np.zeros((1, 3, 640, 640), dtype=np.float32)}
                    )
                self._warmed = True
            return True
        except Exception as exc:  # pragma: no cover - 取决于本机模型
            self.load_error = str(exc)
            return False


_ENGINE_LOCK = threading.Lock()
_ENGINE: Optional[GlassesVision] = None


def get_vision_engine() -> GlassesVision:
    """进程内共享的自动识别引擎（首次调用只加载，不预热）。"""
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            _ENGINE = GlassesVision()
        return _ENGINE


def reset_vision_engine() -> None:
    """测试/清理用：丢弃已加载的引擎。"""
    global _ENGINE
    with _ENGINE_LOCK:
        _ENGINE = None


# 共享常量/辅助由 vision_auto 单一来源提供；放在后端定义之后导入，两种导入顺序均无循环。
from mahjong.vision_auto import (  # noqa: E402
    DETECT_CONF,
    HAND_DETECTOR_MODEL,
    _muted_stdout,
)
