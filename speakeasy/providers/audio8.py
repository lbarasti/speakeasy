from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import platform
import sys
import tempfile
import urllib.request

import numpy as np

from .base import Capabilities, GenerationRequest, ModeSpec, ModelSpec, SettingRule, VoiceError

AUDIO8_SPEC = ModelSpec(
    id="audio8",
    label="Audio8 0.1B (ONNX INT8)",
    description="Compact zero-shot multilingual voice cloning (44.1 kHz, CPU ONNX).",
    license="Audio8 Community License v1.0",
    capabilities=Capabilities(
        preset_voices=False,
        reference_cloning=True,
        reference_transcript=True,
        voice_design=False,
        acting_direction=False,
    ),
    default_mode="reference",
    modes={"reference": ModeSpec(label="Reference performance", capabilities={})},
    settings={
        "max_new_tokens": SettingRule(label="Maximum audio frames", default=256, min=32, max=1536, step=1),
        "seed": SettingRule(label="Seed (-1 for a new take)", default=42, min=-1, max=2147483647, step=1),
    },
    reference_max_seconds=30.0,
)

_REVISION = "7ccb2fa2f306de79077d1372d9ab18ab65dbe4cd"
_SOURCES = {
    "__init__.py": "17fd2c63cab68d135708d8b0f930225983252227817bf94d0dbac1b7de04105c",
    "runtime.py": "3bce390fd58b9d3bf1cad1a17e07f67298dd8bd62a670dedc553e669a7f0bd58",
    "registration.py": "5e13024718d17462980f9de12b5dad54fe129c5cc4fdfdba8ecf9823dec8d3c8",
    "voices.py": "cba523c59f354ed48013f91fa8aec9b950cc067197336e649a1381075937b921",
    "prompt.py": "4f595febb9719fbab933347c8c47d276ce979cae054593fd980da97e0e0910ad",
}
_FILES = (
    "runtime_manifest.json", "tokenizer/tokenizer.json", "registration/registration_manifest.json",
    "slow_ar_int8.onnx", "slow_ar_int8.onnx.data", "fast_ar_int8.onnx", "fast_ar_int8.onnx.data",
    "codec_decoder_fp16.onnx", "codec_decoder_fp16.onnx.data",
    "registration/codec_encoder_fp16.onnx", "registration/codec_encoder_fp16.onnx.data",
)


def _cache() -> Path:
    return Path(os.getenv("XDG_CACHE_HOME") or "~/.cache").expanduser() / "speakeasy"


def _runtime_dir() -> Path:
    root = os.getenv("SPEAKEASY_AUDIO8_RUNTIME")
    return Path(root).expanduser() if root else _cache() / "audio8-runtime" / _REVISION


def _model_dir() -> Path:
    root = os.getenv("SPEAKEASY_AUDIO8_MODEL_DIR")
    return Path(root).expanduser() if root else _cache() / "audio8-0.1b-onnx-int8"


def _dependencies() -> str | None:
    for name in ("onnxruntime", "tokenizers", "soundfile", "scipy"):
        if importlib.util.find_spec(name) is None:
            return f"Missing {name}. Run: uv sync --extra audio8 --extra cosyvoice"
    return None


def check_audio8_availability() -> str | None:
    problem = _dependencies()
    if problem:
        return problem
    package = _runtime_dir() / "arktts_runtime"
    for name, digest in _SOURCES.items():
        path = package / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            return f"Missing or incompatible Audio8 runtime at {path}. Run: speakeasy setup audio8"
    for name in _FILES:
        path = _model_dir() / name
        if not path.is_file() or not path.stat().st_size:
            return f"Missing Audio8 model file {path}. Run: speakeasy setup audio8"
    return None


def download_audio8() -> Path:
    from huggingface_hub import snapshot_download

    problem = _dependencies()
    if problem:
        raise VoiceError(problem)
    package = _runtime_dir() / "arktts_runtime"
    base = f"https://raw.githubusercontent.com/Edge0-AI/Audio8_TTS/{_REVISION}/onnx_runtime_0_1b_int8"
    try:
        package.mkdir(parents=True, exist_ok=True)
        for name, digest in _SOURCES.items():
            path = package / name
            if path.exists():
                if hashlib.sha256(path.read_bytes()).hexdigest() == digest:
                    continue
                if os.getenv("SPEAKEASY_AUDIO8_RUNTIME"):
                    raise VoiceError(f"Refusing to overwrite {path}; unset SPEAKEASY_AUDIO8_RUNTIME")
            with urllib.request.urlopen(f"{base}/arktts_runtime/{name}", timeout=45) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise VoiceError(f"Audio8 runtime checksum mismatch: {name}")
            with tempfile.TemporaryDirectory(dir=package) as tmp:
                source = Path(tmp) / name
                source.write_bytes(data)
                source.replace(path)
        snapshot_download(
            "Edge0/audio8-TTS-0.1B-ONNX-INT8",
            revision="d38c63ae86141900b7dd1b8ca2f4a77efb547025",
            local_dir=_model_dir(),
            allow_patterns=[*_FILES, "LICENSE", "README.md"],
            max_workers=3,
        )
    except Exception as exc:
        raise VoiceError(f"Audio8 setup failed: {exc}") from exc
    problem = check_audio8_availability()
    if problem:
        raise VoiceError(problem)
    return _model_dir()


def _x86_session(path: Path, threads: int | None = None, device: str = "cpu"):
    import onnxruntime as ort

    if device != "cpu":
        raise VoiceError("Audio8 requires CPU inference")
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = threads or 1
    # Avoid U8S8 saturation on x86 without VNNI. Otherwise the model can
    # predict an end token after only one or two nearly silent frames.
    options.add_session_config_entry("session.x64quantprecision", "1")
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def _load_runtime():
    # Load the verified package privately, without adding a checkout to sys.path.
    name = "_speakeasy_audio8_" + _REVISION
    spec = importlib.util.spec_from_file_location(name, _runtime_dir() / "arktts_runtime/__init__.py")
    if spec is None or spec.loader is None:
        raise VoiceError("Cannot load Audio8 runtime")
    if name not in sys.modules:
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(name, None)
            raise
    runtime = importlib.import_module(name + ".runtime")
    if platform.machine().lower() in ("x86_64", "amd64"):
        # Only replace the pinned runtime's private session factory. Other
        # providers and the ARM runtime keep their original ONNX options.
        runtime._session = _x86_session
    registration = importlib.import_module(name + ".registration")
    return runtime.ArkTtsRuntime, registration.VoiceRegistration


class Audio8Provider:
    def __init__(self) -> None:
        problem = check_audio8_availability()
        if problem:
            raise VoiceError(problem)
        self._temp = tempfile.TemporaryDirectory(prefix="speakeasy-audio8-")
        voices = Path(self._temp.name)
        self._registered: tuple[str, str] | None = None
        try:
            runtime, registration = _load_runtime()
            self.runtime = runtime(_model_dir(), voices, threads=min(5, os.cpu_count() or 1))
            self.registration = registration(
                _model_dir() / "registration", voices, self.runtime.manifest["model_fingerprint"]
            )
        except Exception as exc:
            raise VoiceError(f"Cannot load Audio8: {exc}") from exc

    def list_voices(self) -> list[str]:
        return []

    def render(self, request: GenerationRequest) -> tuple[bytes, int]:
        if request.reference is None or not request.transcript.strip():
            raise VoiceError("Audio8 requires a saved reference voice and its exact transcript")
        try:
            data = request.reference.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if request.reference_sha256 and digest != request.reference_sha256:
                raise VoiceError("Audio8 reference checksum mismatch")
            key = (digest, request.transcript)
            if self._registered != key:
                self._registered = None
                self.registration.register(
                    data, request.reference.name, request.transcript, "current", overwrite=True
                )
                self._registered = key
            audio, _ = self.runtime.synthesize(
                text=request.text, voice="current", **request.settings
            )
        except Exception as exc:
            raise VoiceError(f"Audio8 inference failed: {exc}") from exc
        rate = int(self.runtime.manifest["sample_rate"])
        if (audio.ndim != 1 or audio.size < rate // 10 or not np.isfinite(audio).all()
                or np.max(np.abs(audio)) < 0.001):
            raise VoiceError("Audio8 returned invalid or silent audio; try a different seed or reference")
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
        return pcm, rate
