from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

from .base import Capabilities, GenerationRequest, ModelSpec, SettingRule, VoiceError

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
    settings={
        "max_new_tokens": SettingRule(
            label="Maximum audio frames",
            default=256,
            min=32,
            max=1536,
            step=1,
        ),
    },
    reference_max_seconds=30.0,
)


def _runtime_dir() -> Path | None:
    env = os.environ.get("SPEAKEASY_AUDIO8_RUNTIME")
    if env:
        path = Path(env).expanduser().resolve()
        return path if path.is_dir() else None
    return None


def _model_dir() -> Path:
    env = os.environ.get("SPEAKEASY_AUDIO8_MODEL_DIR")
    if env:
        return Path(env).expanduser().resolve()
    cache_home = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return Path(cache_home) / "speakeasy" / "audio8-0.1b-onnx-int8"


def check_audio8_availability() -> str | None:
    runtime = _runtime_dir()
    if runtime is None:
        return (
            "Audio8 0.1B requires the upstream Edge0 onnx_runtime_0_1b_int8 checkout. "
            "Clone https://github.com/Edge0-AI/Audio8_TTS and set "
            "SPEAKEASY_AUDIO8_RUNTIME=/path/to/Audio8_TTS/onnx_runtime_0_1b_int8 "
            "and SPEAKEASY_AUDIO8_MODEL_DIR=/path/to/Edge0-audio8-TTS-0.1B-ONNX-INT8."
        )
    model_dir = _model_dir()
    required = ("slow_ar_int8.onnx", "fast_ar_int8.onnx", "codec_decoder_fp16.onnx")
    if not all((model_dir / name).is_file() for name in required):
        return (
            f"Audio8 model files missing under {model_dir}. Download "
            "Edge0/audio8-TTS-0.1B-ONNX-INT8 there or set SPEAKEASY_AUDIO8_MODEL_DIR."
        )
    return None


class Audio8Provider:
    """Optional bridge to Edge0's Audio8 0.1B INT8 ONNX Runtime."""

    def __init__(self) -> None:
        problem = check_audio8_availability()
        if problem:
            raise VoiceError(problem)
        self.runtime_dir = _runtime_dir()
        self.model_dir = _model_dir()

    def list_voices(self) -> list[str]:
        return []

    def render(self, request: GenerationRequest) -> tuple[bytes, int]:
        assert self.runtime_dir is not None
        if request.reference is None:
            raise VoiceError("Audio8 requires a saved reference voice (--voice <id>)")
        if not request.transcript.strip():
            raise VoiceError("Audio8 requires the exact reference transcript")

        infer_script = self.runtime_dir / "infer.py"
        if not infer_script.is_file():
            raise VoiceError(
                f"Expected Audio8 inference script at {infer_script}. "
                "Check SPEAKEASY_AUDIO8_RUNTIME."
            )

        max_tokens = int(request.settings.get("max_new_tokens", 256))
        python_bin = self.runtime_dir / ".venv" / "bin" / "python"
        interpreter = str(python_bin) if python_bin.is_file() else sys.executable

        with tempfile.TemporaryDirectory(prefix="speakeasy-audio8-") as tmp:
            out_wav = Path(tmp) / "out.wav"
            cmd = [
                interpreter,
                str(infer_script),
                "--model-dir",
                str(self.model_dir),
                "--text",
                request.text,
                "--ref-audio",
                str(request.reference),
                "--ref-text",
                request.transcript,
                "--max-new-tokens",
                str(max_tokens),
                "--output",
                str(out_wav),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not out_wav.is_file():
                detail = (proc.stderr or proc.stdout).strip()[-500:]
                raise VoiceError(f"Audio8 inference failed: {detail}")
            with wave.open(str(out_wav), "rb") as reader:
                if reader.getnchannels() != 1 or reader.getsampwidth() != 2:
                    raise VoiceError("Audio8 returned unexpected WAV format")
                return reader.readframes(reader.getnframes()), reader.getframerate()
