from __future__ import annotations

import io
import wave

from .. import tts as kokoro_tts
from .base import Capabilities, GenerationRequest, ModelSpec, SettingRule, VoiceError

KOKORO_SPEC = ModelSpec(
    id="kokoro",
    label="Kokoro 82M",
    description="Fast preset voices via Kokoro ONNX (Linux) or MLX (macOS).",
    license="Apache-2.0",
    capabilities=Capabilities(
        preset_voices=True,
        reference_cloning=False,
        reference_transcript=False,
        voice_design=False,
        acting_direction=False,
    ),
    settings={
        "speed": SettingRule(
            label="Playback speed",
            default=1.0,
            min=0.5,
            max=2.0,
            step=0.05,
        ),
    },
)


def _wav_to_pcm16(wav_bytes: bytes) -> tuple[bytes, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as reader:
        if reader.getnchannels() != 1 or reader.getsampwidth() != 2:
            raise VoiceError("Kokoro backend returned unexpected WAV format")
        return reader.readframes(reader.getnframes()), reader.getframerate()


class KokoroProvider:
    def __init__(self) -> None:
        if kokoro_tts._tts is None:
            kokoro_tts.load_model()

    def list_voices(self) -> list[str]:
        return kokoro_tts.list_voices()

    def render(self, request: GenerationRequest) -> tuple[bytes, int]:
        speed = float(request.settings.get("speed", request.speed))
        speaker = request.speaker or "af_heart"
        wav_bytes = kokoro_tts.synthesize(
            text=request.text,
            speaker=speaker,
            speed=speed,
            language=request.language or "american",
        )
        return _wav_to_pcm16(wav_bytes)
