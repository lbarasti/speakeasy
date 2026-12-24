from __future__ import annotations

import io
import os
import sys
import urllib.request
import wave
from pathlib import Path

import numpy as np

from .console import dim, info, warn

_tts: object | None = None

_ONNX_RELEASE_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
)
_ONNX_FILES = ("kokoro-v1.0.onnx", "voices-v1.0.bin")

_LANGUAGE_CODES = {
    "american": "en-us",
    "british": "en-gb",
    "italian": "it",
    "spanish": "es",
    "french": "fr-fr",
    "hindi": "hi",
    "japanese": "ja",
    "mandarin": "cmn",
    "chinese": "cmn",
    "portuguese": "pt-br",
}

_VOICE_PREFIX_LANGUAGES = {
    "e": "es",
    "f": "fr-fr",
    "h": "hi",
    "i": "it",
    "j": "ja",
    "p": "pt-br",
    "z": "cmn",
}


def _onnx_cache_dir() -> Path:
    cache_home = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return Path(cache_home) / "speakeasy" / "kokoro-onnx"


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(tmp_path, "wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        os.replace(tmp_path, dest)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _ensure_onnx_files() -> tuple[str, str]:
    cache_dir = _onnx_cache_dir()
    paths: list[str] = []
    for filename in _ONNX_FILES:
        dest = cache_dir / filename
        if dest.is_file() and dest.stat().st_size > 0:
            dim(f"  Using cached {filename}: {dest}")
        else:
            dim(f"  Downloading {filename} (first run)...")
            _download_file(f"{_ONNX_RELEASE_URL}/{filename}", dest)
            dim(f"  Downloaded {filename} to: {dest}")
        paths.append(str(dest))
    return paths[0], paths[1]


def _resolve_onnx_lang(speaker: str, language: str) -> str:
    prefix = speaker[:1].lower()
    if prefix in _VOICE_PREFIX_LANGUAGES:
        return _VOICE_PREFIX_LANGUAGES[prefix]
    normalized = language.strip().lower()
    return _LANGUAGE_CODES.get(normalized, normalized or "en-us")


def _encode_wav(audio: np.ndarray, sample_rate: int) -> bytes:
    audio_int16 = (np.asarray(audio) * 32767).clip(-32768, 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio_int16.tobytes())

    return buf.getvalue()


def _resample_linear(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or audio.size == 0:
        return audio
    dst_length = max(1, int(round(audio.size * dst_rate / src_rate)))
    src_positions = np.arange(audio.size, dtype=np.float64)
    dst_positions = np.linspace(0, audio.size - 1, dst_length, dtype=np.float64)
    return np.interp(dst_positions, src_positions, audio).astype(np.float32)


def _load_mlx_model() -> object:
    try:
        from huggingface_hub import snapshot_download

        local_dir = snapshot_download(
            repo_id="mlx-community/Kokoro-82M-bf16", local_files_only=True
        )
        dim(f"  Using cached model at: {local_dir}")
    except Exception:
        from huggingface_hub import snapshot_download

        dim("  Model not cached, downloading from HuggingFace (first run)...")
        local_dir = snapshot_download(repo_id="mlx-community/Kokoro-82M-bf16")
        dim(f"  Downloaded model to: {local_dir}")

    from kokoro_mlx import KokoroTTS

    model = KokoroTTS.from_pretrained(local_dir)

    try:
        voices = model.list_voices()
        _phonemizer = model._get_phonemizer("a", voices[0])
        if hasattr(_phonemizer, "_g2p"):
            from misaki.espeak import EspeakFallback

            _phonemizer._g2p.fallback = EspeakFallback(british=False)
            dim("  Patched phonemizer with espeak-ng fallback")
    except Exception as e:
        warn(f"Could not patch espeak fallback: {e}")

    return model


def _load_onnx_model() -> object:
    model_path, voices_path = _ensure_onnx_files()
    from kokoro_onnx import Kokoro

    return Kokoro(model_path, voices_path)


def load_model() -> None:
    global _tts

    dim("Loading Kokoro TTS model...")

    if sys.platform == "darwin":
        _tts = _load_mlx_model()
        backend = "MLX"
    else:
        _tts = _load_onnx_model()
        backend = "ONNX"

    voice_count = len(list_voices())
    info(f"Kokoro TTS loaded ({backend}, {voice_count} voices)")


def list_voices() -> list[str]:
    if _tts is None:
        raise RuntimeError("TTS model not loaded. Call load_model() first.")
    if hasattr(_tts, "get_voices"):
        return sorted(_tts.get_voices())  # type: ignore[union-attr]
    return sorted(_tts.list_voices())  # type: ignore[union-attr]


def synthesize(
    text: str,
    speaker: str,
    speed: float,
    language: str = "american",
    sample_rate: int = 24000,
) -> bytes:
    if _tts is None:
        raise RuntimeError("TTS model not loaded. Call load_model() first.")

    if hasattr(_tts, "create"):
        lang = _resolve_onnx_lang(speaker, language)
        audio, src_rate = _tts.create(  # type: ignore[union-attr]
            text=text,
            voice=speaker,
            speed=speed,
            lang=lang,
        )
        audio = _resample_linear(np.asarray(audio, dtype=np.float32), src_rate, sample_rate)
        return _encode_wav(audio, sample_rate)

    try:
        voices = _tts.list_voices()  # type: ignore[union-attr]
        phonemizer = _tts._get_phonemizer("a", voices[0])  # type: ignore[union-attr]
        if hasattr(phonemizer, "_g2p") and hasattr(phonemizer._g2p, "fallback"):
            phonemizer._g2p.fallback.british = language == "british"
    except Exception:
        pass

    result = _tts.generate(  # type: ignore[union-attr]
        text=text,
        voice=speaker,
        speed=speed,
        sample_rate=sample_rate,
    )

    return _encode_wav(result.audio, result.sample_rate)
