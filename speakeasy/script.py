from __future__ import annotations

from dataclasses import dataclass
import io
import re
import wave

PAUSE = re.compile(r"\[\[pause:(\d{1,5})\]\]")
EMPHASIS = re.compile(r"\[\[em\]\](.+?)\[\[/em\]\]", re.DOTALL)
MAX_PAUSE_MS = 5000
MAX_TOTAL_PAUSE_MS = 30000


class ScriptError(ValueError):
    """Raised when script markup is invalid or empty."""


@dataclass(frozen=True)
class Segment:
    text: str = ""
    pause_ms: int = 0
    emphasis: tuple[str, ...] = ()


def parse_script(text: str) -> list[Segment]:
    """Parse exact [[pause:N]] pauses and [[em]]...[[/em]] emphasis hints."""
    if not text.strip():
        raise ScriptError("Speech text is empty")
    segments: list[Segment] = []
    position = 0
    total_pause = 0
    for match in PAUSE.finditer(text):
        if position < match.start():
            segments.extend(_speech_part(text[position:match.start()]))
        ms = int(match.group(1))
        if ms > MAX_PAUSE_MS:
            raise ScriptError(f"Each [[pause:N]] must be at most {MAX_PAUSE_MS} ms")
        total_pause += ms
        if total_pause > MAX_TOTAL_PAUSE_MS:
            raise ScriptError("Total scripted silence exceeds 30 seconds")
        if ms:
            segments.append(Segment(pause_ms=ms))
        position = match.end()
    segments.extend(_speech_part(text[position:]))
    if not any(segment.text for segment in segments):
        raise ScriptError("Script has no spoken text")
    return segments


def _speech_part(text: str) -> list[Segment]:
    if not text.strip():
        return []
    emphases: list[str] = []

    def strip_emphasis(match: re.Match[str]) -> str:
        phrase = match.group(1).strip()
        if not phrase or "[[" in phrase or "]]" in phrase:
            raise ScriptError("Emphasis tags cannot be empty or nested")
        emphases.append(phrase)
        return match.group(1)

    clean = EMPHASIS.sub(strip_emphasis, text).strip()
    if "[[" in clean or "]]" in clean:
        raise ScriptError(
            "Unknown or unmatched script markup; use [[em]]...[[/em]] and [[pause:450]]"
        )
    return [Segment(text=clean, emphasis=tuple(emphases))] if clean else []


def encode_pcm16_wav(pcm: bytes, sample_rate: int) -> bytes:
    """Wrap mono 16-bit little-endian PCM bytes in a WAV container."""
    if len(pcm) % 2 != 0 or not pcm:
        raise ScriptError("Malformed PCM16 audio data")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm)
    return buf.getvalue()


def stitch_segments(chunks: list[tuple[bytes, int] | int]) -> tuple[bytes, int, float]:
    """Stitch (pcm16, sample_rate) audio chunks and pause_ms ints into one PCM16 buffer."""
    sample_rate = 0
    leading_pause_ms = 0
    parts: list[bytes] = []
    frames = 0

    for item in chunks:
        if isinstance(item, int):
            if item <= 0:
                continue
            if not sample_rate:
                leading_pause_ms += item
                continue
            count = round(sample_rate * item / 1000)
            parts.append(b"\x00\x00" * count)
            frames += count
            continue

        pcm, sr = item
        if sample_rate and sr != sample_rate:
            raise ScriptError("TTS model changed sample rates between segments")
        if len(pcm) % 2 != 0 or not pcm:
            raise ScriptError("TTS backend returned malformed PCM16 data")
        if not sample_rate:
            sample_rate = sr
        if leading_pause_ms:
            initial = round(sample_rate * leading_pause_ms / 1000)
            parts.append(b"\x00\x00" * initial)
            frames += initial
            leading_pause_ms = 0
        parts.append(pcm)
        frames += len(pcm) // 2

    if not sample_rate or not parts:
        raise ScriptError("No spoken audio was generated")
    return b"".join(parts), sample_rate, frames / sample_rate
