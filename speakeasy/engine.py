from __future__ import annotations

import hashlib
from pathlib import Path
import secrets

from .markdown import strip_markdown
from .personality import get_personality
from .providers import (
    DEFAULT_MODEL,
    GenerationRequest,
    VoiceError,
    build_direction,
    get_model_spec,
    get_provider,
    validate_request,
    validate_settings,
)
from .script import ScriptError, encode_pcm16_wav, parse_script, stitch_segments
from .voice_library import VoiceLibraryError, load_profile


def _cosyvoice_instruction(direction: str) -> str:
    if not direction.strip():
        return ""
    return f"Keep the reference speaker's voice and accent. {direction.strip()}"


def synthesize_speech(
    text: str,
    *,
    model: str | None = None,
    voice: str | None = None,
    direction: str = "",
    mode: str | None = None,
    speed: float | None = None,
    language: str | None = None,
    settings: dict[str, object] | None = None,
    library: str | Path | None = None,
    plain_text: bool = False,
) -> tuple[bytes, dict[str, object]]:
    """Synthesize speech across any registered provider, returning (wav_bytes, metadata)."""
    clean_text = text.strip() if plain_text else strip_markdown(text).strip()
    if not clean_text:
        raise VoiceError("Empty message")

    try:
        segments = parse_script(clean_text)
    except ScriptError as exc:
        raise VoiceError(str(exc)) from exc

    spec = get_model_spec(model or DEFAULT_MODEL)
    resolved_mode, caps = spec.resolve_mode(mode)
    merged_settings: dict[str, object] = dict(settings or {})
    if speed is not None and "speed" in spec.settings and "speed" not in merged_settings:
        merged_settings["speed"] = speed
    profile: dict[str, object] | None = None
    reference: Path | None = None
    reference_seconds = 0.0
    transcript = ""
    profile_description = ""
    speaker = ""
    resolved_language = language or "american"

    if caps.reference_cloning:
        if not voice:
            raise VoiceError(f"{spec.label} requires a saved voice ID (voice / --voice)")
        try:
            profile, reference = load_profile(voice, library)
        except VoiceLibraryError as exc:
            raise VoiceError(str(exc)) from exc
        transcript = str(profile.get("reference_text") or "")
        profile_description = str(profile.get("description") or "")
        reference_seconds = float(profile.get("reference_seconds") or 0.0)
    else:
        try:
            personality = get_personality()
        except RuntimeError:
            personality = None
        speaker = voice or (personality.speaker if personality else "af_heart")
        resolved_language = language or (personality.language if personality else "american")
        if "speed" in spec.settings and personality is not None:
            merged_settings.setdefault("speed", personality.speed)

    validated_settings = validate_settings(spec, merged_settings)
    resolved_speed = float(validated_settings.get("speed", 1.0))
    if validated_settings.get("seed") == -1:
        validated_settings["seed"] = secrets.randbelow(2147483648)

    validate_request(
        spec,
        caps,
        reference=reference,
        transcript=transcript,
        direction=direction,
        reference_seconds=reference_seconds,
        emphasis=any(seg.emphasis for seg in segments),
    )

    provider = get_provider(spec.id)
    chunks: list[tuple[bytes, int] | int] = []
    for segment in segments:
        if segment.pause_ms:
            chunks.append(segment.pause_ms)
        if not segment.text:
            continue
        effective_direction = ""
        if caps.acting_direction:
            raw_direction = build_direction(profile_description, direction, segment.emphasis)
            effective_direction = (
                _cosyvoice_instruction(raw_direction)
                if spec.id == "cosyvoice3"
                else raw_direction
            )
        pcm, sr = provider.render(
            GenerationRequest(
                text=segment.text,
                reference=reference,
                transcript=transcript,
                direction=effective_direction,
                speaker=speaker,
                language=resolved_language,
                speed=resolved_speed,
                settings=validated_settings,
                reference_seconds=reference_seconds,
                mode=resolved_mode,
                reference_sha256=str(profile["reference_sha256"]) if profile else None,
            )
        )
        chunks.append((pcm, sr))

    try:
        pcm_all, sample_rate, duration = stitch_segments(chunks)
        wav_bytes = encode_pcm16_wav(pcm_all, sample_rate)
    except ScriptError as exc:
        raise VoiceError(str(exc)) from exc

    meta: dict[str, object] = {
        "model": spec.id,
        "mode": resolved_mode,
        "voice": voice if caps.reference_cloning else speaker,
        "direction": direction if caps.acting_direction else "",
        "settings": validated_settings,
        "sample_rate": sample_rate,
        "seconds": round(duration, 3),
        "sha256": hashlib.sha256(wav_bytes).hexdigest(),
    }
    if profile is not None:
        meta["reference_sha256"] = profile["reference_sha256"]
    return wav_bytes, meta
