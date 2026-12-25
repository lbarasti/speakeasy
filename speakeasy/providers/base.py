from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Protocol


class VoiceError(Exception):
    """Recoverable voice input, configuration, or inference error."""


@dataclass(frozen=True)
class Capabilities:
    preset_voices: bool = False
    reference_cloning: bool = False
    reference_transcript: bool = False
    voice_design: bool = False
    acting_direction: bool = False

    def to_dict(self) -> dict[str, bool]:
        return {
            "presetVoices": self.preset_voices,
            "referenceCloning": self.reference_cloning,
            "referenceTranscript": self.reference_transcript,
            "voiceDesign": self.voice_design,
            "actingDirection": self.acting_direction,
        }


@dataclass(frozen=True)
class SettingRule:
    label: str
    default: int | float
    min: int | float
    max: int | float
    step: int | float = 1

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "default": self.default,
            "min": self.min,
            "max": self.max,
            "step": self.step,
        }


@dataclass(frozen=True)
class ModeSpec:
    label: str
    capabilities: dict[str, bool] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    capabilities: Capabilities
    settings: dict[str, SettingRule] = field(default_factory=dict)
    default_mode: str | None = None
    modes: dict[str, ModeSpec] = field(default_factory=dict)
    reference_max_seconds: float | None = None
    description: str = ""
    license: str = ""

    def resolve_mode(self, mode: str | None = None) -> tuple[str | None, Capabilities]:
        selected = mode if mode is not None else self.default_mode
        if selected is None:
            return None, self.capabilities
        if selected not in self.modes:
            raise VoiceError(
                f"Unknown mode '{selected}' for {self.label}. "
                f"Available: {', '.join(sorted(self.modes))}"
            )
        overrides = self.modes[selected].capabilities
        caps = Capabilities(
            preset_voices=overrides.get("preset_voices", self.capabilities.preset_voices),
            reference_cloning=overrides.get(
                "reference_cloning", self.capabilities.reference_cloning
            ),
            reference_transcript=overrides.get(
                "reference_transcript", self.capabilities.reference_transcript
            ),
            voice_design=overrides.get("voice_design", self.capabilities.voice_design),
            acting_direction=overrides.get(
                "acting_direction", self.capabilities.acting_direction
            ),
        )
        return selected, caps

    def to_dict(
        self,
        *,
        available: bool,
        unavailable_reason: str | None = None,
    ) -> dict[str, object]:
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "license": self.license,
            "available": available,
            "unavailableReason": unavailable_reason,
            "capabilities": self.capabilities.to_dict(),
            "defaultMode": self.default_mode,
            "modes": {
                key: {"label": value.label, "capabilities": value.capabilities}
                for key, value in self.modes.items()
            },
            "settings": {key: rule.to_dict() for key, rule in self.settings.items()},
            "limits": (
                {"referenceSeconds": self.reference_max_seconds}
                if self.reference_max_seconds is not None
                else {}
            ),
        }


@dataclass(frozen=True)
class GenerationRequest:
    text: str
    reference: Path | None = None
    transcript: str = ""
    direction: str = ""
    speaker: str = ""
    language: str = "american"
    speed: float = 1.0
    settings: dict[str, int | float] = field(default_factory=dict)
    reference_seconds: float = 0.0
    mode: str | None = None
    reference_sha256: str | None = None


class Provider(Protocol):
    def render(self, request: GenerationRequest) -> tuple[bytes, int]: ...

    def list_voices(self) -> list[str]: ...


def validate_settings(
    spec: ModelSpec, supplied: dict[str, object] | None
) -> dict[str, int | float]:
    if supplied is None:
        supplied = {}
    if not isinstance(supplied, dict):
        raise VoiceError("Model settings must be an object")
    unknown = set(supplied.keys()) - set(spec.settings.keys())
    if unknown:
        raise VoiceError(
            f"Unsupported settings for {spec.label}: {', '.join(sorted(unknown))}"
        )
    result: dict[str, int | float] = {}
    for key, rule in spec.settings.items():
        value = supplied.get(key, rule.default)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not (rule.min <= value <= rule.max)
            or (rule.step == 1 and int(value) != value)
        ):
            raise VoiceError(f"{key} must be between {rule.min} and {rule.max}")
        result[key] = int(value) if rule.step == 1 else float(value)
    return result


def validate_request(
    spec: ModelSpec,
    caps: Capabilities,
    *,
    reference: Path | None,
    transcript: str,
    direction: str,
    reference_seconds: float = 0.0,
    emphasis: bool = False,
) -> None:
    if reference is not None and not caps.reference_cloning:
        raise VoiceError(f"{spec.label} does not support reference voice cloning")
    if caps.reference_cloning and reference is None:
        raise VoiceError(f"{spec.label} requires a saved reference voice (--voice <id>)")
    if reference is not None and caps.reference_transcript and not transcript.strip():
        raise VoiceError(
            f"{spec.label} requires the exact reference transcript for the selected voice"
        )
    if (
        spec.reference_max_seconds is not None
        and reference is not None
        and reference_seconds > spec.reference_max_seconds
    ):
        raise VoiceError(
            f"{spec.label} requires a reference WAV of at most {spec.reference_max_seconds:g}s"
        )
    if (direction.strip() or emphasis) and not caps.acting_direction:
        raise VoiceError(
            f"{spec.label} does not support acting direction or [[em]] emphasis markup"
        )


def build_direction(
    profile_description: str,
    take_direction: str,
    emphasis: tuple[str, ...] = (),
) -> str:
    parts: list[str] = []
    if profile_description.strip():
        parts.append(f"Vocal identity: {profile_description.strip()}")
    if take_direction.strip():
        parts.append(f"Performance direction: {take_direction.strip()}")
    if emphasis:
        words = "; ".join(repr(word) for word in emphasis)
        parts.append(f"Emphasize these exact words without adding words: {words}")
    return ". ".join(parts)
