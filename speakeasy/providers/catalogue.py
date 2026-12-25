from __future__ import annotations

from collections.abc import Callable
import threading

from .audio8 import AUDIO8_SPEC, Audio8Provider, check_audio8_availability
from .base import ModelSpec, Provider, VoiceError
from .cosyvoice3 import COSYVOICE3_SPEC, CosyVoice3Provider, check_cosyvoice3_availability
from .kokoro import KOKORO_SPEC, KokoroProvider

DEFAULT_MODEL = "kokoro"

_SPECS: dict[str, ModelSpec] = {
    KOKORO_SPEC.id: KOKORO_SPEC,
    COSYVOICE3_SPEC.id: COSYVOICE3_SPEC,
    AUDIO8_SPEC.id: AUDIO8_SPEC,
}

_CHECKERS: dict[str, Callable[[], str | None]] = {
    "kokoro": lambda: None,
    "cosyvoice3": check_cosyvoice3_availability,
    "audio8": check_audio8_availability,
}

_FACTORIES: dict[str, Callable[[], Provider]] = {
    "kokoro": KokoroProvider,
    "cosyvoice3": CosyVoice3Provider,
    "audio8": Audio8Provider,
}

_instances: dict[str, Provider] = {}
_lock = threading.Lock()


def get_model_spec(model_id: str | None = None) -> ModelSpec:
    chosen = model_id or DEFAULT_MODEL
    if chosen not in _SPECS:
        raise VoiceError(
            f"Unknown model '{chosen}'. Available: {', '.join(sorted(_SPECS))}"
        )
    return _SPECS[chosen]


def list_models() -> list[dict[str, object]]:
    """Return model capabilities and availability without loading weights."""
    result: list[dict[str, object]] = []
    for model_id, spec in _SPECS.items():
        reason = _CHECKERS[model_id]()
        result.append(spec.to_dict(available=reason is None, unavailable_reason=reason))
    return result


def get_provider(model_id: str | None = None) -> Provider:
    chosen = get_model_spec(model_id).id
    with _lock:
        if chosen not in _instances:
            _instances[chosen] = _FACTORIES[chosen]()
        return _instances[chosen]


def clear_providers() -> None:
    with _lock:
        _instances.clear()
