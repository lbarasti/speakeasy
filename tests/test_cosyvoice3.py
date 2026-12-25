from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from speakeasy.providers import GenerationRequest, VoiceError
from speakeasy.providers.cosyvoice3 import CosyVoice3Provider, _thread_count


def test_thread_override(monkeypatch):
    monkeypatch.setenv("SPEAKEASY_COSYVOICE_THREADS", "3")
    assert _thread_count() == 3
    for value in ("0", "-1", "six"):
        monkeypatch.setenv("SPEAKEASY_COSYVOICE_THREADS", value)
        with pytest.raises(VoiceError, match="positive integer"):
            _thread_count()


def test_reuse_only_verified_reference_features(monkeypatch):
    # Skip loading the ONNX sessions; exercise the real render orchestration.
    provider = CosyVoice3Provider.__new__(CosyVoice3Provider)
    prepare = Mock(return_value=([1], np.zeros((1, 2, 80)), np.zeros((1, 192))))
    monkeypatch.setattr(provider, "_prepare_reference", prepare)
    monkeypatch.setattr(provider, "_ids", lambda text: [1])
    lm = Mock(return_value=[2])
    monkeypatch.setattr(provider, "_lm", lm)
    monkeypatch.setattr(provider, "_token2wav", lambda *args: np.ones(100))

    def render(path, digest, text):
        provider.render(GenerationRequest(
            text=text, reference=Path(path), reference_sha256=digest,
        ))

    render("original.wav", "a" * 64, "First")
    render("revision.wav", "a" * 64, "Second")
    assert prepare.call_count == 1
    assert lm.call_count == 2
    render("original.wav", "b" * 64, "Changed")
    assert prepare.call_count == 2
    render("original.wav", None, "Unverified")
    render("original.wav", None, "Unverified again")
    assert prepare.call_count == 4
