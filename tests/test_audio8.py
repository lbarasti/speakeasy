import hashlib
import os
from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from speakeasy import __main__ as cli
from speakeasy.providers import GenerationRequest, VoiceError
from speakeasy.providers import audio8


def test_x86_sessions_use_precise_quantization(monkeypatch):
    ort = Mock()
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    audio8._x86_session(Path("slow.onnx"), threads=5)
    options = ort.InferenceSession.call_args.kwargs["sess_options"]
    options.add_session_config_entry.assert_called_once_with("session.x64quantprecision", "1")
    assert options.intra_op_num_threads == 5


@pytest.mark.integration
@pytest.mark.skipif(not os.getenv("SPEAKEASY_AUDIO8_TEST_VOICE"), reason="Set SPEAKEASY_AUDIO8_TEST_VOICE to a saved voice ID")
def test_live_audio8():
    from speakeasy.engine import synthesize_speech

    wav, meta = synthesize_speech(
        "All systems are online and ready.", model="audio8",
        voice=os.environ["SPEAKEASY_AUDIO8_TEST_VOICE"], settings={"seed": 7},
    )
    assert meta["sample_rate"] == 44100
    assert meta["seconds"] > 0.5
    assert np.std(np.frombuffer(wav[44:], dtype="<i2")) > 50


def test_setup_audio8(monkeypatch, tmp_path, capsys):
    download = Mock(return_value=tmp_path)
    monkeypatch.setattr(audio8, "download_audio8", download)
    monkeypatch.setattr(sys, "argv", ["speakeasy", "setup", "audio8"])
    cli.main()
    download.assert_called_once_with()
    assert '"precision": "int8"' in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["speakeasy", "setup", "audio8", "--precision", "int4"])
    with pytest.raises(SystemExit):
        cli.main()
    download.assert_called_once_with()


def test_audio8_availability_requires_registration(monkeypatch, tmp_path):
    monkeypatch.setattr(audio8, "_dependencies", lambda: None)
    monkeypatch.setenv("SPEAKEASY_AUDIO8_RUNTIME", str(tmp_path))
    monkeypatch.setenv("SPEAKEASY_AUDIO8_MODEL_DIR", str(tmp_path))
    package = tmp_path / "arktts_runtime"
    package.mkdir()
    monkeypatch.setattr(audio8, "_SOURCES", {"runtime.py": hashlib.sha256(b"test").hexdigest()})
    (package / "runtime.py").write_bytes(b"test")
    for name in audio8._FILES:
        file = tmp_path / name
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(b"x")
    assert audio8.check_audio8_availability() is None
    (tmp_path / "registration/codec_encoder_fp16.onnx.data").unlink()
    assert "codec_encoder" in audio8.check_audio8_availability()
    (package / "runtime.py").write_bytes(b"changed")
    assert "incompatible" in audio8.check_audio8_availability()


def test_audio8_registration_and_synthesis(monkeypatch, tmp_path: Path):
    runtime = Mock(manifest={"model_fingerprint": "test", "sample_rate": 44100})
    runtime.synthesize.return_value = np.full(22050, 0.5, dtype=np.float32), None
    registration = Mock()
    monkeypatch.setattr(audio8, "check_audio8_availability", lambda: None)
    monkeypatch.setattr(audio8, "_load_runtime", lambda: (Mock(return_value=runtime), Mock(return_value=registration)))
    provider = audio8.Audio8Provider()
    sample = tmp_path / "sample.wav"
    sample.write_bytes(b"original")

    def render(transcript="Hello", digest=None):
        return provider.render(GenerationRequest(
            text="Goodbye", reference=sample, transcript=transcript, reference_sha256=digest,
            settings={"seed": 7, "max_new_tokens": 128},
        ))

    pcm, rate = render()
    assert rate == 44100 and len(pcm) == 44100
    render()
    assert registration.register.call_count == 1
    runtime.synthesize.assert_called_with(text="Goodbye", voice="current", seed=7, max_new_tokens=128)
    render("Corrected")
    sample.write_bytes(b"replacement")
    render("Corrected")
    assert registration.register.call_count == 3
    with pytest.raises(VoiceError, match="checksum"):
        render(digest="wrong")
    with pytest.raises(VoiceError, match="transcript"):
        render("")
    runtime.synthesize.return_value = np.zeros(4096), None
    with pytest.raises(VoiceError, match="audio"):
        render()
