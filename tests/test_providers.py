import io
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import json
from pathlib import Path
import sys
import wave

from fastapi.testclient import TestClient
import pytest

from speakeasy import __main__ as cli
from speakeasy import engine, personality, server
from speakeasy.providers import (
    GenerationRequest,
    VoiceError,
    catalogue,
    get_model_spec,
    validate_request,
    validate_settings,
)
from speakeasy.voice_library import add_sample_bytes


def _make_wav(seconds: float = 1.0, sample_rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    frames = int(seconds * sample_rate)
    with wave.open(buf, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(b"\x01\x00" * frames)
    return buf.getvalue()


def test_model_catalogue_and_mode_resolution() -> None:
    models = catalogue.list_models()
    ids = [item["id"] for item in models]
    assert ids == ["kokoro", "cosyvoice3", "audio8"]

    cosy = get_model_spec("cosyvoice3")
    mode, caps = cosy.resolve_mode("directed")
    assert mode == "directed"
    assert caps.acting_direction is True
    assert caps.reference_transcript is False

    mode, caps = cosy.resolve_mode("reference")
    assert mode == "reference"
    assert caps.acting_direction is False
    assert caps.reference_transcript is True


@pytest.mark.parametrize("endpoint", ["/notify", "/tts"])
def test_health_during_inference(monkeypatch, endpoint):
    started, release = Event(), Event()

    def block(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return b"RIFF", {"model": "kokoro", "seconds": 1}

    monkeypatch.setattr(server, "speak", block)
    monkeypatch.setattr(server, "synthesize_speech", block)
    with TestClient(server.create_app()) as client, ThreadPoolExecutor(2) as pool:
        pending = pool.submit(client.post, endpoint, json={"message": "Hi", "model": "kokoro"})
        try:
            assert started.wait(2)
            assert pool.submit(client.get, "/health").result(timeout=2).status_code == 200
        finally:
            release.set()
        assert pending.result().status_code == 200


def test_upload_size_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 100)
    client = TestClient(server.create_app(str(tmp_path)))
    response = client.post("/voices", data={"id": "hero"}, files={"audio": _make_wav()})
    assert response.status_code == 413
    assert not list(tmp_path.iterdir())


def test_extended_personality_and_speed(monkeypatch, tmp_path):
    profile = tmp_path / "custom.md"
    profile.write_text("## Speaker\nbf_emma\n## Language\nbritish\n## Speed\n1.2")
    monkeypatch.setattr(personality, "_active", None)
    requests = []

    class Capture:
        def render(self, request):
            requests.append(request)
            return bytes(240), 24000

    monkeypatch.setattr(engine, "get_provider", lambda model: Capture())
    monkeypatch.setattr(sys, "argv", [
        "speakeasy", "--personality", str(profile), "--out", str(tmp_path / "out.wav"),
        "Hi [[pause:100]]",
    ])
    cli.main()
    assert requests[0].speaker == "bf_emma"
    assert requests[0].language == "british"
    assert requests[0].speed == 1.2
    engine.synthesize_speech("Hi", settings={"speed": 0.8})
    assert requests[-1].speed == requests[-1].settings["speed"] == 0.8


def test_validate_settings_and_request() -> None:
    cosy = get_model_spec("cosyvoice3")
    assert validate_settings(cosy, {"seed": 42}) == {"seed": 42, "top_p": 0.8, "top_k": 25}
    with pytest.raises(VoiceError, match="Unsupported settings"):
        validate_settings(cosy, {"unknown": 1})

    _, ref_caps = cosy.resolve_mode("reference")
    with pytest.raises(VoiceError, match="exact reference transcript"):
        validate_request(
            cosy,
            ref_caps,
            reference=Path("/tmp/ref.wav"),
            transcript="",
            direction="",
            reference_seconds=2.0,
        )
    with pytest.raises(VoiceError, match="does not support acting direction"):
        validate_request(
            cosy,
            ref_caps,
            reference=Path("/tmp/ref.wav"),
            transcript="hello",
            direction="whispering",
            reference_seconds=2.0,
        )


def test_engine_synthesize_speech_with_mock_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = tmp_path / "voices"
    add_sample_bytes("narrator", _make_wav(1.5), description="Calm low", library=library)
    captured: list[GenerationRequest] = []

    class FakeProvider:
        def list_voices(self) -> list[str]:
            return []

        def render(self, request: GenerationRequest) -> tuple[bytes, int]:
            captured.append(request)
            return b"\x00\x00" * 240, 24000

    monkeypatch.setattr(engine, "get_provider", lambda model_id: FakeProvider())

    wav_bytes, meta = engine.synthesize_speech(
        "Hello [[pause:100]] [[em]]world[[/em]]",
        model="cosyvoice3",
        voice="narrator",
        direction="warm and slow",
        settings={"seed": 7},
        library=library,
    )
    assert wav_bytes[:4] == b"RIFF"
    assert meta["model"] == "cosyvoice3"
    assert meta["mode"] == "directed"
    assert meta["voice"] == "narrator"
    assert meta["settings"] == {"seed": 7, "top_p": 0.8, "top_k": 25}
    assert len(captured) == 2
    assert captured[0].reference_sha256 == captured[1].reference_sha256 == meta["reference_sha256"]
    assert captured[0].text == "Hello"
    assert "Keep the reference speaker's voice and accent." in captured[0].direction
    assert "Vocal identity: Calm low" in captured[0].direction
    assert "Performance direction: warm and slow" in captured[0].direction
    assert "Emphasize" in captured[1].direction


def test_server_models_voices_and_extended_tts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = tmp_path / "voices"
    client = TestClient(server.create_app(library=str(library)))

    models_resp = client.get("/models")
    assert models_resp.status_code == 200
    assert [m["id"] for m in models_resp.json()["models"]] == ["kokoro", "cosyvoice3", "audio8"]

    # Upload a voice profile
    upload = client.post(
        "/voices",
        data={"id": "hero", "description": "Dry noir", "transcript": "Rain on the dock."},
        files={"audio": ("ref.wav", _make_wav(1.2), "audio/wav")},
    )
    assert upload.status_code == 201
    assert upload.json()["id"] == "hero"

    # List & inspect
    assert [v["id"] for v in client.get("/voices").json()["voices"]] == ["hero"]
    assert client.get("/voices/hero").status_code == 200
    assert client.get("/voices/missing").status_code == 404

    # Revise transcript
    rev = client.post(
        "/voices/hero/transcript",
        json={"id": "hero_v2", "transcript": "Rain on the docks tonight."},
    )
    assert rev.status_code == 201
    assert rev.json()["source_voice"] == "hero"

    # Extended /tts
    def fake_synth(text: str, **kwargs: object) -> tuple[bytes, dict[str, object]]:
        assert kwargs["model"] == "cosyvoice3"
        assert kwargs["voice"] == "hero"
        assert kwargs["direction"] == "deadpan"
        return b"RIFFfake", {
            "model": "cosyvoice3",
            "mode": "directed",
            "voice": "hero",
            "seconds": 0.5,
        }

    monkeypatch.setattr(server, "synthesize_speech", fake_synth)
    tts_resp = client.post(
        "/tts",
        json={
            "message": "Stay sharp.",
            "model": "cosyvoice3",
            "voice": "hero",
            "direction": "deadpan",
        },
    )
    assert tts_resp.status_code == 200
    assert tts_resp.headers["x-speakeasy-model"] == "cosyvoice3"
    assert tts_resp.headers["x-speakeasy-mode"] == "directed"
    assert tts_resp.headers["x-speakeasy-voice"] == "hero"

    # Delete
    assert client.delete("/voices/hero").status_code == 200
    assert client.get("/voices/hero").status_code == 404


def test_cli_models_and_voice_subcommands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sample = tmp_path / "ref.wav"
    sample.write_bytes(_make_wav(1.0))
    library = str(tmp_path / "voices")

    monkeypatch.setattr(sys, "argv", ["speakeasy", "models"])
    cli.main()
    models = json.loads(capsys.readouterr().out)
    assert [m["id"] for m in models] == ["kokoro", "cosyvoice3", "audio8"]

    monkeypatch.setattr(
        sys,
        "argv",
        ["speakeasy", "voice", "--library", library, "add", "eli", "--sample", str(sample), "--transcript", "Hey."],
    )
    cli.main()
    created = json.loads(capsys.readouterr().out)
    assert created["id"] == "eli"

    monkeypatch.setattr(sys, "argv", ["speakeasy", "voice", "--library", library, "list"])
    cli.main()
    assert [v["id"] for v in json.loads(capsys.readouterr().out)] == ["eli"]
