import os
import signal
import threading

import pytest

from speakeasy import playback


def test_play_audio_ignores_tiny_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(playback.subprocess, "Popen", lambda cmd: calls.append(cmd))

    playback.play_audio(b"short")

    assert calls == []


def test_play_audio_ignores_pre_cancelled_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []
    cancel = threading.Event()
    cancel.set()
    monkeypatch.setattr(playback.subprocess, "Popen", lambda cmd: calls.append(cmd))

    playback.play_audio(b"x" * 200, cancel=cancel)

    assert calls == []


def test_playback_command_uses_afplay_on_macos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(playback.sys, "platform", "darwin")

    assert playback._playback_command("/tmp/test.wav") == ["afplay", "/tmp/test.wav"]


def test_playback_command_prefers_pw_play_on_linux(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(playback.sys, "platform", "linux")
    available = {
        "pw-play": "/usr/bin/pw-play",
        "aplay": "/usr/bin/aplay",
    }
    monkeypatch.setattr(playback.shutil, "which", available.get)

    assert playback._playback_command("/tmp/test.wav") == [
        "/usr/bin/pw-play",
        "/tmp/test.wav",
    ]


def test_playback_command_falls_back_to_aplay_and_ffplay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(playback.sys, "platform", "linux")
    monkeypatch.setattr(
        playback.shutil,
        "which",
        lambda name: "/usr/bin/aplay" if name == "aplay" else None,
    )
    assert playback._playback_command("/tmp/test.wav") == [
        "/usr/bin/aplay",
        "-q",
        "/tmp/test.wav",
    ]

    monkeypatch.setattr(
        playback.shutil,
        "which",
        lambda name: "/usr/bin/ffplay" if name == "ffplay" else None,
    )
    assert playback._playback_command("/tmp/test.wav") == [
        "/usr/bin/ffplay",
        "-nodisp",
        "-autoexit",
        "-loglevel",
        "quiet",
        "/tmp/test.wav",
    ]


def test_playback_command_returns_none_when_no_player_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(playback.sys, "platform", "linux")
    monkeypatch.setattr(playback.shutil, "which", lambda _: None)

    assert playback._playback_command("/tmp/test.wav") is None


def test_play_audio_writes_and_deletes_temp_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temp_paths: list[str] = []

    class CompletedProcess:
        returncode = 0

        def __init__(self, cmd: list[str]) -> None:
            temp_paths.append(cmd[-1])

        def poll(self) -> int:
            return 0

    monkeypatch.setattr(
        playback, "_playback_command", lambda path: ["fake-player", path]
    )
    monkeypatch.setattr(playback.subprocess, "Popen", CompletedProcess)

    playback.play_audio(b"x" * 200)

    assert len(temp_paths) == 1
    assert not os.path.exists(temp_paths[0])


def test_play_audio_reports_error_when_no_player_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    errors: list[str] = []
    temp_paths: list[str] = []
    real_mkstemp = playback.tempfile.mkstemp

    def track_mkstemp(*args: object, **kwargs: object) -> tuple[int, str]:
        fd, path = real_mkstemp(*args, **kwargs)  # type: ignore[arg-type]
        temp_paths.append(path)
        return fd, path

    monkeypatch.setattr(playback.tempfile, "mkstemp", track_mkstemp)
    monkeypatch.setattr(playback, "_playback_command", lambda _: None)
    monkeypatch.setattr(playback, "error", errors.append)

    playback.play_audio(b"x" * 200)

    assert len(errors) == 1
    assert "No supported audio player found" in errors[0]
    assert len(temp_paths) == 1
    assert not os.path.exists(temp_paths[0])


def test_play_audio_kills_process_when_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancel = threading.Event()
    sent_signals: list[signal.Signals] = []

    class RunningProcess:
        returncode = None

        def __init__(self, cmd: list[str]) -> None:
            self.cmd = cmd

        def poll(self) -> None:
            return None

        def send_signal(self, sig: signal.Signals) -> None:
            sent_signals.append(sig)
            self.returncode = -9

        def wait(self) -> None:
            return None

    monkeypatch.setattr(
        playback, "_playback_command", lambda path: ["fake-player", path]
    )
    monkeypatch.setattr(playback.subprocess, "Popen", RunningProcess)
    monkeypatch.setattr(playback.time, "sleep", lambda _: cancel.set())

    playback.play_audio(b"x" * 200, cancel=cancel)

    assert sent_signals == [signal.SIGKILL]
