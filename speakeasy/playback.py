from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

from .console import error


def _playback_command(wav_path: str) -> list[str] | None:
    if sys.platform == "darwin":
        return ["afplay", wav_path]

    candidates = (
        ("pw-play", [wav_path]),
        ("paplay", [wav_path]),
        ("aplay", ["-q", wav_path]),
        ("ffplay", ["-nodisp", "-autoexit", "-loglevel", "quiet", wav_path]),
    )
    for binary, args in candidates:
        path = shutil.which(binary)
        if path is not None:
            return [path, *args]

    return None


def play_audio(
    wav_data: bytes,
    cancel: threading.Event | None = None,
) -> None:
    if len(wav_data) < 100:
        return
    if cancel is not None and cancel.is_set():
        return

    fd, tmp_path = tempfile.mkstemp(suffix=".wav", prefix="speakeasy-")
    try:
        os.write(fd, wav_data)
        os.close(fd)

        cmd = _playback_command(tmp_path)
        if cmd is None:
            error(
                "No supported audio player found. "
                "Install one of: pw-play, paplay, aplay, or ffplay."
            )
            return

        proc = subprocess.Popen(cmd)

        while proc.poll() is None:
            if cancel is not None and cancel.is_set():
                proc.send_signal(signal.SIGKILL)
                proc.wait()
                return
            time.sleep(0.05)

        if proc.returncode != 0:
            error(f"Playback failed with exit code {proc.returncode}")
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
