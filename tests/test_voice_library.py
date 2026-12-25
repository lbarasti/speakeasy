import io
from pathlib import Path
import wave

import pytest

from speakeasy.voice_library import (
    VoiceLibraryError,
    add_sample_bytes,
    add_sample_profile,
    delete_profile,
    list_profiles,
    load_profile,
    revise_transcript,
)


def _make_wav(seconds: float = 1.0, sample_rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    frames = int(seconds * sample_rate)
    with wave.open(buf, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(b"\x00\x00" * frames)
    return buf.getvalue()


def test_add_list_show_revise_delete_profile(tmp_path: Path) -> None:
    sample = tmp_path / "sample.wav"
    sample.write_bytes(_make_wav(1.5))
    library = tmp_path / "voices"

    created = add_sample_profile(
        "laura_ref",
        sample,
        description="Warm conversational",
        transcript="Hello there.",
        library=library,
    )
    assert created["id"] == "laura_ref"
    assert created["kind"] == "sample"
    assert created["reference_seconds"] == 1.5

    listed = list_profiles(library)
    assert [item["id"] for item in listed] == ["laura_ref"]

    loaded, audio_path = load_profile("laura_ref", library)
    assert loaded["reference_text"] == "Hello there."
    assert audio_path.is_file()

    revised = revise_transcript(
        "laura_ref_v2",
        "laura_ref",
        "Hello there, friend.",
        library=library,
    )
    assert revised["kind"] == "derived"
    assert revised["source_voice"] == "laura_ref"
    assert revised["reference_text"] == "Hello there, friend."

    deleted = delete_profile("laura_ref", library)
    assert deleted["deleted"] == "laura_ref"
    assert Path(deleted["trash"]).is_dir()
    assert [item["id"] for item in list_profiles(library)] == ["laura_ref_v2"]


def test_add_sample_bytes_and_checksum_validation(tmp_path: Path) -> None:
    library = tmp_path / "voices"
    add_sample_bytes("speaker_a", _make_wav(1.0), library=library)

    # Duplicate rejected
    with pytest.raises(VoiceLibraryError, match="already exists"):
        add_sample_bytes("speaker_a", _make_wav(1.0), library=library)

    # Tampered reference WAV detected by SHA-256 check
    wav_file = library / "speaker_a" / "reference.wav"
    wav_file.write_bytes(_make_wav(1.1))
    with pytest.raises(VoiceLibraryError, match="checksum mismatch"):
        load_profile("speaker_a", library)


@pytest.mark.parametrize("voice_id", ["Bad", "1abc", "a/b", "", "trash"])
def test_rejects_invalid_voice_id(tmp_path: Path, voice_id: str) -> None:
    with pytest.raises(VoiceLibraryError):
        add_sample_bytes(voice_id, _make_wav(1.0), library=tmp_path / "voices")


def test_rejects_too_short_wav(tmp_path: Path) -> None:
    with pytest.raises(VoiceLibraryError, match="0.5-60 seconds"):
        add_sample_bytes("short", _make_wav(0.1), library=tmp_path / "voices")
