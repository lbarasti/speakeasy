from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import uuid
import wave

SLUG = re.compile(r"[a-z][a-z0-9_-]{0,63}\Z")
SHA256_HEX = re.compile(r"[0-9a-f]{64}\Z")


class VoiceLibraryError(Exception):
    """Recoverable error when reading or modifying saved voice profiles."""


def default_library_dir() -> Path:
    env = os.environ.get("SPEAKEASY_HOME")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parent.parent / "voices"


def resolve_library_dir(library: str | Path | None = None) -> Path:
    if library is None:
        return default_library_dir()
    return Path(library).expanduser().resolve()


def check_voice_id(value: str) -> str:
    if value == "trash":
        raise VoiceLibraryError("Voice ID 'trash' is reserved")
    if not SLUG.fullmatch(value):
        raise VoiceLibraryError(
            "Voice IDs must be lowercase: a-z, 0-9, '-' or '_', start with a letter, max 64 chars"
        )
    return value


def _profile_dir(root: Path, voice_id: str) -> Path:
    return root / check_voice_id(voice_id)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_reference_wav(path: Path) -> float:
    if not path.is_file():
        raise VoiceLibraryError(f"Reference audio not found: {path}")
    if path.suffix.lower() != ".wav":
        raise VoiceLibraryError(
            "Reference must be a PCM WAV. Convert with: "
            "ffmpeg -i input.mp3 -ac 1 -ar 24000 -c:a pcm_s16le ref.wav"
        )
    try:
        with wave.open(str(path), "rb") as reader:
            if (
                reader.getcomptype() != "NONE"
                or reader.getsampwidth() not in (2, 3)
                or reader.getnchannels() not in (1, 2)
            ):
                raise VoiceLibraryError(
                    "Reference must be 16/24-bit PCM WAV with 1 or 2 channels"
                )
            if not 16000 <= reader.getframerate() <= 96000:
                raise VoiceLibraryError("Reference sample rate must be 16-96 kHz")
            seconds = reader.getnframes() / reader.getframerate()
            if not 0.5 <= seconds <= 60:
                raise VoiceLibraryError(
                    "Reference WAV must be 0.5-60 seconds long (5-15s of clean speech works best)"
                )
            remaining = reader.getnframes()
            frame_size = reader.getnchannels() * reader.getsampwidth()
            while remaining:
                count = min(remaining, 65536)
                if len(reader.readframes(count)) != count * frame_size:
                    raise VoiceLibraryError(f"Reference WAV contains truncated audio: {path}")
                remaining -= count
    except (wave.Error, EOFError) as exc:
        raise VoiceLibraryError(f"Invalid WAV file: {path} ({exc})") from exc
    return seconds


def load_profile(voice_id: str, library: str | Path | None = None) -> tuple[dict[str, object], Path]:
    root = resolve_library_dir(library)
    folder = _profile_dir(root, voice_id)
    metadata = folder / "profile.json"
    try:
        profile = json.loads(metadata.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise VoiceLibraryError(f"Unknown voice '{voice_id}'.") from exc
    except (ValueError, OSError) as exc:
        raise VoiceLibraryError(f"Cannot read voice profile '{voice_id}': {exc}") from exc

    if (
        not isinstance(profile, dict)
        or profile.get("id") != voice_id
        or type(profile.get("schema_version")) is not int
        or profile["schema_version"] != 1
        or profile.get("kind") not in ("sample", "designed", "derived")
        or (profile.get("reference_text") is not None and not isinstance(profile["reference_text"], str))
        or not isinstance(profile.get("description"), str)
        or not isinstance(profile.get("model"), str)
        or not isinstance(profile.get("reference_sha256"), str)
        or not SHA256_HEX.fullmatch(profile["reference_sha256"])
    ):
        raise VoiceLibraryError(f"Voice profile '{voice_id}' has incompatible metadata")

    audio = folder / "reference.wav"
    validate_reference_wav(audio)
    if sha256_file(audio) != profile["reference_sha256"]:
        raise VoiceLibraryError(
            f"Reference WAV checksum mismatch for '{voice_id}'; create a new profile instead"
        )
    return profile, audio


def list_profiles(library: str | Path | None = None) -> list[dict[str, object]]:
    root = resolve_library_dir(library)
    if not root.exists():
        return []
    profiles: list[dict[str, object]] = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.name == "trash" or not SLUG.fullmatch(folder.name):
            continue
        if not (folder / "profile.json").is_file():
            continue
        profile, _ = load_profile(folder.name, root)
        profiles.append(profile)
    return profiles


def add_sample_profile(
    voice_id: str,
    sample_path: str | Path,
    *,
    description: str = "",
    transcript: str | None = None,
    library: str | Path | None = None,
    model: str = "sample",
    kind: str = "sample",
    source_voice: str | None = None,
) -> dict[str, object]:
    root = resolve_library_dir(library)
    folder = _profile_dir(root, voice_id)
    if folder.exists():
        raise VoiceLibraryError(
            f"Voice '{voice_id}' already exists. Choose a new ID to preserve existing voices."
        )
    source = Path(sample_path).expanduser().resolve()
    seconds = validate_reference_wav(source)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".voice-tmp-", dir=root) as tmp_dir:
        tmp = Path(tmp_dir)
        reference = tmp / "reference.wav"
        shutil.copyfile(source, reference)
        profile: dict[str, object] = {
            "schema_version": 1,
            "id": voice_id,
            "kind": kind,
            "description": description.strip(),
            "model": model,
            "source_voice": source_voice,
            "reference_text": transcript.strip() if transcript is not None else "",
            "reference_sha256": sha256_file(reference),
            "reference_seconds": round(seconds, 3),
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        (tmp / "profile.json").write_text(
            json.dumps(profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        if folder.exists():
            raise VoiceLibraryError(f"Voice '{voice_id}' was created concurrently.")
        os.rename(tmp, folder)
    return profile


def add_sample_bytes(
    voice_id: str,
    wav_bytes: bytes,
    *,
    description: str = "",
    transcript: str | None = None,
    library: str | Path | None = None,
) -> dict[str, object]:
    if not wav_bytes:
        raise VoiceLibraryError("Uploaded audio is empty")
    with tempfile.TemporaryDirectory(prefix="speakeasy-upload-") as tmp_dir:
        wav_path = Path(tmp_dir) / "reference.wav"
        wav_path.write_bytes(wav_bytes)
        return add_sample_profile(
            voice_id,
            wav_path,
            description=description,
            transcript=transcript,
            library=library,
        )


def revise_transcript(
    new_voice_id: str,
    reference_voice_id: str,
    transcript: str,
    library: str | Path | None = None,
) -> dict[str, object]:
    text = transcript.strip()
    if not text or len(text) > 10000:
        raise VoiceLibraryError("Supply the exact reference transcript (1-10000 characters)")
    root = resolve_library_dir(library)
    profile, reference = load_profile(reference_voice_id, root)
    folder = _profile_dir(root, new_voice_id)
    if folder.exists():
        raise VoiceLibraryError(f"Voice '{new_voice_id}' already exists.")
    with tempfile.TemporaryDirectory(prefix=".voice-tmp-", dir=root) as tmp_dir:
        tmp = Path(tmp_dir)
        shutil.copyfile(reference, tmp / "reference.wav")
        revised = {
            **profile,
            "id": new_voice_id,
            "kind": "derived",
            "source_voice": profile["id"],
            "reference_text": text,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        (tmp / "profile.json").write_text(
            json.dumps(revised, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        os.rename(tmp, folder)
    return revised


def delete_profile(voice_id: str, library: str | Path | None = None) -> dict[str, str]:
    root = resolve_library_dir(library)
    folder = _profile_dir(root, voice_id)
    if folder.is_symlink():
        raise VoiceLibraryError("Cannot delete a linked voice folder")
    if not folder.is_dir():
        raise VoiceLibraryError(f"Unknown voice '{voice_id}'.")
    trash = root / "trash"
    trash.mkdir(parents=True, exist_ok=True)
    destination = trash / f"{voice_id}-{uuid.uuid4().hex}"
    os.rename(folder, destination)
    return {"deleted": voice_id, "trash": str(destination)}
