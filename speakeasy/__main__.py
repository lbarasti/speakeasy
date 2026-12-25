from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def _personalities_dir() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "personalities")


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _run_voice_cli(argv: list[str]) -> None:
    from .voice_library import (
        VoiceLibraryError,
        add_sample_profile,
        delete_profile,
        list_profiles,
        load_profile,
        revise_transcript,
    )

    parser = argparse.ArgumentParser(
        prog="speakeasy voice",
        description="Manage saved reference voice profiles",
    )
    parser.add_argument("--library", default=None, help="Voice library directory (default: repo voices/)")
    sub = parser.add_subparsers(dest="action", required=True)

    sub.add_parser("list", help="List saved voice profiles as JSON")

    show = sub.add_parser("show", help="Show a voice profile as JSON")
    show.add_argument("id")

    add = sub.add_parser("add", help="Register a clean PCM WAV reference voice")
    add.add_argument("id", help="Voice slug (lowercase a-z, 0-9, '-', '_')")
    add.add_argument("--sample", required=True, help="Path to 16/24-bit PCM WAV (0.5-60s)")
    add.add_argument("--description", default="", help="Voice identity notes")
    add.add_argument("--transcript", default="", help="Exact transcript of the sample WAV")

    transcript = sub.add_parser(
        "transcript",
        help="Create an immutable derived voice profile with an updated transcript",
    )
    transcript.add_argument("id", help="New voice ID")
    transcript.add_argument("--reference", required=True, help="Existing voice ID")
    transcript.add_argument("--transcript", required=True, help="Exact transcript text")

    delete = sub.add_parser("delete", help="Move a voice profile to trash/")
    delete.add_argument("id")

    args = parser.parse_args(argv)
    try:
        if args.action == "list":
            _print_json(list_profiles(args.library))
        elif args.action == "show":
            profile, _ = load_profile(args.id, args.library)
            _print_json(profile)
        elif args.action == "add":
            profile = add_sample_profile(
                args.id,
                args.sample,
                description=args.description,
                transcript=args.transcript,
                library=args.library,
            )
            _print_json(profile)
        elif args.action == "transcript":
            profile = revise_transcript(
                args.id,
                args.reference,
                args.transcript,
                library=args.library,
            )
            _print_json(profile)
        elif args.action == "delete":
            _print_json(delete_profile(args.id, args.library))
    except VoiceLibraryError as exc:
        print(f"speakeasy voice: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


def _run_setup_cli(argv: list[str]) -> None:
    from .providers.base import VoiceError
    from .providers.cosyvoice3 import COSYVOICE_PRECISIONS, download_cosyvoice3

    parser = argparse.ArgumentParser(
        prog="speakeasy setup",
        description="Download optional local TTS model weights",
    )
    parser.add_argument("model", choices=["cosyvoice3", "audio8"], help="Model to download")
    parser.add_argument(
        "--precision",
        choices=list(COSYVOICE_PRECISIONS),
        help="ONNX quantization precision (default: int4 for CosyVoice, int8 for Audio8)",
    )
    args = parser.parse_args(argv)
    try:
        if args.model == "audio8":
            from .providers.audio8 import download_audio8

            if args.precision not in (None, "int8"):
                parser.error("Audio8 only supports int8")
            precision = "int8"
            target = download_audio8()
        else:
            precision = args.precision or "int4"
            target = download_cosyvoice3(precision)
    except VoiceError as exc:
        print(f"speakeasy setup: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    _print_json({"model": args.model, "precision": precision, "path": str(target)})


def main() -> None:
    raw_argv = sys.argv[1:]
    if raw_argv and raw_argv[0] == "voice":
        _run_voice_cli(raw_argv[1:])
        return
    if raw_argv and raw_argv[0] == "models":
        from .providers import list_models

        _print_json(list_models())
        return
    if raw_argv and raw_argv[0] == "setup":
        _run_setup_cli(raw_argv[1:])
        return

    parser = argparse.ArgumentParser(
        prog="speakeasy",
        description="Minimal text-to-speech notification service with pluggable models",
    )
    parser.add_argument(
        "--personality",
        default=None,
        help="Voice name or path (default: laura)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8300")),
        help="HTTP server port (default: 8300)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available personalities and exit",
    )
    parser.add_argument(
        "--models",
        action="store_true",
        help="List available TTS models, capabilities, and status as JSON and exit",
    )
    parser.add_argument(
        "--voices",
        action="store_true",
        help="List available Kokoro voice IDs and exit",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="TTS model ID (e.g., kokoro, cosyvoice3, audio8)",
    )
    parser.add_argument(
        "--voice",
        default=None,
        help="Saved voice profile ID (for cloning models) or Kokoro speaker ID",
    )
    parser.add_argument(
        "--direction",
        default="",
        help="Acting/delivery direction for models that support it",
    )
    parser.add_argument(
        "--mode",
        default=None,
        help="Model generation mode (e.g., directed, reference)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for stochastic models",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=None,
        help="Speech speed multiplier for models that support it",
    )
    parser.add_argument(
        "--library",
        default=None,
        help="Voice library directory (default: repo voices/ or SPEAKEASY_HOME)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Write synthesized WAV audio to a file instead of playing it",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="Write synthesized WAV audio to stdout instead of playing it.",
    )
    parser.add_argument(
        "text",
        nargs="*",
        help="Text to speak or synthesize. If omitted, starts the server.",
    )

    args = parser.parse_args()
    personalities_dir = _personalities_dir()

    if args.models:
        from .providers import list_models

        _print_json(list_models())
        return

    from speakeasy.personality import list_personalities, load_personality, resolve_personality

    text = " ".join(args.text).strip() if args.text else ""

    if args.list:
        from speakeasy.console import console

        names = list_personalities(personalities_dir)
        console.print("Available personalities:", ", ".join(names))
        return

    if args.voices:
        from speakeasy.console import console
        from speakeasy.tts import list_voices, load_model

        load_model()
        console.print("Available voices:", ", ".join(list_voices()))
        return

    if args.stdout and not text:
        parser.error("--stdout requires text to synthesize")
    if args.out and not text:
        parser.error("--out requires text to synthesize")

    uses_extended = any(
        (
            args.model is not None and args.model != "kokoro",
            args.voice is not None,
            bool(args.direction.strip()),
            args.mode is not None,
            args.seed is not None,
            args.speed is not None,
            "[[" in text,
        )
    )
    settings: dict[str, object] = {}
    if args.seed is not None:
        settings["seed"] = args.seed

    if text and uses_extended:
        from speakeasy.engine import synthesize_speech
        from speakeasy.providers import VoiceError

        if args.model in (None, "kokoro"):
            load_personality(resolve_personality(args.personality, personalities_dir))

        try:
            wav_data, _ = synthesize_speech(
                text,
                model=args.model,
                voice=args.voice,
                direction=args.direction,
                mode=args.mode,
                speed=args.speed,
                settings=settings,
                library=args.library,
            )
        except VoiceError as exc:
            print(f"speakeasy: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc

        if args.out:
            out_path = Path(args.out).expanduser()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(wav_data)
            return
        if args.stdout:
            try:
                sys.stdout.buffer.write(wav_data)
            except BrokenPipeError:
                return
            return
        from speakeasy.playback import play_audio

        play_audio(wav_data)
        return

    personality_path = resolve_personality(args.personality, personalities_dir)
    personality = load_personality(personality_path)

    from speakeasy.console import dim, info

    info(f"Personality: {personality.name} ({personality.speaker}, {personality.language}, {personality.speed}x)")

    from speakeasy.tts import load_model

    load_model()

    if args.stdout or args.out:
        from speakeasy.markdown import strip_markdown
        from speakeasy.tts import synthesize

        wav_data = synthesize(
            text=strip_markdown(text),
            speaker=personality.speaker,
            speed=personality.speed,
            language=personality.language,
        )
        if args.out:
            out_path = Path(args.out).expanduser()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(wav_data)
            return
        try:
            sys.stdout.buffer.write(wav_data)
        except BrokenPipeError:
            return
        return

    if text:
        from speakeasy.speaker import speak

        speak(text)
        return

    # Server mode
    from speakeasy.interrupt import start_interrupt_listener
    from speakeasy.speaker import interrupt

    available = list_personalities(personalities_dir)
    dim(f"Available: {', '.join(available)}  [--personality <name>]")

    start_interrupt_listener(interrupt)

    from speakeasy.server import create_app
    import uvicorn

    app = create_app(library=args.library)
    info(f"Listening on http://localhost:{args.port}")
    dim("Press any key to interrupt playback. Ctrl-C to quit.\n")

    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
