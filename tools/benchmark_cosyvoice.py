"""Compare CosyVoice thread counts in fresh processes using one saved voice."""

import argparse
import json
import os
import subprocess
import sys
from time import perf_counter


def measure(args: argparse.Namespace) -> None:
    from speakeasy.engine import synthesize_speech
    from speakeasy.providers import get_provider

    start = perf_counter()
    get_provider("cosyvoice3")
    load_seconds = perf_counter() - start
    for take in range(args.runs):
        start = perf_counter()
        _, meta = synthesize_speech(
            args.text,
            model="cosyvoice3",
            mode=args.mode,
            voice=args.voice,
            settings={"seed": 7},
        )
        elapsed = perf_counter() - start
        print(json.dumps({
            "threads": args.threads[0],
            "load_s": round(load_seconds, 3),
            "take": take + 1,
            "render_s": round(elapsed, 3),
            "audio_s": meta["seconds"],
            "sha256": meta["sha256"],
        }), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("voice")
    parser.add_argument("--text", default="All systems are online and ready.")
    parser.add_argument("--mode", choices=["reference", "directed"], default="reference")
    parser.add_argument("--threads", nargs="+", type=int, default=[2, 4, 6, 8])
    parser.add_argument("--runs", type=int, default=2)
    args = parser.parse_args()
    if min(args.threads) < 1 or args.runs < 1:
        parser.error("Thread and run counts must be positive")

    # ONNX sessions own their thread pools. Release each model before loading the next.
    if len(args.threads) == 1:
        os.environ["SPEAKEASY_COSYVOICE_THREADS"] = str(args.threads[0])
        measure(args)
        return
    for count in args.threads:
        subprocess.run([
            sys.executable, __file__, args.voice, "--text", args.text,
            "--mode", args.mode, "--runs", str(args.runs), "--threads", str(count),
        ], check=True)


if __name__ == "__main__":
    main()
