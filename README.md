# speakeasy

[![CI](https://github.com/lbarasti/speakeasy/actions/workflows/ci.yml/badge.svg)](https://github.com/lbarasti/speakeasy/actions/workflows/ci.yml)
![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Linux-lightgrey)
![Python](https://img.shields.io/badge/python-3.10--3.12-blue)
![License](https://img.shields.io/github/license/lbarasti/speakeasy)

> Running an AI coding agent, a long build, or a deploy? **Let a friendly voice notify you when a workflow needs your attention.**
> <img src="assets/icon.svg" align="right" width="180"/>

Speakeasy is a local TTS server for macOS and Linux that any tool, script, or agent can call with a single `curl`.

📢 It speaks notifications out loud so you can step away without missing a thing.

## Quick start

```bash
# 1. Start the server
uv run speakeasy

# 2. In another terminal, speak something
curl -X POST localhost:8300/notify \
  -H 'Content-Type: application/json' \
  -d '{"message": "Hello from speakeasy"}'
```

[Listen to the sample notification](https://raw.githubusercontent.com/lbarasti/speakeasy/main/assets/hello-from-speakeasy.mp3)

## Requirements

- [uv](https://docs.astral.sh/uv/) (Python package manager)
- Python 3.10–3.12
- macOS 14+ with Apple Silicon (uses Kokoro MLX and `afplay`), or Linux (uses Kokoro ONNX and `pw-play`, `paplay`, `aplay`, or `ffplay`)

## Usage

### Server mode

```bash
uv run speakeasy [options]
```

Options:
- `--personality <name>`: choose your voice
- `--port <port>`: pick the HTTP server port (default: `8300`)

### CLI mode

```bash
# Speak a message and exit
uv run speakeasy [options] "<message>"
```

Options:
- `--personality <name>`: choose your voice
- `--model <id>`: TTS model (`kokoro`, `cosyvoice3`, `audio8`)
- `--voice <id>`: saved voice profile ID (for cloning models) or Kokoro speaker ID
- `--direction <text>`: acting/delivery direction for models that support it
- `--mode <mode>`: generation mode (e.g., `directed`, `reference`)
- `--seed <int>`: deterministic seed for stochastic models
- `--speed <float>`: speech speed multiplier for models that support it
- `--library <path>`: override voice library dir (default: repo `voices/` or `SPEAKEASY_HOME`)
- `--voices`: list Kokoro preset voices and exit
- `--models`: list models, capabilities, and availability as JSON and exit
- `--out <path.wav>`: write WAV bytes to a file instead of playing audio
- `--stdout`: write WAV bytes to stdout instead of playing audio

### Voice library & optional models

```bash
# List models and capabilities (no weights loaded)
uv run speakeasy models

# Install optional CosyVoice 3 ONNX dependencies and download weights
uv sync --extra cosyvoice
uv run speakeasy setup cosyvoice3 --precision int4

# Register a clean PCM WAV reference voice (0.5-60s)
uv run speakeasy voice add narrator --sample ref.wav --transcript "Exact words spoken."

# Generate speech with CosyVoice 3 (directed or reference mode)
uv run speakeasy --model cosyvoice3 --mode directed --voice narrator \
  --direction "Calm, warm, slightly slower" --out take.wav "All systems are online."
```

`[[pause:450]]` inserts exact silence (ms) across models. Use `[[em]]word[[/em]]` only in modes that support acting direction.

### Audio8 0.1B (CPU, 44.1 kHz)

Audio8 uses a saved 0.5–30 second reference WAV and its exact transcript.
Use a voice you have permission to clone. The
[Audio8 Community License v1.0](https://huggingface.co/Edge0/audio8-TTS-0.1B-ONNX-INT8/blob/main/LICENSE)
requires a separate commercial license for entities with annual revenue of
US$2 million or more.

```bash
uv sync --extra audio8 --extra cosyvoice
uv run speakeasy setup audio8
uv run speakeasy --model audio8 --voice narrator --seed 7 \
  --out take.wav "All systems are online and ready."
```

Setup downloads the pinned [upstream runtime](https://github.com/Edge0-AI/Audio8_TTS/tree/7ccb2fa2f306de79077d1372d9ab18ab65dbe4cd/onnx_runtime_0_1b_int8)
and INT8 model (about 820 MiB including the registration encoder) into
`~/.cache/speakeasy` by default. Override the locations with
`SPEAKEASY_AUDIO8_RUNTIME` and `SPEAKEASY_AUDIO8_MODEL_DIR`. Runtime source
files must match the pinned checksums. After setup, synthesis runs offline.

The server reuses the loaded model and the most recent registration. The
first request with a voice or revised transcript takes longer. Both `/tts`
and `/notify` accept, for example:

```json
{"model":"audio8","voice":"narrator","message":"All systems are online and ready.","settings":{"seed":7,"max_new_tokens":256}}
```

`max_new_tokens` caps output frames (about 21.5 frames per second). Audio8
supports reference mode and pauses; acting direction and emphasis require
CosyVoice directed mode.

```bash
uv run speakeasy --stdout "Hello from Speakeasy" > hello.wav
uv run speakeasy --stdout "Hello from Speakeasy" | ffmpeg -i - hello.mp3
```

> [!NOTE]
> Speakeasy writes status messages to stderr, so stdout stays clean for raw audio data.

### Tuning CosyVoice on CPU

Use the server for repeated takes. It keeps the model loaded and reuses the
last reference WAV's audio features in memory, including across script pauses.
Each request still verifies the WAV checksum and generates fresh speech.

Compare thread counts on your machine using a saved voice with a transcript:

```bash
uv run --extra cosyvoice python tools/benchmark_cosyvoice.py narrator --threads 2 4 6 8
```

Each thread count starts a fresh process. Compare `load_s` separately from
`render_s` and check `audio_s` and `sha256` for output differences. Use
`--mode directed` for a reference without a transcript. To use a chosen count,
set `SPEAKEASY_COSYVOICE_THREADS` when starting the server, for example:

```bash
SPEAKEASY_COSYVOICE_THREADS=4 uv run --extra cosyvoice speakeasy
```

This setting affects only CosyVoice. Kokoro continues to use MLX on Apple
Silicon and ONNX Runtime on Linux.

## API

### `GET /models`

List registered TTS models, capabilities, settings schemas, and local availability without loading weights.

### `GET /voices` / `GET /voices/{id}` / `POST /voices` / `POST /voices/{id}/transcript` / `DELETE /voices/{id}`

Manage saved reference voice profiles stored in the repo-local `voices/` directory (gitignored; override with `SPEAKEASY_HOME` or `--library`).

- `POST /voices` accepts `multipart/form-data` with `id`, `audio` (16/24-bit PCM WAV, 0.5–60s, max 36 MiB), optional `description`, and optional `transcript`.
- `POST /voices/{id}/transcript` creates an immutable derived profile revision with an updated exact transcript.
- `DELETE /voices/{id}` moves the profile to `voices/trash/`.

### `POST /notify`

Speak a message aloud. Accepts optional multi-model fields (`model`, `voice`, `direction`, `mode`, `speed`, `language`, `settings`):

```json
{ "message": "CI passed for PR 42" }
```

```json
{
  "message": "Stay sharp [[pause:300]] [[em]]tonight[[/em]].",
  "model": "cosyvoice3",
  "voice": "kokoro_demo",
  "mode": "directed",
  "direction": "Calm, warm, slightly slower",
  "settings": { "seed": 7 }
}
```

Returns `{ "status": "ok" }` after playback completes.

### `POST /tts`

Generate WAV audio and return it in the response without playing it. Accepts the same optional fields as `/notify` (`model`, `voice`, `direction`, `mode`, `speed`, `language`, `settings`), and returns `X-Speakeasy-Model`, `X-Speakeasy-Duration`, `X-Speakeasy-Mode`, and `X-Speakeasy-Voice` headers when using the extended pipeline.

```json
{ "message": "CI passed for PR 42" }
```

Save the response to a file:

```bash
curl -X POST localhost:8300/tts \
  -H 'Content-Type: application/json' \
  -d '{"message": "Hello from Speakeasy"}' \
  -o hello.wav
```

Or pipe the WAV response into another tool:

```bash
curl -s -X POST localhost:8300/tts \
  -H 'Content-Type: application/json' \
  -d '{"message": "Hello from Speakeasy"}' \
  | ffmpeg -i - hello.mp3
```

### Claude Code integration

Add this to your Claude Code hooks config and speakeasy will announce every permission request:

```json
{
  "hooks": {
    "PermissionRequest": [
      {
        "matcher": "",
        "hooks": [
          {
            "type": "http",
            "url": "http://localhost:8300/permission",
            "timeout": 60
          }
        ]
      }
    ]
  }
}
```

> [!TIP]
> Set `ANTHROPIC_API_KEY` for LLM-powered summaries of what the tool is about to do. Without it, you get a simpler static template.

## Voices

Voice configs live in the `personalities/` folder as markdown files. You'll find a few predefined ones and it's trivial to set up your own. The following options are supported:


| Field        | Purpose                                                                                                                                     |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------- |
| **Name**     | Display name, shown at startup                                                                                                              |
| **Speaker**  | Kokoro voice ID — the prefix determines language and gender (see below)                                                                     |
| **Language** | For English voices (`af/am/bf/bm`), tunes the espeak pronunciation fallback for unknown words. Non-English voices use their own phonemizer. |
| **Speed**    | Playback speed multiplier (1.0 = normal)                                                                                                    |


Run `uv run speakeasy --voices` to list all available voice IDs.

## Keypress interrupt

While audio is playing, press any key to stop it immediately. `Ctrl-C` exits the app.

## How it works

```
                        ┌───────────────────────┐
                        │   speakeasy (Python)   │
                        │       :8300            │
                        │                        │
 POST /notify ─────────>│  ┌─────────────────┐   │
 { message: "..." }     │  │   speaker.py    │   │
                        │  │                 │   │
 POST /permission ─────>│  │ tts.py ─────┐   │   │
 { tool_name, ... }     │  │ Kokoro      │   │   │
                        │  │ MLX / ONNX  v   │   │
                        │  │ playback.py ────────>   afplay / pw-play / aplay / ffplay
                        │  └─────────────────┘   │
                        │                        │
             stdin ────>│  any key = interrupt   │
                        └───────────────────────┘
```

## Tests

```bash
uv run pytest
```

The tests mock TTS model loading, Anthropic calls, and audio playback, so they run quickly without downloading models or playing sound.

There is also an opt-in integration test that loads the real Kokoro model and verifies WAV generation. It is skipped by default:

```bash
SPEAKEASY_RUN_TTS_INTEGRATION=1 uv run pytest -m integration
```

