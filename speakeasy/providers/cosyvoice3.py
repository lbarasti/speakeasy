from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
import secrets
import wave

import numpy as np

from ..console import dim
from .base import (
    Capabilities,
    GenerationRequest,
    ModeSpec,
    ModelSpec,
    SettingRule,
    VoiceError,
)

COSYVOICE_REPO = "moonbox-dev/Fun-CosyVoice3-0.5B-2512-ONNX"
COSYVOICE_PRECISIONS = ("int4", "int8", "fp16")
COSYVOICE_SR = 24000
_SOS, _TASK, _SPEECH_VOCAB = 6561, 6563, 6561
_PROMPT_PREFIX = "You are a helpful assistant.<|endofprompt|>"
_SILENT_TOKENS = {1, 2, 28, 29, 55, 248, 494, 2241, 2242, 2322, 2323}

_REQUIRED_FILES = (
    "campplus.onnx",
    "decoder.onnx",
    "decoder.onnx.data",
    "f0_predictor.npz",
    "flow_encoder.onnx",
    "flow_estimator.onnx",
    "flow_noise.npy",
    "hift.onnx",
    "lm_head.onnx",
    "mel80_24k.npy",
    "speech_embed.onnx",
    "speech_tokenizer_v3.onnx",
    "text_embed.onnx",
    "tokenizer.json",
    "whisper_mel128.npy",
)

COSYVOICE3_SPEC = ModelSpec(
    id="cosyvoice3",
    label="CosyVoice 3 (0.5B ONNX)",
    description=(
        "Multilingual zero-shot voice cloning with acting direction "
        "(emotion, pace, volume, dialect) via ONNX Runtime."
    ),
    license="Apache-2.0",
    capabilities=Capabilities(
        preset_voices=False,
        reference_cloning=True,
        reference_transcript=False,
        voice_design=False,
        acting_direction=True,
    ),
    default_mode="directed",
    modes={
        "directed": ModeSpec(
            label="Directed performance",
            capabilities={
                "acting_direction": True,
                "reference_transcript": False,
            },
        ),
        "reference": ModeSpec(
            label="Reference performance",
            capabilities={
                "acting_direction": False,
                "reference_transcript": True,
            },
        ),
    },
    settings={
        "seed": SettingRule(
            label="Seed (-1 for a new take)",
            default=-1,
            min=-1,
            max=2147483647,
            step=1,
        ),
        "top_p": SettingRule(
            label="Top-p nucleus sampling",
            default=0.8,
            min=0.1,
            max=1.0,
            step=0.05,
        ),
        "top_k": SettingRule(
            label="Top-k sampling",
            default=25,
            min=1,
            max=100,
            step=1,
        ),
    },
    reference_max_seconds=30.0,
)


def _thread_count() -> int:
    value = os.environ.get("SPEAKEASY_COSYVOICE_THREADS")
    if value is None:
        return min(os.cpu_count() or 4, 8)
    try:
        count = int(value)
    except ValueError as exc:
        raise VoiceError("SPEAKEASY_COSYVOICE_THREADS must be a positive integer") from exc
    if count < 1:
        raise VoiceError("SPEAKEASY_COSYVOICE_THREADS must be a positive integer")
    return count


def _precision() -> str:
    value = os.environ.get("SPEAKEASY_COSYVOICE_PRECISION", "int4").strip().lower()
    if value not in COSYVOICE_PRECISIONS:
        return "int4"
    return value


def cosyvoice_model_dir(precision: str | None = None) -> Path:
    env = os.environ.get("SPEAKEASY_COSYVOICE_DIR")
    if env:
        return Path(env).expanduser().resolve()
    chosen = precision or _precision()
    cache_home = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return Path(cache_home) / "speakeasy" / "cosyvoice3-onnx" / chosen


def download_cosyvoice3(precision: str = "int4") -> Path:
    if precision not in COSYVOICE_PRECISIONS:
        raise VoiceError(
            f"Unknown CosyVoice 3 precision '{precision}'. "
            f"Choose one of: {', '.join(COSYVOICE_PRECISIONS)}"
        )
    from huggingface_hub import snapshot_download

    target = cosyvoice_model_dir(precision)
    target.parent.mkdir(parents=True, exist_ok=True)
    dim(f"Downloading {COSYVOICE_REPO} ({precision}) to {target}...")
    snapshot_download(
        repo_id=COSYVOICE_REPO,
        allow_patterns=[f"{precision}/*"],
        local_dir=str(target.parent),
    )
    return target


def check_cosyvoice3_availability() -> str | None:
    if importlib.util.find_spec("onnxruntime") is None:
        return (
            "Missing onnxruntime. Install with: uv pip install -e '.[cosyvoice]' "
            "(or uv sync --extra cosyvoice)."
        )
    if importlib.util.find_spec("tokenizers") is None:
        return (
            "Missing tokenizers. Install with: uv pip install -e '.[cosyvoice]' "
            "(or uv sync --extra cosyvoice)."
        )
    model_dir = cosyvoice_model_dir()
    missing = [name for name in _REQUIRED_FILES if not (model_dir / name).is_file()]
    if missing:
        return (
            f"CosyVoice 3 ONNX weights missing under {model_dir} "
            f"({len(missing)} file(s) missing). Run: speakeasy setup cosyvoice3"
        )
    return None


def _read_wav_mono_float32(path: Path) -> tuple[np.ndarray, int]:
    try:
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return data.mean(axis=1), int(sr)
    except ImportError:
        with wave.open(str(path), "rb") as reader:
            channels = reader.getnchannels()
            width = reader.getsampwidth()
            sr = reader.getframerate()
            raw = reader.readframes(reader.getnframes())
        if width == 2:
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            signed = (
                b[:, 0].astype(np.int32)
                | (b[:, 1].astype(np.int32) << 8)
                | (b[:, 2].astype(np.int8).astype(np.int32) << 16)
            )
            samples = signed.astype(np.float32) / 8388608.0
        else:
            raise VoiceError("Unsupported reference WAV bit depth")
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1)
        return samples, sr


# -- Signal processing (matching Fun-CosyVoice3-0.5B-2512-ONNX / torchaudio) --------


def _resample(x: np.ndarray, orig: int, new: int, lowpass_filter_width: int = 6, rolloff: float = 0.99) -> np.ndarray:
    g = math.gcd(int(orig), int(new))
    o, n = int(orig) // g, int(new) // g
    if o == n:
        return np.asarray(x, np.float32)
    base = min(o, n) * rolloff
    width = math.ceil(lowpass_filter_width * o / base)
    idx = np.arange(-width, width + o, dtype=np.float64)[None, :] / o
    t = (np.arange(0, -n, -1, dtype=np.float64)[:, None] / n + idx) * base
    t = np.clip(t, -lowpass_filter_width, lowpass_filter_width)
    win = np.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t = t * math.pi
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(t == 0, 1.0, np.sin(t) / t)
    k = (k * win * base / o).astype(np.float32)
    xp = np.pad(np.asarray(x, np.float32), (width, width + o))
    frames = np.lib.stride_tricks.sliding_window_view(xp, k.shape[1])[::o]
    y = (frames @ k.T).reshape(-1)
    return y[: math.ceil(n * len(x) / o)].astype(np.float32)


def _kaldi_fbank(wav16: np.ndarray) -> np.ndarray:
    x = np.asarray(wav16, np.float64)
    fl, fs, nfft = 400, 160, 512
    n = 1 + (len(x) - fl) // fs
    idx = np.arange(fl)[None, :] + fs * np.arange(n)[:, None]
    f = x[idx]
    f = f - f.mean(1, keepdims=True)
    f = np.concatenate([f[:, :1] - 0.97 * f[:, :1], f[:, 1:] - 0.97 * f[:, :-1]], 1)
    win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(fl) / (fl - 1))) ** 0.85
    p = np.abs(np.fft.rfft(f * win, nfft, axis=1)) ** 2
    mel = lambda hz: 1127.0 * np.log(1.0 + hz / 700.0)
    centers = np.linspace(mel(20.0), mel(8000.0), 82)
    fft_mel = mel(np.arange(nfft // 2) * 16000.0 / nfft)
    bank = np.zeros((80, nfft // 2 + 1))
    for m in range(80):
        lo, center, hi = centers[m], centers[m + 1], centers[m + 2]
        up, down = (fft_mel - lo) / (center - lo), (hi - fft_mel) / (hi - center)
        bank[m, : nfft // 2] = np.maximum(0, np.minimum(up, down))
    return np.log(np.maximum(p @ bank.T, np.finfo(np.float32).eps)).astype(np.float32)


def _whisper_mel(wav16: np.ndarray, filters: np.ndarray) -> np.ndarray:
    x = np.pad(np.asarray(wav16, np.float32), (200, 200), mode="reflect")
    win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)).astype(np.float32)
    n = 1 + (len(x) - 400) // 160
    idx = np.arange(400)[None, :] + 160 * np.arange(n)[:, None]
    s = np.fft.rfft(x[idx] * win, axis=1)[:-1]
    p = (s.real.astype(np.float64) ** 2 + s.imag.astype(np.float64) ** 2).astype(np.float32)
    log = np.log10(np.maximum(filters @ p.T, 1e-10))
    log = np.maximum(log, log.max() - 8.0)
    return ((log + 4.0) / 4.0)[None].astype(np.float32)


def _matcha_mel(wav24: np.ndarray, basis: np.ndarray) -> np.ndarray:
    x = np.pad(np.asarray(wav24, np.float32), (720, 720), mode="reflect")
    win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(1920) / 1920)).astype(np.float32)
    n = 1 + (len(x) - 1920) // 480
    idx = np.arange(1920)[None, :] + 480 * np.arange(n)[:, None]
    s = np.fft.rfft(x[idx] * win, axis=1)
    mag = np.sqrt(s.real.astype(np.float64) ** 2 + s.imag.astype(np.float64) ** 2 + 1e-9).astype(np.float32)
    return np.log(np.maximum(basis @ mag.T, 1e-5)).T[None].astype(np.float32)


def _conv1d(x: np.ndarray, w: np.ndarray, b: np.ndarray, pad: int, left: bool) -> np.ndarray:
    x = np.pad(x, ((0, 0), (pad, 0) if left else (0, pad)))
    v = np.lib.stride_tricks.sliding_window_view(x, w.shape[2], axis=1)
    return np.einsum("ock,ctk->ot", w, v, optimize=True) + b[:, None]


def _f0_predict(mel: np.ndarray, params: dict[str, np.ndarray]) -> np.ndarray:
    x = np.asarray(mel, np.float64)[0]
    for i in range(5):
        pad, left = params[f"pad{i}"]
        x = _conv1d(x, params[f"w{i}"], params[f"b{i}"], int(pad), bool(left))
        x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
    return np.abs(params["cw"] @ x + params["cb"][:, None])[0][None]


def _ras_sampling(
    logits: np.ndarray,
    decoded: list[int],
    rng: np.random.Generator,
    *,
    top_p: float = 0.8,
    top_k: int = 25,
    win_size: int = 10,
    tau_r: float = 0.1,
) -> int:
    p = np.exp(logits - logits.max())
    p /= p.sum()
    order = np.argsort(-p, kind="stable")
    probs: list[float] = []
    ids: list[int] = []
    cum = 0.0
    for i in order:
        if cum < top_p and len(probs) < top_k:
            cum += float(p[i])
            probs.append(float(p[i]))
            ids.append(int(i))
        else:
            break
    probs_arr = np.array(probs, np.float64)
    top = int(ids[rng.choice(len(ids), p=probs_arr / probs_arr.sum())])
    if sum(1 for t in decoded[-win_size:] if t == top) >= win_size * tau_r:
        adjusted = logits.copy()
        adjusted[top] = -np.inf
        q = np.exp(adjusted - adjusted[np.isfinite(adjusted)].max())
        q /= q.sum()
        top = int(rng.choice(len(q), p=q))
    return top


_ReferenceFeatures = tuple[list[int], np.ndarray, np.ndarray]


class CosyVoice3Provider:
    """Apache-2.0 ONNX Runtime provider for Fun-CosyVoice3-0.5B-2512."""

    _last_reference: tuple[str, _ReferenceFeatures] | None = None

    def __init__(self, model_dir: Path | None = None) -> None:
        problem = check_cosyvoice3_availability() if model_dir is None else None
        if problem:
            raise VoiceError(problem)

        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = model_dir or cosyvoice_model_dir()
        device = os.environ.get("SPEAKEASY_COSYVOICE_DEVICE", "cpu").strip().lower()
        threads = _thread_count()

        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.noise = np.load(folder / "flow_noise.npy")
        self.f0p = dict(np.load(folder / "f0_predictor.npz"))
        self.wmel = np.load(folder / "whisper_mel128.npy")
        self.mel80 = np.load(folder / "mel80_24k.npy")

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        prov = (
            ["CPUExecutionProvider"]
            if device == "cpu"
            else [
                (
                    "CUDAExecutionProvider",
                    {
                        "arena_extend_strategy": "kSameAsRequested",
                        "enable_skip_layer_norm_strict_mode": "1",
                    },
                ),
                "CPUExecutionProvider",
            ]
        )
        cpu = ["CPUExecutionProvider"]
        names = {
            "campplus": cpu,
            "speech_tokenizer_v3": cpu,
            "flow_estimator": prov,
            "text_embed": prov,
            "speech_embed": prov,
            "lm_head": prov,
            "decoder": prov,
            "flow_encoder": prov,
            "hift": prov,
        }
        dim(f"Loading CosyVoice 3 ONNX ({folder.name}, device={device}, threads={threads})...")
        self.sessions = {
            name: ort.InferenceSession(str(folder / f"{name}.onnx"), so, providers=pv)
            for name, pv in names.items()
        }
        self.ort = ort
        self.cuda = "CUDAExecutionProvider" in self.sessions["decoder"].get_providers()
        self.run_opts = ort.RunOptions()
        if self.cuda:
            self.run_opts.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")

        decoder = self.sessions["decoder"]
        inputs = {item.name: item for item in decoder.get_inputs()}
        self.past_names = [name for name in inputs if name.startswith("past_key_values.")]
        pk = inputs[self.past_names[0]]
        self.kvh, self.hd = pk.shape[1], pk.shape[3]
        self.kv_dt = np.float16 if "float16" in pk.type else np.float32
        self.e_dt = np.float16 if "float16" in inputs["inputs_embeds"].type else np.float32
        self.out_names = [item.name for item in decoder.get_outputs()]

    def list_voices(self) -> list[str]:
        return []

    def _run(self, name: str, **feeds: np.ndarray) -> list[np.ndarray]:
        use_opts = self.cuda and name not in ("campplus", "speech_tokenizer_v3")
        return self.sessions[name].run(None, feeds, self.run_opts if use_opts else None)

    def _ids(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def _step(
        self, x: np.ndarray, total: int, past: dict[str, object]
    ) -> tuple[np.ndarray, dict[str, object]]:
        if not self.cuda:
            res = self.sessions["decoder"].run(
                None,
                {
                    "inputs_embeds": x.astype(self.e_dt)[None],
                    "attention_mask": np.ones((1, total), np.int64),
                    **past,
                },
            )
            out = dict(zip(self.out_names, res))
            return out["hidden_states"][0, -1].astype(np.float32), {
                name.replace("present", "past_key_values"): out[name]
                for name in self.out_names
                if name.startswith("present")
            }

        ort = self.ort
        io = self.sessions["decoder"].io_binding()
        io.bind_ortvalue_input(
            "inputs_embeds",
            ort.OrtValue.ortvalue_from_numpy(
                np.ascontiguousarray(x.astype(self.e_dt)[None]), "cuda", 0
            ),
        )
        io.bind_cpu_input("attention_mask", np.ones((1, total), np.int64))
        for name, value in past.items():
            io.bind_ortvalue_input(name, value)
        for name in self.out_names:
            io.bind_output(name, "cuda", 0) if name.startswith("present") else io.bind_output(name, "cpu")
        self.sessions["decoder"].run_with_iobinding(io, self.run_opts)
        outs = dict(zip(self.out_names, io.get_outputs()))
        return outs["hidden_states"].numpy()[0, -1].astype(np.float32), {
            name.replace("present", "past_key_values"): outs[name]
            for name in self.out_names
            if name.startswith("present")
        }

    def _lm(
        self,
        text_ids: list[int],
        prompt_ids: list[int],
        prompt_tokens: list[int],
        rng: np.random.Generator,
        *,
        top_p: float,
        top_k: int,
    ) -> list[int]:
        semb = lambda t: self._run("speech_embed", input_ids=np.asarray(t, np.int64).reshape(1, -1))[0][0].astype(np.float32)
        temb = self._run("text_embed", input_ids=np.asarray(prompt_ids + text_ids, np.int64)[None])[0][0].astype(np.float32)
        speech_prompt = (
            semb(prompt_tokens)
            if prompt_tokens
            else np.zeros((0, temb.shape[1]), np.float32)
        )
        x = np.concatenate([semb([_SOS]), temb, semb([_TASK]), speech_prompt], 0)
        min_len, max_len = int(len(text_ids) * 2), int(len(text_ids) * 20)
        zero = np.zeros((1, self.kvh, 0, self.hd), self.kv_dt)
        past: dict[str, object] = {
            name: (self.ort.OrtValue.ortvalue_from_numpy(zero, "cuda", 0) if self.cuda else zero)
            for name in self.past_names
        }
        out: list[int] = []
        total = len(x)
        for i in range(max_len):
            h, past = self._step(x, total, past)
            logits = self._run("lm_head", hidden=h[None])[0][0].astype(np.float64)
            logits = logits - (logits.max() + np.log(np.exp(logits - logits.max()).sum()))
            if i < min_len:
                logits[_SPEECH_VOCAB] = -np.inf
            token = _ras_sampling(logits, out, rng, top_p=top_p, top_k=top_k)
            if _SPEECH_VOCAB <= token < _SPEECH_VOCAB + 200:
                break
            out.append(token)
            x, total = semb([token]), total + 1
        return out

    def _token2wav(
        self,
        tokens: list[int],
        prompt_tokens: list[int],
        prompt_feat: np.ndarray,
        xvec: np.ndarray,
    ) -> np.ndarray:
        tok = np.asarray(list(prompt_tokens) + list(tokens), np.int64)[None]
        mu, spks = self._run("flow_encoder", token=tok, embedding=xvec.astype(np.float32))
        total_frames, prompt_frames = mu.shape[2], prompt_feat.shape[1]
        cond = np.zeros((1, 80, total_frames), np.float32)
        cond[:, :, :prompt_frames] = prompt_feat[0].T
        x = self.noise[:, :, :total_frames].astype(np.float32)
        t_span = 1 - np.cos(np.linspace(0, 1, 11, dtype=np.float32) * 0.5 * np.pi)
        t, dt = t_span[0], t_span[1] - t_span[0]
        mask = np.ones((2, 1, total_frames), np.float32)
        mu_in = np.concatenate([mu, np.zeros_like(mu)], 0)
        sp_in = np.concatenate([spks, np.zeros_like(spks)], 0)
        cond_in = np.concatenate([cond, np.zeros_like(cond)], 0)
        for step in range(1, len(t_span)):
            d = self._run(
                "flow_estimator",
                x=np.concatenate([x, x], 0),
                mask=mask,
                mu=mu_in,
                t=np.array([t, t], np.float32),
                spks=sp_in,
                cond=cond_in,
            )[0]
            x = (x + dt * (1.7 * d[:1] - 0.7 * d[1:])).astype(np.float32)
            t = t + dt
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t
        mel = x[:, :, prompt_frames:]
        f0 = _f0_predict(mel, self.f0p).astype(np.float32)
        return self._run("hift", mel=np.ascontiguousarray(mel), f0=f0)[0][0]

    def _prepare_reference(self, path: Path) -> _ReferenceFeatures:
        ref_wav, ref_sr = _read_wav_mono_float32(path)
        if len(ref_wav) / ref_sr > 30.0:
            raise VoiceError("CosyVoice 3 reference audio must be at most 30 seconds")

        w16 = _resample(ref_wav, ref_sr, 16000)
        w24 = _resample(ref_wav, ref_sr, COSYVOICE_SR)
        feat = _matcha_mel(w24, self.mel80)
        wm = _whisper_mel(w16, self.wmel)
        tokens = self._run(
            "speech_tokenizer_v3",
            feats=wm,
            feats_length=np.array([wm.shape[2]], np.int32),
        )[0].ravel()
        n = min(feat.shape[1] // 2, len(tokens))
        feat, tokens = feat[:, : 2 * n], tokens[:n].tolist()
        fb = _kaldi_fbank(w16)
        xvec = self._run("campplus", input=(fb - fb.mean(0, keepdims=True))[None])[0].reshape(1, -1)
        return tokens, feat, xvec

    def render(self, request: GenerationRequest) -> tuple[bytes, int]:
        if request.reference is None:
            raise VoiceError("CosyVoice 3 requires a saved reference voice (--voice <id>)")
        mode = request.mode or "directed"
        seed = int(request.settings.get("seed", -1))
        if seed < 0:
            seed = secrets.randbelow(2147483648)
        top_p = float(request.settings.get("top_p", 0.8))
        top_k = int(request.settings.get("top_k", 25))
        rng = np.random.default_rng(seed)

        # The library verifies the WAV digest on each request. Reuse only the
        # audio features; transcript, direction and sampling remain per take.
        digest = request.reference_sha256
        cached = self._last_reference
        if digest and cached and cached[0] == digest:
            features = cached[1]
        else:
            features = self._prepare_reference(request.reference)
            if digest:
                self._last_reference = (digest, features)
        tokens, feat, xvec = features

        if mode == "reference":
            if not request.transcript.strip():
                raise VoiceError("CosyVoice 3 reference mode requires the exact transcript")
            prompt_ids = self._ids(_PROMPT_PREFIX + request.transcript.strip())
            lm_prompt_tokens = tokens
        else:
            direction = request.direction.strip()
            instruct = (
                f"You are a helpful assistant. {direction}<|endofprompt|>"
                if direction
                else _PROMPT_PREFIX
            )
            prompt_ids = self._ids(instruct)
            lm_prompt_tokens = []

        out = self._lm(
            self._ids(request.text),
            prompt_ids,
            lm_prompt_tokens,
            rng,
            top_p=top_p,
            top_k=top_k,
        )
        kept: list[int] = []
        silent_run = 0
        for token in out:
            silent_run = silent_run + 1 if token in _SILENT_TOKENS else 0
            if silent_run <= 5:
                kept.append(token)
        if not kept:
            raise VoiceError("CosyVoice 3 generated no audio tokens")

        audio = self._token2wav(kept, tokens, feat, xvec).astype(np.float32)
        if audio.size == 0 or not np.isfinite(audio).all():
            raise VoiceError("CosyVoice 3 returned empty or non-finite audio")
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        return pcm, COSYVOICE_SR
