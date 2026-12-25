from __future__ import annotations

import asyncio
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from .console import log
from .engine import synthesize_speech
from .markdown import strip_markdown
from .permission import PermissionRequest, handle_permission
from .personality import get_personality
from .providers import VoiceError, list_models
from .speaker import speak
from .tts import list_voices as list_kokoro_voices
from .tts import synthesize
from .voice_library import (
    VoiceLibraryError,
    add_sample_bytes,
    delete_profile,
    list_profiles,
    load_profile,
    revise_transcript,
)


# Covers 60s of 96 kHz stereo PCM24 plus container overhead.
MAX_UPLOAD_BYTES = 36 * 1024 * 1024


class NotifyRequest(BaseModel):
    message: str
    model: str | None = None
    voice: str | None = None
    direction: str = ""
    mode: str | None = None
    speed: float | None = None
    language: str | None = None
    settings: dict[str, Any] = Field(default_factory=dict)


class TranscriptRevisionRequest(BaseModel):
    id: str
    transcript: str


def _uses_extended(req: NotifyRequest) -> bool:
    return any(
        (
            req.model is not None,
            req.voice is not None,
            bool(req.direction.strip()),
            req.mode is not None,
            req.speed is not None,
            req.language is not None,
            bool(req.settings),
            "[[" in req.message,
        )
    )


def create_app(library: str | None = None) -> FastAPI:
    app = FastAPI(title="speakeasy")
    # Share one inference slot across requests without blocking the event loop.
    inference = asyncio.Lock()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/models")
    async def models() -> dict[str, object]:
        return {"models": list_models()}

    @app.get("/voices")
    def voices(include_presets: bool = False) -> dict[str, object]:
        try:
            saved = list_profiles(library)
        except VoiceLibraryError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        payload: dict[str, object] = {"voices": saved}
        if include_presets:
            try:
                payload["presets"] = {"kokoro": list_kokoro_voices()}
            except RuntimeError:
                payload["presets"] = {"kokoro": []}
        return payload

    @app.get("/voices/{voice_id}")
    def voice_detail(voice_id: str) -> dict[str, object]:
        try:
            profile, _ = load_profile(voice_id, library)
        except VoiceLibraryError as exc:
            status = 404 if "Unknown voice" in str(exc) else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc
        return profile

    @app.post("/voices", status_code=201)
    def create_voice(
        id: str = Form(...),
        audio: UploadFile = File(...),
        description: str = Form(""),
        transcript: str = Form(""),
    ) -> dict[str, object]:
        if audio.size is not None and audio.size > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Audio exceeds 36 MiB")
        data = audio.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Audio exceeds 36 MiB")
        try:
            return add_sample_bytes(
                id.strip(),
                data,
                description=description,
                transcript=transcript,
                library=library,
            )
        except VoiceLibraryError as exc:
            status = 409 if "already exists" in str(exc) else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc

    @app.post("/voices/{voice_id}/transcript", status_code=201)
    def create_transcript_revision(
        voice_id: str,
        req: TranscriptRevisionRequest,
    ) -> dict[str, object]:
        try:
            return revise_transcript(
                req.id.strip(),
                voice_id,
                req.transcript,
                library=library,
            )
        except VoiceLibraryError as exc:
            message = str(exc)
            status = 404 if "Unknown voice" in message else 409 if "already exists" in message else 400
            raise HTTPException(status_code=status, detail=message) from exc

    @app.delete("/voices/{voice_id}")
    async def remove_voice(voice_id: str) -> dict[str, str]:
        try:
            return delete_profile(voice_id, library)
        except VoiceLibraryError as exc:
            status = 404 if "Unknown voice" in str(exc) else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc

    @app.post("/notify")
    async def notify(req: NotifyRequest) -> dict[str, str]:
        async with inference:
            return await run_in_threadpool(play_notification, req)

    def play_notification(req: NotifyRequest) -> dict[str, str]:
        message = req.message.strip()
        if not message:
            raise HTTPException(status_code=400, detail="Empty message")
        log("notify", message)
        try:
            if _uses_extended(req):
                speak(
                    message,
                    model=req.model,
                    voice=req.voice,
                    direction=req.direction,
                    mode=req.mode,
                    speed=req.speed,
                    language=req.language,
                    settings=req.settings,
                    library=library,
                )
            else:
                speak(message)
        except VoiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "ok"}

    @app.post("/tts")
    async def tts(req: NotifyRequest) -> Response:
        async with inference:
            return await run_in_threadpool(render_audio, req)

    def render_audio(req: NotifyRequest) -> Response:
        message = req.message.strip()
        if not message:
            raise HTTPException(status_code=400, detail="Empty message")

        headers = {"Content-Disposition": 'attachment; filename="speakeasy.wav"'}
        if _uses_extended(req):
            try:
                wav_data, meta = synthesize_speech(
                    message,
                    model=req.model,
                    voice=req.voice,
                    direction=req.direction,
                    mode=req.mode,
                    speed=req.speed,
                    language=req.language,
                    settings=req.settings,
                    library=library,
                )
            except VoiceError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            headers["X-Speakeasy-Model"] = str(meta["model"])
            headers["X-Speakeasy-Duration"] = str(meta["seconds"])
            if meta.get("mode"):
                headers["X-Speakeasy-Mode"] = str(meta["mode"])
            if meta.get("voice"):
                headers["X-Speakeasy-Voice"] = str(meta["voice"])
        else:
            personality = get_personality()
            clean_text = strip_markdown(message)
            wav_data = synthesize(
                text=clean_text,
                speaker=personality.speaker,
                speed=personality.speed,
                language=personality.language,
            )

        log("tts", message)
        return Response(
            content=wav_data,
            media_type="audio/wav",
            headers=headers,
        )

    @app.post("/permission")
    async def permission(req: PermissionRequest) -> dict[str, object]:
        if not req.tool_name or not req.tool_input:
            raise HTTPException(
                status_code=400,
                detail="Missing required fields: tool_name, tool_input",
            )
        async with inference:
            decision = await run_in_threadpool(handle_permission, req)
        return {
            "hookSpecificOutput": {
                "hookEventName": "PermissionRequest",
                "decision": decision,
            }
        }

    return app
