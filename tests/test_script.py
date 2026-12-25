import io
import wave

import pytest

from speakeasy.script import (
    ScriptError,
    Segment,
    encode_pcm16_wav,
    parse_script,
    stitch_segments,
)


def test_parse_script_plain_text() -> None:
    assert parse_script("Hello world") == [Segment(text="Hello world")]


def test_parse_script_pauses_and_emphasis() -> None:
    segments = parse_script("[[pause:200]] Say [[em]]hello[[/em]] [[pause:500]] now.")
    assert segments == [
        Segment(pause_ms=200),
        Segment(text="Say hello", emphasis=("hello",)),
        Segment(pause_ms=500),
        Segment(text="now."),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "[[pause:500]]",
        "[[pause:6000]] Hello",
        "[[em]] [[/em]] Hello",
        "[[em]]nested [[em]]x[[/em]][[/em]]",
        "[[unknown]] Hello",
    ],
)
def test_parse_script_rejects_invalid(text: str) -> None:
    with pytest.raises(ScriptError):
        parse_script(text)


def test_stitch_segments_and_encode_wav() -> None:
    chunk = (b"\x01\x00" * 100, 1000)
    pcm, sr, seconds = stitch_segments([100, chunk, 200, chunk])
    assert sr == 1000
    assert seconds == pytest.approx(0.5)
    assert len(pcm) == 500 * 2

    wav_bytes = encode_pcm16_wav(pcm, sr)
    with wave.open(io.BytesIO(wav_bytes), "rb") as reader:
        assert reader.getnchannels() == 1
        assert reader.getsampwidth() == 2
        assert reader.getframerate() == 1000
        assert reader.getnframes() == 500
