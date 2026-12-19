"""Kokoro synthesizes text longer than one model call can take."""

from pathlib import Path

import pytest

from glados.TTS.tts_kokoro import SpeechSynthesizer
from glados.utils.resources import resource_path

LIMIT = SpeechSynthesizer.MAX_PHONEME_LENGTH


def test_short_run_is_one_piece() -> None:
    assert SpeechSynthesizer._split_phonemes("hello.") == ["hello."]


def test_empty_run_stays_one_piece() -> None:
    assert SpeechSynthesizer._split_phonemes("") == [""]


def test_long_run_is_cut_after_the_last_break_that_fits() -> None:
    sentence = "a" * 300 + ". "
    pieces = SpeechSynthesizer._split_phonemes(sentence * 3)

    assert pieces == ["a" * 300 + "."] * 3


def test_run_without_punctuation_is_cut_on_a_space() -> None:
    words = " ".join(["abcdefg"] * 200)
    pieces = SpeechSynthesizer._split_phonemes(words)

    assert all(len(piece) <= LIMIT for piece in pieces)
    assert all(piece.endswith("abcdefg") for piece in pieces)
    assert " ".join(pieces) == words


def test_unbroken_run_is_cut_at_the_limit() -> None:
    pieces = SpeechSynthesizer._split_phonemes("a" * (LIMIT * 2 + 5))

    assert [len(piece) for piece in pieces] == [LIMIT, LIMIT, 5]


MODELS = [
    Path(resource_path("models/TTS/kokoro-v1.0.fp16.onnx")),
    Path(resource_path("models/TTS/kokoro-voices-v1.0.bin")),
    Path(resource_path("models/TTS/phomenizer_en.onnx")),
]


@pytest.fixture(scope="module")
def kokoro() -> SpeechSynthesizer:
    if not all(path.exists() for path in MODELS):
        pytest.skip("Kokoro models not downloaded (run `glados download`)")
    return SpeechSynthesizer()


def test_longest_single_call_is_synthesized(kokoro: SpeechSynthesizer) -> None:
    audio = kokoro._synthesize_ids_to_audio(kokoro._phonemes_to_ids("a" * LIMIT))

    assert audio.size > 0


def test_long_text_is_spoken_in_full(kokoro: SpeechSynthesizer) -> None:
    sentence = "This is a fairly long sentence that keeps going, and going, with plenty of clauses. "
    one = kokoro.generate_speech_audio(sentence)
    six = kokoro.generate_speech_audio(sentence * 6)

    assert six.ndim == 1
    assert len(six) > 5 * len(one)
