from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import onnxruntime as ort  # type: ignore

from ..onnx_runtime import audio_providers, report_session_providers
from ..utils.resources import resource_path
from .phonemizer import Phonemizer

# Default OnnxRuntime is way to verbose, only show fatal errors
ort.set_default_logger_severity(4)


VOICES_PATH = resource_path("models/TTS/kokoro-voices-v1.0.bin")


def get_voices(path: Path = VOICES_PATH) -> list[str]:
    """
    Get the list of available voices without creating a synthesizer instance.

    Outside of the class to allow for easy access to the list of voices without
    creating an instance of the Synthesizer class

    Args:
        path: Path to the voices binary file.

    Returns:
        List of available voice names.
    """
    voices = np.load(path)
    return list(voices.keys())


class SpeechSynthesizer:
    """
    Kokoro-based speech synthesizer for text-to-speech conversion.

    This class provides speech synthesis using the Kokoro TTS model with support
    for multiple voices. It converts text to phonemes and then to audio using
    an ONNX runtime model.

    Attributes:
        SAMPLE_RATE: Audio sample rate (24000 Hz)
        DEFAULT_VOICE: Default voice name
        MAX_PHONEME_LENGTH: Longest phoneme run synthesized in one model call
    """

    MODEL_PATH: Path = resource_path("models/TTS/kokoro-v1.0.fp16.onnx")
    DEFAULT_VOICE: str = "af_alloy"
    # The voice files hold one style row per input length, 0 to 509, and the
    # row is picked by length, so 510 phonemes would index past the end.
    MAX_PHONEME_LENGTH: int = 509
    # Where a longer run is cut, best first: a sentence end, a clause break, a word boundary.
    BREAK_MARKS: tuple[str, ...] = (".", "!", "?", ";", ":", ",", " ")
    SAMPLE_RATE: int = 24000

    def __init__(self, model_path: Path = MODEL_PATH, voice: str = DEFAULT_VOICE) -> None:
        self.sample_rate = self.SAMPLE_RATE
        self.voices: dict[str, NDArray[np.float32]] = np.load(VOICES_PATH)
        self.vocab = self._get_vocab()

        self.set_voice(voice)

        providers = audio_providers()

        self.ort_sess = ort.InferenceSession(
            model_path,
            sess_options=ort.SessionOptions(),
            providers=providers,
        )
        report_session_providers(self.ort_sess, "tts_kokoro")
        self.phonemizer = Phonemizer()

    def set_voice(self, voice: str) -> None:
        """
        Set the voice for the synthesizer.

        Parameters:
            voice (str): The name of the voice to use for synthesis
        """
        if voice not in self.voices:
            raise ValueError(f"Voice '{voice}' not found. Available voices: {list(self.voices.keys())}")
        self.voice = voice

    def generate_speech_audio(self, text: str) -> NDArray[np.float32]:
        """
        Convert input text to synthesized speech audio.

        Converts the input text to phonemes using the internal phonemizer, then generates audio from those phonemes.
        The result is returned as a NumPy array of 32-bit floating point audio samples. Text longer than the model
        takes in one call is synthesized in pieces, split at punctuation where possible, and joined.

        Parameters:
            text (str): The text to be converted to speech

        Returns:
            NDArray[np.float32]: An array of audio samples representing the synthesized speech
        """
        phonemes = self.phonemizer.convert_to_phonemes([text], "en_us")
        chunks = [
            self._synthesize_ids_to_audio(self._phonemes_to_ids(piece))
            for piece in self._split_phonemes(phonemes[0])
        ]
        return np.concatenate(chunks).astype(np.float32)

    @classmethod
    def _split_phonemes(cls, phonemes: str) -> list[str]:
        """
        Split a phoneme string into pieces of at most MAX_PHONEME_LENGTH.

        Each cut is at the last break mark that fits, so the joins fall where a speaker would pause. A run
        with no break in it is cut at the limit.
        """
        pieces: list[str] = []
        remaining = phonemes
        while len(remaining) > cls.MAX_PHONEME_LENGTH:
            window = remaining[: cls.MAX_PHONEME_LENGTH]
            cut = max(window.rfind(mark) for mark in cls.BREAK_MARKS)
            if cut <= 0:
                cut = cls.MAX_PHONEME_LENGTH - 1
            pieces.append(remaining[: cut + 1].strip())
            remaining = remaining[cut + 1 :].lstrip()
        if not pieces:
            return [phonemes]
        pieces.append(remaining.rstrip())
        return [piece for piece in pieces if piece]

    @staticmethod
    def _get_vocab() -> dict[str, int]:
        _pad = "$"
        _punctuation = ';:,.!?¡¿—…"«»“” '
        _letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
        _letters_ipa = (
            "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻ"
            "ʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"
        )
        symbols = [_pad, *_punctuation, *_letters, *_letters_ipa]
        dicts = {}
        for i in range(len(symbols)):
            dicts[symbols[i]] = i
        return dicts

    def _phonemes_to_ids(self, phonemes: str) -> list[int]:
        """
        Convert a string of phonemes to their corresponding integer IDs based on the vocabulary.

        Parameters:
            phonemes (str): A string of phonemes to be converted
        Returns:
            list[int]: A list of integer IDs corresponding to the phonemes
        Raises:
            ValueError: If the phoneme string exceeds the maximum length
        """
        if len(phonemes) > self.MAX_PHONEME_LENGTH:
            raise ValueError(f"text is too long, must be at most {self.MAX_PHONEME_LENGTH} phonemes")
        return [i for i in map(self.vocab.get, phonemes) if i is not None]

    def _synthesize_ids_to_audio(self, ids: list[int]) -> NDArray[np.float32]:
        """
        Convert a list of phoneme IDs to synthesized audio using the ONNX model.
        Parameters:
            ids (list[int]): A list of phoneme IDs to be converted to audio
        Returns:
            NDArray[np.float32]: An array of audio samples representing the synthesized speech
        """
        voice_vector = self.voices[self.voice]
        voice_array = voice_vector[len(ids)]

        tokens = [[0, *ids, 0]]
        speed = 1.0
        audio = self.ort_sess.run(
            None,
            {
                "tokens": tokens,
                "style": voice_array,
                "speed": np.ones(1, dtype=np.float32) * speed,
            },
        )[0]
        return np.array(
            audio[:-8000], dtype=np.float32
        )  # Remove the last 1/3 of a second, as kokoro adds a lot of silence at the end

    def __del__(self) -> None:
        """Clean up ONNX session to prevent context leaks."""
        if hasattr(self, "ort_sess"):
            del self.ort_sess
