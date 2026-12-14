"""Egyptian Arabic speech-to-text (Cohere Transcribe 2.0) and text-to-speech (Trelis/egyptian-arabic-tts-research)."""
from .config import STT_REPO, TTS_REPO, describe_device, ensure_models
from .stt import SpeechToText, Transcript
from .tts import TextToSpeech

__all__ = ["SpeechToText", "Transcript", "TextToSpeech", "ensure_models", "describe_device", "STT_REPO", "TTS_REPO"]
