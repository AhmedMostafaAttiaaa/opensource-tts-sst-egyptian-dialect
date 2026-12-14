"""Speech to text with Cohere Transcribe 2.0 (14 languages, Arabic included)."""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import config
from .audio import load_16k


def _ts(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


@dataclass
class Transcript:
    text: str
    words: list = field(default_factory=list)      # [{"word", "start", "end"}] in seconds (empty if alignment failed)
    audio_seconds: float = 0.0
    seconds: float = 0.0                           # time the transcription took
    language: str = "ar"
    mode: str = "verbatim"

    def timed_lines(self, gap: float = 0.5, max_line: float = 12.0) -> list:
        """Words grouped into lines: a new line after a pause of `gap` seconds or after `max_line` seconds.
        Pauses are shown as '(no speech)' lines. Falls back to the plain text when there are no word times."""
        if not self.words:
            return [self.text]
        groups, cur = [], []
        for w in self.words:
            if cur and (w["start"] - cur[-1]["end"] >= gap or w["end"] - cur[0]["start"] > max_line):
                groups.append(cur); cur = []
            cur.append(w)
        if cur:
            groups.append(cur)
        out, prev = [], 0.0
        for g in groups:
            if g[0]["start"] - prev >= gap:
                out.append(f"[{_ts(prev)} -> {_ts(g[0]['start'])}] (no speech)")
            out.append(f"[{_ts(g[0]['start'])} -> {_ts(g[-1]['end'])}] " + " ".join(w["word"] for w in g))
            prev = g[-1]["end"]
        return out

    def save(self, folder, name: str) -> Path:
        """Writes <name>.txt (timed lines), <name>.plain.txt and <name>.json into folder."""
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.txt").write_text("\n".join(self.timed_lines()) + "\n", encoding="utf-8")
        (folder / f"{name}.plain.txt").write_text(self.text + "\n", encoding="utf-8")
        (folder / f"{name}.json").write_text(json.dumps({
            "model": config.STT_REPO, "language": self.language, "mode": self.mode, "audio_seconds": round(self.audio_seconds, 2),
            "transcribe_seconds": round(self.seconds, 2), "text": self.text, "words": self.words}, ensure_ascii=False, indent=2), encoding="utf-8")
        return folder / f"{name}.txt"


class SpeechToText:
    """stt = SpeechToText(); stt("audio.mp3").text"""

    def __init__(self, model_path=None, device=None):
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        self.device = device or config.device()
        path = str(model_path or config.model_dir(config.STT_REPO))
        if not (Path(path) / "model.safetensors").exists():
            raise FileNotFoundError(f"speech-to-text model not found in {path}. Run: python -m egyptian_stt_tts download")
        dtype = config.stt_dtype()
        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(path, dtype=dtype).to(self.device).eval()
        self.load_seconds = time.time() - t0

    def __call__(self, audio, language: str = "ar", mode: str = "verbatim") -> Transcript:
        """audio: file path or a 16 kHz mono numpy array. language: 'ar', 'en', ... or 'auto'. mode: 'verbatim' or 'clean'."""
        import torch
        wav = load_16k(audio) if isinstance(audio, (str, Path)) else audio
        lang = None if language == "auto" else language
        t0 = time.time()
        inputs = self.processor.apply_transcription_request(wav, language=lang, transcript_mode=mode).to(self.device, dtype=self.model.dtype)
        with torch.inference_mode():
            out = self.model.generate(**inputs, return_alignment_logits=True, max_new_tokens=448)
        raw = self.processor.decode(out.sequences, skip_special_tokens=True)
        text = self.processor.decode(out.sequences, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0].strip()
        words = []
        try:
            al = self.processor.align_word_timestamps(raw, out.alignment_logits, inputs["attention_mask"], language=lang or "ar",
                                                      audio_chunk_index=inputs["audio_chunk_index"])
            for c in al[0]["chunks"]:
                s, e = c["timestamp"] if "timestamp" in c else (c["start"], c["end"])
                words.append({"word": c.get("text", c.get("word", "")).strip(), "start": float(s), "end": float(e)})
        except Exception as e:                      # the transcript is still valid without word times
            print(f"(no word timestamps: {type(e).__name__}: {str(e)[:120]})")
        return Transcript(text, words, len(wav) / 16000, time.time() - t0, language, mode)
