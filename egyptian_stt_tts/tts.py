"""Text to speech in Egyptian Arabic with Trelis/egyptian-arabic-tts-research (a VoxCPM2 fine-tune).
Licence CC BY-NC 4.0: non-commercial use only. Tell listeners that the speech is AI-generated."""
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config

CHUNK_CHARS, PAUSE_S = 140, 0.35


def split_text(text: str, max_chars: int = CHUNK_CHARS) -> list:
    """Cut a long text into pieces of at most ~max_chars at sentence ends, so each piece is spoken well."""
    pieces = []
    for line in text.splitlines():
        for sent in re.split(r"(?<=[.!?؟…])\s+", line):
            cur = ""
            for w in sent.split():
                if cur and len(cur) + len(w) + 1 > max_chars:
                    pieces.append(cur); cur = ""
                cur = (cur + " " + w).strip()
            if cur:
                pieces.append(cur)
    out = []
    for p in pieces:
        if out and len(out[-1]) + len(p) + 1 <= max_chars:
            out[-1] += " " + p
        else:
            out.append(p)
    return out


class TextToSpeech:
    """tts = TextToSpeech(); tts("اهلا يا صاحبي", "hello.wav")"""

    def __init__(self, model_path=None, device=None, steps: int = 10):
        from voxcpm import VoxCPM
        path = str(model_path or config.model_dir(config.TTS_REPO))
        if not (Path(path) / "model.safetensors").exists():
            raise FileNotFoundError(f"text-to-speech model not found in {path}. Run: python -m egyptian_stt_tts download")
        self.steps = steps                           # fewer diffusion steps = faster and a bit rougher (try 6 on a slow CPU)
        t0 = time.time()
        self.model = VoxCPM.from_pretrained(path, load_denoiser=False, optimize=False, device=device or config.device())
        self.sample_rate = self.model.tts_model.sample_rate
        self.load_seconds = time.time() - t0

    def __call__(self, text: str, out_path=None, progress=None):
        """Speak `text`. Returns (samples, sample_rate); also writes a .wav file when out_path is given.
        A long text is read in pieces, and the voice of the first piece is reused so the whole text has one voice."""
        import torch
        parts = split_text(text.replace("(())", " "))
        if not parts:
            raise ValueError("there is no text to speak")
        audio, ref = [], None
        with tempfile.TemporaryDirectory() as td:
            for i, piece in enumerate(parts, 1):
                torch.manual_seed(42)
                kw = {"reference_wav_path": ref} if ref else {}
                wav = self.model.generate(text=piece, cfg_value=2.0, inference_timesteps=self.steps, **kw)
                if ref is None and len(parts) > 1:
                    ref = str(Path(td) / "voice.wav"); sf.write(ref, wav, self.sample_rate)
                audio += [wav, np.zeros(int(self.sample_rate * PAUSE_S), dtype=wav.dtype)]
                if progress:
                    progress(i, len(parts))
        full = np.concatenate(audio[:-1])
        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), full, self.sample_rate)
        return full, self.sample_rate
