"""Read any audio file as 16 kHz mono float32."""
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def load_16k(path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"audio file not found: {path}")
    try:
        import librosa
        wav, _ = librosa.load(str(path), sr=16000, mono=True)
        return wav.astype(np.float32)
    except Exception as first_error:                      # e.g. m4a: fall back to ffmpeg
        if not shutil.which("ffmpeg"):
            raise RuntimeError(f"could not read {path.name} ({first_error}); install ffmpeg to read this format") from first_error
        import soundfile as sf
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "a.wav"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", str(out)], check=True)
            return sf.read(str(out), dtype="float32")[0]
