"""Command line:  python -m egyptian_stt_tts {download,stt,tts,roundtrip} ..."""
import argparse
import re
import sys
import time
from pathlib import Path

from . import config


def _slug(text: str) -> str:
    s = re.sub(r"[^\w]+", "_", text, flags=re.UNICODE).strip("_")
    return (s[:30] or "speech")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m egyptian_stt_tts", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="download both models (about 14 GB)")
    p = sub.add_parser("stt", help="audio -> text"); p.add_argument("audio", nargs="+")
    p.add_argument("--lang", default="ar", help="ar, en, ... or auto"); p.add_argument("--mode", default="verbatim", choices=["verbatim", "clean"])
    p.add_argument("--out", default=str(config.OUTPUT_DIR))
    p = sub.add_parser("tts", help="text -> speech"); p.add_argument("text", help='text, or @file.txt to read it from a file')
    p.add_argument("-o", "--output"); p.add_argument("--steps", type=int, default=10, help="quality/speed: lower = faster (CPU: try 6)")
    p = sub.add_parser("roundtrip", help="audio -> text -> speech"); p.add_argument("audio")
    p.add_argument("--max-words", type=int, default=0, help="speak only the first N words (0 = all)"); p.add_argument("--lang", default="ar")
    p.add_argument("--steps", type=int, default=10); p.add_argument("--out", default=str(config.OUTPUT_DIR))
    a = ap.parse_args(argv)
    print(config.describe_device())

    if a.cmd == "download":
        config.ensure_models(); print("models are ready in", config.MODELS_DIR); return 0
    if a.cmd in ("stt", "roundtrip"):
        config.ensure_models(tts=a.cmd == "roundtrip")
        from .stt import SpeechToText
        stt = SpeechToText(); print(f"speech-to-text model loaded in {stt.load_seconds:.1f}s")
        paths = a.audio if isinstance(a.audio, list) else [a.audio]
        for path in paths:
            tr = stt(path, a.lang, getattr(a, "mode", "verbatim")); name = Path(path).stem
            f = tr.save(a.out, name)
            print(f"\n{name}: {tr.audio_seconds:.0f}s of audio transcribed in {tr.seconds:.1f}s\n" + "\n".join(tr.timed_lines()) + f"\nsaved: {f}")
            if a.cmd == "roundtrip":
                del stt
                text = " ".join(tr.text.split()[:a.max_words]) if a.max_words else tr.text
                config.ensure_models(stt=False)
                from .tts import TextToSpeech
                tts = TextToSpeech(steps=a.steps); out = Path(a.out) / f"{name}_spoken.wav"
                t0 = time.time(); tts(text, out, progress=lambda i, n: print(f"  speaking piece {i}/{n}", flush=True))
                print(f"speech saved: {out} ({time.time() - t0:.1f}s)")
        return 0
    if a.cmd == "tts":
        config.ensure_models(stt=False)
        from .tts import TextToSpeech
        text = Path(a.text[1:]).read_text(encoding="utf-8") if a.text.startswith("@") else a.text
        out = Path(a.output) if a.output else config.OUTPUT_DIR / f"{_slug(text)}.wav"
        tts = TextToSpeech(steps=a.steps); print(f"text-to-speech model loaded in {tts.load_seconds:.1f}s")
        t0 = time.time(); wav, sr = tts(text, out, progress=lambda i, n: print(f"  speaking piece {i}/{n}", flush=True))
        print(f"saved: {out} ({len(wav) / sr:.1f}s of audio, generated in {time.time() - t0:.1f}s)"); return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
