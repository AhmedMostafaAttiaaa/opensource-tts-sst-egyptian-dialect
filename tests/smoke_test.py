"""Quick checks that need no model download:  python tests/smoke_test.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from egyptian_stt_tts.stt import Transcript
from egyptian_stt_tts.tts import split_text

words = [{"word": "اهلا", "start": 1.0, "end": 1.4}, {"word": "بيك", "start": 1.5, "end": 1.9}, {"word": "يا", "start": 4.0, "end": 4.2}]
lines = Transcript("اهلا بيك يا", words).timed_lines()
assert [l.split("] ")[1] for l in lines] == ["(no speech)", "اهلا بيك", "(no speech)", "يا"], lines
assert Transcript("hello").timed_lines() == ["hello"]
long = " ".join(["كلمة"] * 200) + ". جملة تانية."
parts = split_text(long)
assert all(len(p) <= 140 for p in parts) and len(parts) > 1 and "جملة تانية." in parts[-1]
assert split_text("   \n  ") == []
print("smoke test OK")
