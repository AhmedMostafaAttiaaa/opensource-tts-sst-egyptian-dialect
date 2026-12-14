#!/usr/bin/env python3
"""Rebuilds notebooks/egyptian_stt_tts.ipynb. The notebook carries the whole egyptian_stt_tts/ package and the example
recording inside itself, so the single .ipynb file works alone (Colab, Kaggle, Jupyter, VS Code).
Run this again after you change the package:   python tools/build_notebook.py   (needs: pip install nbformat)"""
import base64
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
pkg = {p.name: p.read_text(encoding="utf-8") for p in sorted((ROOT / "egyptian_stt_tts").glob("*.py"))}
assert all("'''" not in t for t in pkg.values())
mp3 = base64.b64encode((ROOT / "examples/arabic-egyptian.mp3").read_bytes()).decode()
sentences = (ROOT / "examples/sentences.txt").read_text(encoding="utf-8")

EMBED = '#@title Embedded project files (nothing to change here) { display-mode: "form" }\n# The code of this project and the example recording are stored inside this notebook, so the notebook works on its own.\nPACKAGE = {\n'
for name, text in pkg.items():
    EMBED += f"    {name!r}: r'''{text}''',\n"
EMBED += "}\nEXAMPLE_SENTENCES = r'''" + sentences + "'''\nEXAMPLE_MP3_BASE64 = (\n"
EMBED += "".join(f'    "{mp3[i:i + 100]}"\n' for i in range(0, len(mp3), 100)) + ")\n"

SETUP = r'''#@title Setup: run this first (2-5 minutes the first time) { display-mode: "form" }
import base64, importlib.metadata as md, importlib.util, json, os, subprocess, sys, textwrap
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules or bool(os.environ.get("COLAB_RELEASE_TAG"))
IN_KAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
HERE = Path.cwd()
REPO = next((p for p in (HERE, HERE.parent) if (p / "egyptian_stt_tts" / "stt.py").exists()), None)      # running inside the project folder?
ROOT = REPO or (HERE / "egyptian-stt-tts")                                                               # otherwise: unpack next to the notebook

TRANSFORMERS = "transformers[torch,audio] @ git+https://github.com/huggingface/transformers@ed2cd1f4febbf842ab523a646d592fc749d51143"
VOXCPM = "voxcpm @ git+https://github.com/OpenBMB/VoxCPM.git@cce58a5b59303c9bd63d12f23afe6a49a4a80c59"

def pip(*args):
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], capture_output=True, text=True)
    if r.returncode:
        print((r.stdout + r.stderr)[-3000:]); raise RuntimeError("pip install failed, see the message above")

def pinned_commit(dist, commit):
    try: return commit in (md.distribution(dist).read_text("direct_url.json") or "")
    except Exception: return False

if IN_COLAB or IN_KAGGLE:
    print("Running on", "Colab" if IN_COLAB else "Kaggle", "- remember: GPU on in the notebook settings" + ("; Internet must be ON (Settings)." if IN_KAGGLE else "."))
before = {m for m in ("transformers", "torch", "numpy") if m in sys.modules}
todo = []
if importlib.util.find_spec("torch") is None: todo += ["torch==2.8.0", "torchaudio==2.8.0", "torchcodec==0.7.0"]
if not pinned_commit("transformers", "ed2cd1f4febbf842ab523a646d592fc749d51143"): todo += [TRANSFORMERS]
if not pinned_commit("voxcpm", "cce58a5b59303c9bd63d12f23afe6a49a4a80c59"): todo += [VOXCPM]
todo += [p for p in ("librosa", "soundfile", "accelerate") if importlib.util.find_spec(p) is None]
if todo:
    print("installing:", ", ".join(t.split(" @")[0] for t in todo), "...")
    pip(*todo)
    if "transformers" in before or "torch" in before:
        raise RuntimeError("Packages were upgraded while the old ones were already loaded. RESTART the runtime/kernel "
                           "(Colab: Runtime > Restart session), then run this Setup cell again; it will be quick.")
import shutil
if not shutil.which("ffmpeg"):
    subprocess.run("apt-get -qq update && apt-get -qq install -y ffmpeg", shell=True, check=False)

if REPO is None:                      # standalone: write the project files next to the notebook
    (ROOT / "egyptian_stt_tts").mkdir(parents=True, exist_ok=True); (ROOT / "examples").mkdir(exist_ok=True)
    for name, text in PACKAGE.items(): (ROOT / "egyptian_stt_tts" / name).write_text(text, encoding="utf-8")
    (ROOT / "examples" / "arabic-egyptian.mp3").write_bytes(base64.b64decode(EXAMPLE_MP3_BASE64))
    (ROOT / "examples" / "sentences.txt").write_text(EXAMPLE_SENTENCES, encoding="utf-8")
sys.path.insert(0, str(ROOT))
os.environ.setdefault("EGY_MODELS_DIR", str(ROOT / "models")); os.environ.setdefault("EGY_OUTPUT_DIR", str(ROOT / "outputs"))

from IPython.display import Audio, display
from egyptian_stt_tts import SpeechToText, TextToSpeech, ensure_models, describe_device, config
print(describe_device())
ensure_models()                       # downloads both models (about 14 GB) the first time; later runs do nothing
OUT = config.OUTPUT_DIR; OUT.mkdir(parents=True, exist_ok=True)

_loaded = {}
def _free():
    import gc, torch
    _loaded.clear(); gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
def get_stt():                        # only one model is kept in memory at a time, so a 16 GB GPU is enough
    if "stt" not in _loaded: _free(); _loaded["stt"] = SpeechToText()
    return _loaded["stt"]
def get_tts(steps=10):
    if "tts" not in _loaded: _free(); _loaded["tts"] = TextToSpeech(steps=steps)
    _loaded["tts"].steps = steps
    return _loaded["tts"]
print("ready. models:", config.model_dir(config.STT_REPO).name, "and", config.model_dir(config.TTS_REPO).name)'''

cells = [
md("""# Egyptian Arabic speech ⇄ text
**One file, works anywhere:** Google Colab, Kaggle, Jupyter or VS Code. It contains the code and an example recording, installs what it needs and downloads the models on the first run.

| Job | Model | Licence |
|---|---|---|
| **Audio → text** | [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B, 14 languages incl. Arabic) | Apache-2.0 |
| **Text → speech** | [`Trelis/egyptian-arabic-tts-research`](https://huggingface.co/Trelis/egyptian-arabic-tts-research) (fine-tune of [`openbmb/VoxCPM2`](https://huggingface.co/openbmb/VoxCPM2)) | **CC BY-NC 4.0: non-commercial only.** Say the speech is AI-generated |

### How to run it
| Where | Steps |
|---|---|
| **Google Colab** | Upload the notebook (or open it from GitHub). **Runtime → Change runtime type → T4 GPU** (the free CPU runtime has too little memory). Then **Runtime → Run all**. |
| **Kaggle** | Create a notebook, **File → Import notebook**. In the right panel set **Accelerator: GPU** and **Internet: On**. Then **Run All**. |
| **Your computer** | Open it in Jupyter or VS Code with Python 3.11/3.12 and **Run All**. A GPU is faster, but a CPU with 16 GB of RAM or more works (about 6 times slower than real time for speech). |

First run: about 14 GB of downloads (models) and 2–5 minutes of installing. If it says *restart the runtime*, do that and run **Setup** again.

Cells: **Setup** → **A** audio to text → **B** text to speech → **C** audio to text to speech."""),
code(EMBED),
code(SETUP),
md("""## A. Audio → text
Uses the example recording (a short, made-up service call that starts in English and continues in Egyptian Arabic). To use your own audio:
- **Colab:** set `UPLOAD_MY_OWN_FILE = True`, run the cell and choose your file in the dialog.
- **Anywhere:** put its path in `AUDIO_PATH` (mp3, wav, m4a, flac, ogg ...). On Kaggle, add the file with *Add Input* and use its `/kaggle/input/...` path.

`LANGUAGE`: `"ar"`, `"en"`, ... or `"auto"` to detect it. `MODE`: `"verbatim"` keeps fillers and repeats, `"clean"` removes them."""),
code('''AUDIO_PATH = ROOT / "examples" / "arabic-egyptian.mp3"      # <- your audio file
LANGUAGE, MODE = "ar", "verbatim"
UPLOAD_MY_OWN_FILE = False                                  # Colab only: True opens an upload dialog

if UPLOAD_MY_OWN_FILE:
    from google.colab import files
    AUDIO_PATH = Path(next(iter(files.upload())))

display(Audio(str(AUDIO_PATH)))
result = get_stt()(AUDIO_PATH, LANGUAGE, MODE)
print(f"{result.audio_seconds:.0f} s of audio transcribed in {result.seconds:.1f} s\\n")
print("\\n".join(result.timed_lines()))
print("\\nsaved:", result.save(OUT, Path(AUDIO_PATH).stem))'''),
md("""## B. Text → speech
Write Egyptian Arabic text; the model speaks it in one synthetic voice. Long text is read in pieces.
On a CPU expect roughly 5–10 seconds of computing per second of speech, so keep the first tries short, or lower `STEPS` (faster, a little rougher)."""),
code('''SENTENCES = [
    "صباح الخير يا صاحبي، عامل إيه النهارده؟",
    "أنا عايز كوباية شاي بالنعناع لو سمحت.",
    "المترو هيوصل بعد خمس دقايق، استنى هنا.",
]                                                  # <- your text
STEPS = 10                                         # 4-16; lower = faster

tts = get_tts(STEPS)
for i, text in enumerate(SENTENCES, 1):
    wav, sr = tts(text, OUT / f"my_sentence_{i}.wav")
    print(f"{i}. {text}   ({len(wav) / sr:.1f} s)")
    display(Audio(wav, rate=sr))'''),
md("""## C. Audio → text → speech
Transcribes a file, then reads the transcript aloud with the speech model (one synthetic voice, not the speakers' voices). Any transcription mistake is spoken too. `MAX_WORDS` keeps the first try short."""),
code('''AUDIO_PATH = ROOT / "examples" / "arabic-egyptian.mp3"      # <- your audio file
MAX_WORDS = 30                                              # None = speak everything
STEPS = 10

text = get_stt()(AUDIO_PATH, "ar").text
if MAX_WORDS: text = " ".join(text.split()[:MAX_WORDS])
print(textwrap.fill(text, 100))
wav, sr = get_tts(STEPS)(text, OUT / "roundtrip.wav", progress=lambda i, n: print(f"  piece {i}/{n}"))
display(Audio(wav, rate=sr))'''),
md("""## Notes
- **Memory:** a GPU with 16 GB (Colab T4) is enough because only one model is kept in memory at a time. On a CPU you need about 16 GB of RAM.
- **Speakers:** the transcript has timed lines but no speaker labels. The speech voice is synthetic and never copies a real person.
- **Offline:** after the first run nothing needs the internet. Models are stored in `egyptian-stt-tts/models/`, results in `egyptian-stt-tts/outputs/` (Colab: the *Files* panel; download from there).
- **Licences:** the text-to-speech model is non-commercial (CC BY-NC 4.0); the speech-to-text model is Apache-2.0."""),
]
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
nb.metadata["accelerator"] = "GPU"
out = ROOT / "notebooks" / "egyptian_stt_tts.ipynb"; nbf.write(nb, out); print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")
