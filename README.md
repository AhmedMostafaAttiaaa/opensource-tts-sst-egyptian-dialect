# Egyptian Arabic speech ⇄ text

Turn **Egyptian Arabic audio into text**, and **Egyptian Arabic text into speech**. It runs on a GPU or on a plain CPU, and comes with a small web app, a command line, a Python API and a notebook.

| Job | Model | Licence |
|---|---|---|
| Audio → text | [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B parameters, 14 languages incl. Arabic) | Apache-2.0 (commercial use allowed) |
| Text → speech | [`Trelis/egyptian-arabic-tts-research`](https://huggingface.co/Trelis/egyptian-arabic-tts-research) (2.3B, fine-tune of [`openbmb/VoxCPM2`](https://huggingface.co/openbmb/VoxCPM2)) | **CC BY-NC 4.0: non-commercial only.** Say that the speech is AI-generated |

> This project only wraps the two models above. It does not train or change them. Respect each model's licence; the text-to-speech model may not be used commercially.

**Why these two models?** In my own comparison of nine speech-to-text models on Egyptian phone-call audio, Cohere Transcribe 2.0 made about half the errors of the next best model, runs fast, and has an open licence. The full workflow and comparison are in [`docs/workflow_and_model_comparison.pdf`](docs/workflow_and_model_comparison.pdf).

## Contents
- [Quick start](#quick-start) · [Ways to use it](#ways-to-use-it) · [Examples](#examples) · [CPU or GPU](#cpu-or-gpu)
- [Project layout](#project-layout) · [Models and licences](#models-and-licences) · [Limits](#limits) · [Troubleshooting](#troubleshooting)

## Quick start
You need **Python 3.11 or 3.12**, **git** and **ffmpeg** (for formats other than wav/mp3, e.g. m4a), about **20 GB of free disk** (the models are about 14 GB) and, on a CPU, **at least 16 GB of RAM**.

```bash
git clone https://github.com/AhmedMostafaAttiaaa/opensource-tts-sst-egyptian-dialect.git egyptian-stt-tts && cd egyptian-stt-tts
python3 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate

# CPU only? Install the small CPU build of PyTorch first (skip this line if you have an NVIDIA GPU):
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt                          # exact tested versions
python -m egyptian_stt_tts download                       # fetches both models into ./models (once, ~14 GB)
```
Prefer to install the models yourself, put them on another disk, or work offline? See **[docs/INSTALL_MODELS.md](docs/INSTALL_MODELS.md)** (automatic, Hugging Face CLI, git, or browser; where the folders must be; how to check them).
(The code was tested on Linux, with Python 3.11 and 3.12, with a GPU and with CPU only. Windows and macOS should work but were not tested.)

**Versions:** every package in `requirements.txt` is pinned to the exact version that was tested (`torch==2.8.0`, `numpy==2.4.6`, `streamlit==1.68.0`, ...; the two model libraries are pinned to a Git commit). `requirements-lock.txt` lists all 198 packages with their versions, if you want an exact copy of the tested environment (GPU build; CPU users should use `requirements.txt`).

## Ways to use it

### 1. Web app (Streamlit)
```bash
streamlit run app.py
```
Open the address it prints (usually http://localhost:8501). Two tabs:
- **Audio → text:** use the example recording or upload your own file, press *Transcribe*, read or download the timed transcript.
- **Text → speech:** pick an example sentence or type your own, press *Speak*, play or download the `.wav`.

The sidebar shows whether it runs on a GPU or CPU and has a quality/speed slider for the speech.

### 2. Command line
```bash
python -m egyptian_stt_tts stt examples/arabic-egyptian.mp3            # audio -> text   (saved in ./outputs)
python -m egyptian_stt_tts stt a.mp3 b.wav --lang auto --mode clean    # several files, detect the language, no fillers
python -m egyptian_stt_tts tts "أنا عايز كوباية شاي بالنعناع لو سمحت." -o tea.wav
python -m egyptian_stt_tts tts @examples/sentences.txt -o all.wav      # text from a file
python -m egyptian_stt_tts tts "..." --steps 6                          # faster, a bit rougher (good on a CPU)
python -m egyptian_stt_tts roundtrip examples/arabic-egyptian.mp3 --max-words 30   # audio -> text -> speech
```

### 3. Notebook: works on its own (Colab, Kaggle, Jupyter, VS Code)
`notebooks/egyptian_stt_tts.ipynb` is **one self-contained file**: it carries the project code and the example recording inside itself, installs what it needs with `pip`, and downloads the models on the first run. You can upload just this file anywhere; the rest of the repository is not needed. (Inside the repository it uses the repository's own code.)

| Where | Steps |
|---|---|
| **Google Colab** | Upload the notebook (or open it from GitHub). *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*. |
| **Kaggle** | *File → Import notebook*. In the right panel set *Accelerator: GPU* and *Internet: On*, then *Run All*. |
| **Your computer** | Open it in Jupyter or VS Code (Python 3.11/3.12) and *Run All*. A CPU with 16 GB of RAM or more works too. |

Sections: **Setup** → **A** audio → text → **B** text → speech → **C** audio → text → speech. Only one model is kept in memory at a time, so a 16 GB GPU is enough. If Setup asks you to restart the runtime, do so and run Setup again.

If you change the code in `egyptian_stt_tts/`, rebuild the notebook so its embedded copy stays in sync: `pip install nbformat && python tools/build_notebook.py`.

### 4. Python
```python
from egyptian_stt_tts import SpeechToText, TextToSpeech, ensure_models

ensure_models()                                   # downloads the models once

stt = SpeechToText()
result = stt("examples/arabic-egyptian.mp3", language="ar", mode="verbatim")
print(result.text)                                # plain text
print("\n".join(result.timed_lines()))            # [mm:ss -> mm:ss] text, with (no speech) gaps
print(result.words[:3])                           # word start/end times in seconds

tts = TextToSpeech(steps=10)
wav, sample_rate = tts("صباح الخير يا صاحبي", "hello.wav")      # also writes hello.wav
```
Settings: `language` is `"ar"`, `"en"`, ... or `"auto"`; `mode` is `"verbatim"` (keeps fillers and repeats) or `"clean"`.

## Examples
Everything in [`examples/`](examples/) is unrelated to any real customer or company.

- `arabic-egyptian.mp3`: a 36-second, made-up service call that starts in English and continues in Egyptian Arabic.
- `sentences.txt`: five everyday Egyptian sentences for text → speech.
- `outputs/`: what the code produced from them (transcript files and five `.wav` files).

Transcript of the example recording (`examples/outputs/arabic-egyptian.txt`, first lines):
```
[00:00.24 -> 00:04.64] Thank you for calling Annude Professional Services. This is Eva. How may I help you?
[00:04.64 -> 00:05.15] (no speech)
[00:05.15 -> 00:16.96] أهلا، ممكن أتكلم معاكي بالعربي؟ أهلا بيك، طبعا، اتفضل، أنا تحت أمرك. أساعدك بإيه النهاردة؟ ...
```
I checked the speech output by transcribing the five generated sentences back with the speech-to-text model: all five came back word for word. That shows the words are clear, not that the accent sounds natural. Please listen to the files yourself.

The `.wav` files in `examples/outputs/` are AI-generated speech made with a CC BY-NC 4.0 model.

## CPU or GPU
The code picks a GPU if PyTorch can use one and otherwise a CPU. Force a choice with `EGY_DEVICE=cpu` or `EGY_DEVICE=cuda`.

Measured on a 48-core server CPU, and on an NVIDIA A40 GPU for comparison:

| | CPU (48 cores) | GPU (A40) |
|---|---|---|
| Audio → text, 36 s example | about 6 s | under 1 s (a 3-minute call took 3 s) |
| Text → speech, one short sentence (2–4 s of speech) | 13–23 s (about 6 s of computing per second of speech) | roughly real time (about 1 s of computing per second of speech) |
| Peak memory | about 14 GB RAM (speech-to-text), about 16 GB RAM (text-to-speech) | about 5–6 GB GPU memory each |

A laptop with 4–8 cores will be several times slower than the CPU above. Tips: keep texts short, use `--steps 6` for speech, and run one of the two tools at a time. The web app loads each model only when you first use its tab.

## Project layout
```
app.py                       Streamlit web app
egyptian_stt_tts/            the code
  stt.py                     SpeechToText: audio -> text with word times
  tts.py                     TextToSpeech: text -> speech (long text is read in pieces, one voice)
  audio.py                   reads any audio file as 16 kHz mono
  config.py                  model names, folders, GPU/CPU choice, model download
  cli.py                     command line
notebooks/egyptian_stt_tts.ipynb   standalone notebook (code + example embedded)
tools/build_notebook.py      rebuilds that notebook from egyptian_stt_tts/
examples/                    example audio, sentences and the outputs they produced
docs/workflow_and_model_comparison.pdf    workflow + why these two models
docs/INSTALL_MODELS.md       how to install the models yourself
tests/smoke_test.py          quick checks that need no model
requirements.txt              the packages and exact versions to install
requirements-lock.txt        every package with its version (exact copy of the tested environment)
```
Folders you can change with environment variables: `EGY_MODELS_DIR` (default `./models`) and `EGY_OUTPUT_DIR` (default `./outputs`).

## Models and licences
- **Cohere Transcribe 2.0**: Apache-2.0. Open access (no login needed). Gives word timestamps. No speaker labels.
- **Trelis/egyptian-arabic-tts-research**: CC BY-NC 4.0, so **non-commercial use only** and attribution is required. It speaks with one synthetic voice (it can clone a voice from a reference clip, but this project does not use that, so nobody's voice is copied). Say that the audio is AI-generated.
- The code in this repository is yours to license as you wish; the models keep their own licences.

## Limits
- Speech-to-text gives timed lines but **no speaker labels** (no "who spoke").
- On noisy phone-call audio my test showed about 2 wrong words in 10 during live conversation (about 16% overall); clean speech is better. Always check important transcripts.
- Text → speech is slow on a CPU and is not meant for real-time use. Even on a GPU it takes about as long to generate as the speech lasts.
- I tested it only on short everyday sentences. I did not test numbers, names, or English words inside Arabic text, so check those by ear.

## Troubleshooting
| Problem | Fix |
|---|---|
| `speech-to-text model not found` | run `python -m egyptian_stt_tts download`, or see [docs/INSTALL_MODELS.md](docs/INSTALL_MODELS.md) |
| `could not read ... install ffmpeg` | install ffmpeg (`sudo apt install ffmpeg`, or from ffmpeg.org) |
| `pip` cannot install from git | install git, then retry (two packages are installed from GitHub at pinned versions) |
| Out of memory on CPU | close other programs; you need about 16 GB RAM per tool |
| Very slow speech on CPU | `--steps 6`, shorter text, or use a GPU |
| Want fully offline use after the first run | set `HF_HUB_OFFLINE=1` |

## Credits
Speech-to-text: Cohere Labs, `cohere-transcribe-2.0`. Text-to-speech: Trelis Research, `egyptian-arabic-tts-research`, built on OpenBMB `VoxCPM2`. The example recording `examples/arabic-egyptian.mp3` is a sample call; make sure you are allowed to publish it before you upload this repository.

## Future plan
This project is a starting point for an Egyptian Arabic call center agent, using simple RAG or Graph RAG with ReAct-style reasoning. The speech models work today; the agent and retrieval are planned and not built yet.

![Planned workflow: speech to text, agent with RAG or Graph RAG, text to speech](docs/future_plan_workflow.png)
