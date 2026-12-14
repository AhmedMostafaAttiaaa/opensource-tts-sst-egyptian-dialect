# Installing the models yourself

The project needs two models from Hugging Face. Neither needs a login or token. If you do nothing, the project downloads them for you the first time you use it. This guide is for people who want to do it by hand, put them somewhere else, use a slow or offline machine, or understand what is being downloaded.

| What it does | Model | Size | Folder it must be in | Licence |
|---|---|---|---|---|
| Audio → text | [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | 4.3 GB | `models/cohere-transcribe-2.0` | Apache-2.0 |
| Text → speech | [`Trelis/egyptian-arabic-tts-research`](https://huggingface.co/Trelis/egyptian-arabic-tts-research) | 9.5 GB | `models/egyptian-arabic-tts-research` | **CC BY-NC 4.0, non-commercial only** |

Plan for about **14 GB of free disk** for the models, plus a few GB for the Python packages.

The expected layout (the `models` folder sits next to `app.py`):
```
egyptian-stt-tts/
└── models/
    ├── cohere-transcribe-2.0/            <- must contain model.safetensors
    └── egyptian-arabic-tts-research/     <- must contain model.safetensors and audiovae.pth
```

## Option 1: automatic (easiest)
```bash
python -m egyptian_stt_tts download
```
This fetches both models into `models/`. It does nothing if they are already there, so it is safe to run again. The web app, the command line and the notebook run the same download automatically on first use.

## Option 2: the Hugging Face command line (best for slow or unstable connections)
Downloads can be stopped and resumed: run the same command again and it continues.
```bash
pip install -U huggingface_hub          # gives you the `hf` command

hf download CohereLabs/cohere-transcribe-2.0           --local-dir models/cohere-transcribe-2.0
hf download Trelis/egyptian-arabic-tts-research        --local-dir models/egyptian-arabic-tts-research
```
(If your `huggingface_hub` is older and has no `hf` command, use `huggingface-cli download` with the same arguments.)

## Option 3: git
```bash
sudo apt install git-lfs && git lfs install            # once; on Windows/macOS install Git LFS from git-lfs.com
git clone https://huggingface.co/CohereLabs/cohere-transcribe-2.0           models/cohere-transcribe-2.0
git clone https://huggingface.co/Trelis/egyptian-arabic-tts-research        models/egyptian-arabic-tts-research
```
Without Git LFS the clone contains tiny pointer files instead of the real weights; the check in the next section will show a wrong size.

## Option 4: in a web browser, file by file
Open each model page, choose the **Files and versions** tab, and download these files into the folders shown above (keep the same file names and sub-folders).

**`models/cohere-transcribe-2.0/`**
- `model.safetensors` (4.3 GB)
- `config.json`, `generation_config.json`, `processor_config.json`
- `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `chat_template.jinja`
- the whole `alignment_tokenizer/` folder (2 small files)

**`models/egyptian-arabic-tts-research/`**
- `model.safetensors` (9.2 GB) and `audiovae.pth` (0.4 GB)
- `config.json`
- `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`

The `tests/` and `assets/` folders and the README files on the model pages are not needed.

## Put the models somewhere else
Keep them on a bigger disk or share one copy between projects, then point the project at that folder:
```bash
export EGY_MODELS_DIR=/data/models              # Windows PowerShell: $env:EGY_MODELS_DIR = "D:\models"
python -m egyptian_stt_tts download             # or copy the two folders into it yourself
```
The two folders inside it must have the names in the table above. In Python you can also pass the folders directly:
```python
from egyptian_stt_tts import SpeechToText, TextToSpeech
stt = SpeechToText(model_path="/data/models/cohere-transcribe-2.0")
tts = TextToSpeech(model_path="/data/models/egyptian-arabic-tts-research")
```

## A computer without internet
1. On a computer with internet, download the two models with Option 1 or 2.
2. Copy the `models/` folder (14 GB) to the other computer with a USB disk or a network share, into the same place next to `app.py`.
3. On the offline computer, install the Python packages from a local copy, then run everything with `HF_HUB_OFFLINE=1` so nothing tries to reach the internet.

## Check that it worked
```bash
python - <<'PY'
from pathlib import Path
from egyptian_stt_tts import config
for repo, must in ((config.STT_REPO, ["model.safetensors"]), (config.TTS_REPO, ["model.safetensors", "audiovae.pth"])):
    folder = config.model_dir(repo)
    for f in must:
        p = folder / f
        print(("OK     " if p.exists() and p.stat().st_size > 10_000_000 else "MISSING"), p, f"{p.stat().st_size / 1e9:.2f} GB" if p.exists() else "")
PY
```
Every line should say `OK`. Expected sizes: about 4.3 GB (speech-to-text `model.safetensors`), about 9.2 GB (text-to-speech `model.safetensors`) and about 0.4 GB (`audiovae.pth`). A file of a few hundred bytes is a Git LFS pointer, not the model: download it again with Option 2.

Then try the example: `python -m egyptian_stt_tts stt examples/arabic-egyptian.mp3`

## Problems
| Problem | What to do |
|---|---|
| Download is very slow or stops | Use Option 2 and re-run the command; it resumes. A free Hugging Face token (`export HF_TOKEN=...`) can help with rate limits. Behind a proxy, set `HTTPS_PROXY`. |
| `speech-to-text model not found` | The folder name or place is wrong. It must be `models/cohere-transcribe-2.0` next to `app.py` (or inside `EGY_MODELS_DIR`). |
| `MISSING` or a tiny file size in the check | The weights were not downloaded (Git LFS missing, or an interrupted browser download). Redo it with Option 2. |
| Disk full | The models need about 14 GB; put them on another disk with `EGY_MODELS_DIR`. |
| Want to remove them | Delete the `models/` folder. Nothing else stores model files, except Hugging Face's own cache if you used other tools. |

**Licence reminder:** the text-to-speech model may be used for non-commercial purposes only, with attribution, and speech made with it should be described as AI-generated. The speech-to-text model is Apache-2.0.
