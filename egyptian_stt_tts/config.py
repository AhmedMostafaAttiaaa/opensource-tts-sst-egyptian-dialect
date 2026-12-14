"""Model names, folders and device choice (GPU if there is one, otherwise CPU)."""
import os
from pathlib import Path

# Set these BEFORE transformers is imported anywhere: use local code only, no kernel downloads from the Hub.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

STT_REPO = "CohereLabs/cohere-transcribe-2.0"             # speech to text, Apache-2.0
TTS_REPO = "Trelis/egyptian-arabic-tts-research"          # text to speech, CC BY-NC 4.0 (non-commercial), VoxCPM2 fine-tune

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("EGY_MODELS_DIR", ROOT / "models"))     # where the downloaded models live
OUTPUT_DIR = Path(os.environ.get("EGY_OUTPUT_DIR", ROOT / "outputs"))    # where results are saved


def model_dir(repo: str) -> Path:
    return MODELS_DIR / repo.split("/")[-1]


def device() -> str:
    """'cuda' when an NVIDIA GPU is usable, otherwise 'cpu'. Force one with EGY_DEVICE=cpu or EGY_DEVICE=cuda."""
    forced = os.environ.get("EGY_DEVICE")
    if forced:
        return forced
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def stt_dtype():
    """bfloat16 on GPUs that support it, float32 otherwise (CPU, or older GPUs such as the free Colab T4). Force with EGY_DTYPE."""
    import torch
    forced = os.environ.get("EGY_DTYPE")
    if forced:
        return getattr(torch, forced)
    if device().startswith("cuda") and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:   # Ampere or newer: real bf16
        return torch.bfloat16
    return torch.float32


def describe_device() -> str:
    import torch
    d = device()
    if d.startswith("cuda") and torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        return f"GPU: {p.name} ({p.total_memory / 1024**3:.0f} GB)"
    return f"CPU ({os.cpu_count()} cores): works, but slower than a GPU"


def ensure_models(stt: bool = True, tts: bool = True) -> None:
    """Download the models into MODELS_DIR on first use (about 4 GB for speech-to-text, 9.5 GB for text-to-speech)."""
    from huggingface_hub import snapshot_download
    todo = ([(STT_REPO, ("assets/*", "tests/*"))] if stt else []) + ([(TTS_REPO, ())] if tts else [])
    for repo, ignore in todo:
        folder = model_dir(repo)
        if (folder / "model.safetensors").exists():
            continue
        print(f"downloading {repo} into {folder} ...", flush=True)
        folder.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo, local_dir=str(folder), ignore_patterns=list(ignore) or None)
        cache = folder / ".cache"
        if cache.exists():
            import shutil
            shutil.rmtree(cache, ignore_errors=True)
