"""
Download the models into models/Models, then check that the files are intact.
Run it again at any time: intact files are kept, damaged ones are downloaded again.

    python models/download_models.py                  # What search and evaluation need
    python models/download_models.py LLaVA_NEXT_7B    # Optional model, by folder name
"""

import hashlib
import sys
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

MODELS_DIR = Path(__file__).resolve().parent / "Models"

# Folder name -> Hugging Face repository
SEARCH_MODELS = {
    "SentenceTransformer_MPNet": "sentence-transformers/all-mpnet-base-v2",
    "CLIP_ViT_L_14": "openai/clip-vit-large-patch14",
    "CrossEncoder_MiniLM": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "Whisper_Base": "openai/whisper-base",
}

OPTIONAL_MODELS = {
    "LLaVA_NEXT_7B": "llava-hf/LLaVA-NeXT-Video-7B-hf",      # Captions, to index new videos
    "LLaVA_NEXT_34B": "llava-hf/llava-next-34b-hf",          # To generate the evaluation queries
    "cogvlm2_llama3": "zai-org/cogvlm2-llama3-caption",
    "ShareCaptioner_Video": "Lin-Chen/ShareCaptioner-Video",
    "Video_LLaVA_7B": "LanguageBind/Video-LLaVA-7B",
    "BLIP2": "Salesforce/blip2-opt-2.7b",
}

# Copies of the same weights in other formats
DUPLICATE_WEIGHTS = ["*.h5", "*.msgpack", "*.ot", "onnx/*", "openvino/*"]


def is_intact(path: Path, sha256: str) -> bool:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest() == sha256


def repair(repo: str, folder: Path):
    """
    Compare the large files with their official SHA-256 and replace the damaged ones.
    The download itself only checks the size, and damaged weights load without any error.
    """
    for file in HfApi().model_info(repo, files_metadata=True).siblings:
        path = folder / file.rfilename
        if not file.lfs or not path.exists() or is_intact(path, file.lfs.sha256):
            continue
        print(f"✗ {path} is damaged, downloading it again ...")
        hf_hub_download(repo, file.rfilename, local_dir=folder, force_download=True)
        if not is_intact(path, file.lfs.sha256):
            raise SystemExit(f"✗ {path} is still damaged. Delete it and run this script again.")


def main():
    available = {**SEARCH_MODELS, **OPTIONAL_MODELS}
    for name in sys.argv[1:] or SEARCH_MODELS:
        if name not in available:
            raise SystemExit(f"Unknown model: {name}. Choose from: {', '.join(available)}")
        ignore = DUPLICATE_WEIGHTS + (["*.bin"] if name in SEARCH_MODELS else [])
        print(f"Downloading {available[name]} ...")
        snapshot_download(available[name], local_dir=MODELS_DIR / name, ignore_patterns=ignore)
        repair(available[name], MODELS_DIR / name)
        print(f"✓ {MODELS_DIR / name} (files checked)")


if __name__ == "__main__":
    main()
