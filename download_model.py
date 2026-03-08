"""
Model downloader for PaperLens.
Downloads and saves models locally so they load instantly on next run.

Usage:
    # Recommended for 20GB GPU — Gemini 2.5 Flash quality locally:
    python download_model.py Qwen/Qwen2.5-14B-Instruct

    # Smaller options:
    python download_model.py Qwen/Qwen2.5-7B-Instruct    # 8GB VRAM
    python download_model.py Qwen/Qwen2.5-3B-Instruct    # 4GB VRAM / CPU

    # Meta Llama (requires HF token):
    python download_model.py meta-llama/Llama-3.1-8B-Instruct

After downloading, set in Settings -> Backend -> HuggingFace:
    Model: Qwen/Qwen2.5-14B-Instruct   (or the local path shown after download)
"""

import sys
import os

RECOMMENDED = {
    "Qwen/Qwen2.5-14B-Instruct": {
        "vram": "~16GB (4-bit), ~28GB (fp16)",
        "quality": "Gemini 2.5 Flash tier — best for 20GB GPU",
        "context": "128K tokens",
        "token_required": False,
    },
    "Qwen/Qwen2.5-7B-Instruct": {
        "vram": "~8GB (4-bit)",
        "quality": "Excellent for most tasks",
        "context": "128K tokens",
        "token_required": False,
    },
    "Qwen/Qwen2.5-3B-Instruct": {
        "vram": "~4GB (4-bit) / runs on CPU",
        "quality": "Good for basic analysis",
        "context": "32K tokens",
        "token_required": False,
    },
    "meta-llama/Llama-3.1-8B-Instruct": {
        "vram": "~8GB (4-bit)",
        "quality": "Very good instruction following",
        "context": "128K tokens",
        "token_required": True,
    },
    "mistralai/Mistral-7B-Instruct-v0.3": {
        "vram": "~8GB (4-bit)",
        "quality": "Good, strong reasoning",
        "context": "32K tokens",
        "token_required": False,
    },
}

def print_models():
    print("\nRecommended models for PaperLens:\n")
    print(f"{'Model':<45} {'VRAM':<22} {'Quality':<40} {'Token?'}")
    print("-" * 120)
    for model_id, info in RECOMMENDED.items():
        print(f"{model_id:<45} {info['vram']:<22} {info['quality']:<40} {'Yes' if info['token_required'] else 'No'}")
    print()
    print("Your GPU: 20GB -> RECOMMENDED: Qwen/Qwen2.5-14B-Instruct")
    print("  No token required, Gemini 2.5 Flash quality, 128K context\n")


def download_hf(model_id: str, save_dir: str = None):
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Installing huggingface_hub...")
        os.system(f"{sys.executable} -m pip install huggingface_hub -q")
        from huggingface_hub import snapshot_download

    hf_token = os.environ.get("HF_TOKEN", "")
    info = RECOMMENDED.get(model_id, {})
    if info.get("token_required") and not hf_token:
        print(f"\nWARNING: {model_id} requires a HuggingFace token.")
        print("1. Accept license at https://huggingface.co/" + model_id)
        print("2. Get token at https://huggingface.co/settings/tokens")
        print("3. Run: export HF_TOKEN=hf_xxxx...")
        sys.exit(1)

    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "models", model_id.split("/")[-1])

    os.makedirs(save_dir, exist_ok=True)
    print(f"\nDownloading {model_id}")
    if info:
        print(f"  VRAM required : {info.get('vram','?')}")
        print(f"  Context window: {info.get('context','?')}")
        print(f"  Quality       : {info.get('quality','?')}")
    print(f"  Saving to     : {save_dir}")
    print(f"\nThis may take a while for large models...\n")

    kwargs = dict(repo_id=model_id, local_dir=save_dir)
    if hf_token:
        kwargs["token"] = hf_token

    path = snapshot_download(**kwargs)
    print(f"\nDownload complete: {path}")
    print(f"\nIn the app, set:")
    print(f"  Settings -> Backend -> HuggingFace")
    print(f"  Model ID: {model_id}")
    print(f"  (The app will load from local cache automatically)\n")
    return path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print_models()
        print("Usage: python download_model.py <model_id>")
        print("Example: python download_model.py Qwen/Qwen2.5-14B-Instruct")
        sys.exit(0)

    model_id = sys.argv[1]
    save_dir = sys.argv[2] if len(sys.argv) > 2 else None
    download_hf(model_id, save_dir)
