"""Publish this demo as a Hugging Face Space (run from the repository root, signed in with `hf auth login`).

    python space/publish.py [--space-id USER/NAME]
"""
import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--space-id", default="nirdeshacharya/nepali-translit-demo")
args = ap.parse_args()

api = HfApi()
api.create_repo(args.space_id, repo_type="space", space_sdk="gradio", exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    for f in ["space/app.py", "space/requirements.txt", "space/README.md", "server.py", "common.py"]:
        shutil.copy(ROOT / f, Path(tmp) / Path(f).name)
    print(api.upload_folder(folder_path=tmp, repo_id=args.space_id, repo_type="space",
                            commit_message="Update demo"))
print(f"https://huggingface.co/spaces/{args.space_id}")
