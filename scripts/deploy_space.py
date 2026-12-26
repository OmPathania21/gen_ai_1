"""Upload the backend and models code to a Hugging Face Space.

    .venv/bin/python scripts/deploy_space.py YOUR_NAME/veritas-api
    .venv/bin/python scripts/deploy_space.py --out some/folder        (only build the folder, upload nothing)

Create the Space on huggingface.co and log in with `hf auth login` first.
Only the files listed in build() are uploaded: never .env, data/ or your documents.
"""

import argparse
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ("rq2_verifier.json", "prompt_compare.json", "rq_generation_summary.json")


def build(out: Path) -> None:
    for f in (ROOT / "deploy" / "huggingface").iterdir():
        if f.is_file():
            shutil.copy(f, out / f.name)
    for folder in ("backend", "models"):
        for f in (ROOT / folder).rglob("*.py"):
            dest = out / f.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dest)
    (out / "outputs").mkdir(exist_ok=True)
    for name in RESULTS:
        if (ROOT / "outputs" / name).exists():
            shutil.copy(ROOT / "outputs" / name, out / "outputs" / name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("space", nargs="?", help="for example your-name/veritas-api")
    ap.add_argument("--out", type=Path, help="build into this folder and upload nothing")
    args = ap.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        build(args.out)
        print(f"Built in {args.out}")
        return
    if not args.space or "/" not in args.space:
        ap.error("give the Space as your-name/space-name")

    from huggingface_hub import HfApi

    with tempfile.TemporaryDirectory() as tmp:
        build(Path(tmp))
        HfApi().upload_folder(folder_path=tmp, repo_id=args.space, repo_type="space", commit_message="Update VERITAS backend")
    print(f"Uploaded. Watch it build at https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
