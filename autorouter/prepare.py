"""Explicit network-enabled staging step, never called during startup."""

import argparse
import shutil
from pathlib import Path

from .model import FILES

REVISION = "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5"


def main():
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cached", action="store_true", help="Only use the existing Hugging Face cache"
    )
    parser.add_argument("--output", type=Path, default=Path("models/multilingual"))
    args = parser.parse_args()
    snapshot = snapshot_download(
        "convaiinnovations/laya",
        revision=REVISION,
        allow_patterns=["multilingual/" + name for name in FILES],
        local_files_only=args.cached,
    )
    for name in FILES:
        target = args.output / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(Path(snapshot) / "multilingual" / name, target)
    print(f"Prepared {REVISION} in {args.output}")


if __name__ == "__main__":
    main()
