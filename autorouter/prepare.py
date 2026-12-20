"""Explicit network-enabled staging step, never called during startup."""

import argparse
import shutil
import tempfile
from pathlib import Path

from .model import FILES, verify_snapshot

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
    args.output.mkdir(exist_ok=True, parents=True)
    if args.output.is_symlink() or any(p.is_symlink() for p in args.output.rglob("*")):
        raise ValueError("Use a snapshot directory without symbolic links")
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        staged = Path(tmp)
        for name in FILES:
            target = staged / name
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(Path(snapshot) / "multilingual" / name, target)
        verify_snapshot(staged)
        for name in FILES:
            target = args.output / name
            target.parent.mkdir(exist_ok=True, parents=True)
            (staged / name).replace(target)
    verify_snapshot(args.output)
    print(f"Prepared {REVISION} in {args.output}")


if __name__ == "__main__":
    main()
