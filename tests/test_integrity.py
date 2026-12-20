import hashlib
from pathlib import Path

import pytest

from autorouter import model


def test_bundled_head_checksum():
    head = Path(model.__file__).with_name("router.npz")
    model.verify_file(
        head, "51665b6aea9cab35bbe6db4b4a433ad7921bfdc27f490e22e0dcc6cd804bd28a"
    )


def test_verify_before_loading(tmp_path, monkeypatch):
    weights = tmp_path / "weights"
    weights.write_bytes(b"fixture")
    monkeypatch.setattr(
        model, "FILES", {"weights": hashlib.sha256(b"fixture").hexdigest()}
    )
    model.verify_snapshot(tmp_path)
    weights.write_bytes(b"changed")
    monkeypatch.setenv("ROUTER_MODEL_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="Integrity"):
        model.Laya()
    weights.unlink()
    with pytest.raises(FileNotFoundError):
        model.verify_snapshot(tmp_path)


def test_unexpected_files_and_symlinks(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "FILES", {})
    other = tmp_path / "extra"
    other.touch()
    with pytest.raises(ValueError, match="Unexpected"):
        model.verify_snapshot(tmp_path)
    other.unlink()
    other.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic link"):
        model.verify_snapshot(tmp_path)
