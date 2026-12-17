"""Tests for guitar_ear/backup_checkpoints.py (CPU only, local-folder remote)."""
from pathlib import Path

import pytest

from guitar_ear import backup_checkpoints as bc


def make_sources(tmp_path: Path) -> dict[str, Path]:
    a = tmp_path / "data" / "checkpoints"
    (a / "sub").mkdir(parents=True)
    (a / "guitar-ear-v0.2d.best.pt").write_bytes(b"weights-1")
    (a / "guitar-ear-v0.2d-calibration.json").write_text('{"t": 0.5}')
    (a / "sub" / "sep.onnx").write_bytes(b"onnx")
    (a / "notes.txt").write_text("not a model")  # skipped
    (a / "audio.wav").write_bytes(b"RIFF")  # skipped: datasets are not backed up
    return {"guitar-ear-data": a, "missing": tmp_path / "nope"}


def test_backup_copies_models_and_writes_hash_list(tmp_path):
    remote = tmp_path / "bucket"
    hash_list = tmp_path / "repo" / "backups" / "checkpoints.sha256.txt"
    lines = bc.backup(make_sources(tmp_path), str(remote), hash_list)
    names = [l.split("  ", 1)[1] for l in lines]
    assert names == [
        "guitar-ear-data/guitar-ear-v0.2d-calibration.json",
        "guitar-ear-data/guitar-ear-v0.2d.best.pt",
        "guitar-ear-data/sub/sep.onnx",
    ]
    assert (remote / "guitar-ear-data/sub/sep.onnx").read_bytes() == b"onnx"
    listed = bc.read_hash_list(hash_list)
    assert listed["guitar-ear-data/guitar-ear-v0.2d.best.pt"] == bc.sha256(remote / "guitar-ear-data/guitar-ear-v0.2d.best.pt")
    text = hash_list.read_text()
    assert str(remote) not in text and str(tmp_path) not in text  # names and hashes only


def test_verify_restore_matches_and_detects_corruption(tmp_path):
    remote = tmp_path / "bucket"
    hash_list = tmp_path / "h.txt"
    bc.backup(make_sources(tmp_path), str(remote), hash_list)
    name = "guitar-ear-data/guitar-ear-v0.2d.best.pt"
    assert bc.verify(str(remote), name, hash_list)
    (remote / name).write_bytes(b"corrupted")
    assert not bc.verify(str(remote), name, hash_list)


def test_dry_run_copies_nothing(tmp_path):
    remote = tmp_path / "bucket"
    hash_list = tmp_path / "h.txt"
    bc.backup(make_sources(tmp_path), str(remote), hash_list, dry_run=True)
    assert not remote.exists() and not hash_list.exists()


def test_remote_kinds():
    assert bc.is_local(r"E:\backup") and bc.is_local("/mnt/x")
    assert not bc.is_local("r2:bucket/guitar-ear") and not bc.is_local("b2:b")


def test_cli_needs_a_remote(monkeypatch):
    monkeypatch.delenv("GEAR_BACKUP_REMOTE", raising=False)
    with pytest.raises(SystemExit):
        bc.main(["backup"])


def test_cli_verify_defaults_to_a_calibration_file(tmp_path, capsys):
    remote = tmp_path / "bucket"
    hash_list = tmp_path / "h.txt"
    bc.backup(make_sources(tmp_path), str(remote), hash_list)
    assert bc.main(["verify", "--remote", str(remote), "--hash-list", str(hash_list)]) == 0
    assert "ok: guitar-ear-data/guitar-ear-v0.2d-calibration.json" in capsys.readouterr().out
