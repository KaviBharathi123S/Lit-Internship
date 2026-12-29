"""Fresh-machine environment and committed dataset integrity tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src import test_environment


def _validate_yolo_label_dir(label_dir: Path, img_dir: Path, expected_count: int) -> None:
    """Assert 1:1 image/label matching and normalized [0, 1] YOLO coordinates."""
    imgs = sorted(p.stem for p in img_dir.glob("*.jpg"))
    lbls = sorted(p.stem for p in label_dir.glob("*.txt"))
    assert len(imgs) == expected_count
    assert imgs == lbls

    for lbl_file in label_dir.glob("*.txt"):
        lines = [ln.strip() for ln in lbl_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert lines, f"Empty label file: {lbl_file}"
        for line in lines:
            parts = line.split()
            assert len(parts) == 5, f"Malformed YOLO row in {lbl_file}: {line}"
            cls_id = int(parts[0])
            xc, yc, w, h = map(float, parts[1:])
            assert 0 <= cls_id < 25
            assert 0.0 <= xc <= 1.0
            assert 0.0 <= yc <= 1.0
            assert 0.0 < w <= 1.0
            assert 0.0 < h <= 1.0


def test_is_portable_dataset_path() -> None:
    """Portable check should accept relative paths and reject local machine paths."""
    assert test_environment.is_portable_dataset_path("datasets/prepared_dataset") is True
    assert test_environment.is_portable_dataset_path("datasets/phase1_clean") is True
    assert test_environment.is_portable_dataset_path(r"C:\Users\Maha_lakshmi\Desktop\prepared") is False
    assert test_environment.is_portable_dataset_path("/home/user/prepared") is False
    assert test_environment.is_portable_dataset_path("") is False
    assert test_environment.is_portable_dataset_path(None) is False


def test_environment_main_passes_on_repo() -> None:
    """src.test_environment.main() should pass on the committed repository."""
    assert test_environment.main(REPO_ROOT) == 0


def test_environment_main_fails_on_empty_dir(tmp_path: Path) -> None:
    """src.test_environment.main() should fail cleanly when datasets are missing."""
    assert test_environment.main(tmp_path) == 1


def test_environment_module_cli_invocation() -> None:
    """python -m src.test_environment should exit 0 from repository root."""
    proc = subprocess.run(
        [sys.executable, "-m", "src.test_environment"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Environment check PASSED" in proc.stdout


def test_committed_datasets_integrity() -> None:
    """Committed prepared_dataset and phase1_clean datasets should be valid and portable."""
    prep_root = REPO_ROOT / "datasets" / "prepared_dataset"
    clean_root = REPO_ROOT / "datasets" / "phase1_clean"

    prep_cfg = yaml.safe_load((prep_root / "data.yaml").read_text(encoding="utf-8"))
    clean_cfg = yaml.safe_load((clean_root / "data.yaml").read_text(encoding="utf-8"))

    assert test_environment.is_portable_dataset_path(prep_cfg["path"])
    assert test_environment.is_portable_dataset_path(clean_cfg["path"])
    assert prep_cfg["nc"] == 25
    assert clean_cfg["nc"] == 25

    classes = [
        line.strip()
        for line in (clean_root / "classes.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(classes) == 25

    _validate_yolo_label_dir(prep_root / "labels" / "train", prep_root / "images" / "train", 80)
    _validate_yolo_label_dir(prep_root / "labels" / "val", prep_root / "images" / "val", 20)
    _validate_yolo_label_dir(clean_root / "labels", clean_root / "images", 100)
