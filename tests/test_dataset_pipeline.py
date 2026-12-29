"""Unit and integration tests for the dataset preparation and QA scripts."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import audit_dataset, build_phase1_clean, preprocess_and_split, verify_boxes


def _encode_buggy_yolo_box(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float, float, float]:
    """Reproduce the upstream lit.zip coordinate bug for test fixtures."""
    return (x1 + x2 / 2.0, y1 + y2 / 2.0, x2, y2)


def _write_dummy_jpg(path: Path, width: int = 120, height: int = 90, color: tuple[int, int, int] = (30, 80, 150)) -> None:
    """Create a deterministic solid-color JPEG image on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((height, width, 3), color, dtype=np.uint8)
    assert cv2.imwrite(str(path), img)


def test_fix_yolo_box_recovers_normalized_coordinates() -> None:
    """fix_yolo_box should invert the upstream (x1+x2/2, y1+y2/2, x2, y2) bug."""
    xc_bad, yc_bad, w_bad, h_bad = _encode_buggy_yolo_box(0.2, 0.1, 0.6, 0.5)
    xc, yc, w, h = preprocess_and_split.fix_yolo_box(xc_bad, yc_bad, w_bad, h_bad)

    assert xc == pytest.approx(0.4, abs=1e-6)
    assert yc == pytest.approx(0.3, abs=1e-6)
    assert w == pytest.approx(0.4, abs=1e-6)
    assert h == pytest.approx(0.4, abs=1e-6)


def test_fix_yolo_box_clamps_out_of_range_corners() -> None:
    """fix_yolo_box should clamp corners to [0.0, 1.0]."""
    xc_bad, yc_bad, w_bad, h_bad = _encode_buggy_yolo_box(-0.1, 0.2, 1.2, 0.8)
    xc, yc, w, h = build_phase1_clean.fix_yolo_box(xc_bad, yc_bad, w_bad, h_bad)

    assert (xc, yc, w, h) == pytest.approx((0.5, 0.5, 1.0, 0.6), abs=1e-6)


def test_is_valid_yolo_box_bounds() -> None:
    """is_valid_yolo_box should accept valid normalized boxes and reject overflows."""
    assert build_phase1_clean.is_valid_yolo_box(0.5, 0.5, 0.4, 0.4) is True
    assert build_phase1_clean.is_valid_yolo_box(0.95, 0.5, 0.2, 0.2) is False
    assert build_phase1_clean.is_valid_yolo_box(0.5, 0.5, 0.0, 0.2) is False


def test_get_class_name_variants() -> None:
    """get_class_name should support dict (int/str keys), list, and fallback IDs."""
    dict_names = {0: "person", "1": "bicycle"}
    list_names = ["person", "bicycle"]

    assert verify_boxes.get_class_name(dict_names, 0) == "person"
    assert verify_boxes.get_class_name(dict_names, 1) == "bicycle"
    assert verify_boxes.get_class_name(dict_names, 9) == "9"
    assert verify_boxes.get_class_name(list_names, 1) == "bicycle"
    assert verify_boxes.get_class_name(list_names, 5) == "5"


def test_preprocess_and_split_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """preprocess_and_split should resize images, repair boxes, split 80/20, and write portable YAML."""
    img_dir = tmp_path / "dataset" / "selected_images"
    lbl_dir = tmp_path / "dataset" / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)

    xc_bad, yc_bad, w_bad, h_bad = _encode_buggy_yolo_box(0.2, 0.2, 0.8, 0.6)
    zero_bad = _encode_buggy_yolo_box(0.5, 0.2, 0.5, 0.6)

    for idx in range(5):
        stem = f"img_{idx:03d}"
        _write_dummy_jpg(img_dir / f"{stem}.jpg", width=160, height=120, color=(idx * 30, 50, 100))
        lines = [f"0 {xc_bad:.6f} {yc_bad:.6f} {w_bad:.6f} {h_bad:.6f}\n"]
        if idx == 0:
            lines.append(f"1 {zero_bad[0]:.6f} {zero_bad[1]:.6f} {zero_bad[2]:.6f} {zero_bad[3]:.6f}\n")
        (lbl_dir / f"{stem}.txt").write_text("".join(lines), encoding="utf-8")

    # Unlabeled image should be skipped automatically
    _write_dummy_jpg(img_dir / "unlabeled.jpg")

    (tmp_path / "dataset" / "data.yaml").write_text(
        yaml.safe_dump({"nc": 2, "names": {0: "person", 1: "chair"}}, sort_keys=False),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    preprocess_and_split.preprocess_and_split()

    out_root = tmp_path / "datasets" / "prepared_dataset"
    train_imgs = list((out_root / "images" / "train").glob("*.jpg"))
    val_imgs = list((out_root / "images" / "val").glob("*.jpg"))
    assert len(train_imgs) == 4
    assert len(val_imgs) == 1
    assert not any(p.name == "unlabeled.jpg" for p in train_imgs + val_imgs)

    sample = cv2.imread(str(train_imgs[0]))
    assert sample is not None and sample.shape == (640, 640, 3)

    cfg = yaml.safe_load((out_root / "data.yaml").read_text(encoding="utf-8"))
    assert cfg["path"] == "datasets/prepared_dataset"
    assert cfg["nc"] == 2


def test_build_phase1_clean_deduplicates_and_prioritizes_labeled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """build_phase1_clean should keep labeled duplicates, drop unlabeled copies, and emit portable configs."""
    img_dir = tmp_path / "dataset" / "selected_images"
    lbl_dir = tmp_path / "dataset" / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)

    _write_dummy_jpg(img_dir / "aaa_unlabeled_dup.jpg", color=(10, 20, 30))
    _write_dummy_jpg(img_dir / "img_labeled_a.jpg", color=(10, 20, 30))
    _write_dummy_jpg(img_dir / "img_labeled_b.jpg", color=(40, 50, 60))
    _write_dummy_jpg(img_dir / "img_only_unlabeled.jpg", color=(70, 80, 90))

    xc_bad, yc_bad, w_bad, h_bad = _encode_buggy_yolo_box(0.1, 0.2, 0.5, 0.6)
    for stem in ("img_labeled_a", "img_labeled_b"):
        (lbl_dir / f"{stem}.txt").write_text(
            f"0 {xc_bad:.6f} {yc_bad:.6f} {w_bad:.6f} {h_bad:.6f}\n",
            encoding="utf-8",
        )

    (tmp_path / "dataset" / "data.yaml").write_text(
        yaml.safe_dump({"nc": 2, "names": {0: "person", 1: "chair"}}, sort_keys=False),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    build_phase1_clean.build_phase1_clean()

    out_root = tmp_path / "datasets" / "phase1_clean"
    clean_imgs = sorted(p.name for p in (out_root / "images").iterdir())
    clean_lbls = sorted(p.name for p in (out_root / "labels").iterdir())

    assert clean_imgs == ["img_labeled_a.jpg", "img_labeled_b.jpg"]
    assert clean_lbls == ["img_labeled_a.txt", "img_labeled_b.txt"]

    cfg = yaml.safe_load((out_root / "data.yaml").read_text(encoding="utf-8"))
    assert cfg["path"] == "datasets/phase1_clean"
    assert (out_root / "classes.txt").read_text(encoding="utf-8").splitlines() == ["person", "chair"]


def test_verify_boxes_renders_preview_images(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """verify_boxes should draw boxes and write preview images for train and val splits."""
    ds_root = tmp_path / "datasets" / "prepared_dataset"
    for split, stem in (("train", "sample_train"), ("val", "sample_val")):
        _write_dummy_jpg(ds_root / "images" / split / f"{stem}.jpg", width=640, height=640, color=(0, 0, 0))
        lbl_path = ds_root / "labels" / split / f"{stem}.txt"
        lbl_path.parent.mkdir(parents=True, exist_ok=True)
        lbl_path.write_text("0 0.500000 0.500000 0.400000 0.400000\n", encoding="utf-8")

    (ds_root / "data.yaml").write_text(
        yaml.safe_dump({"path": "datasets/prepared_dataset", "train": "images/train", "val": "images/val", "nc": 1, "names": {0: "person"}}, sort_keys=False),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    verify_boxes.verify_boxes()

    preview_dir = tmp_path / "datasets" / "preview_verified"
    previews = sorted(p.name for p in preview_dir.glob("*.jpg"))
    assert previews == ["sample_train.jpg", "sample_val.jpg"]

    rendered = cv2.imread(str(preview_dir / "sample_train.jpg"))
    assert rendered is not None
    assert rendered.sum() > 0


def test_audit_dataset_reports_missing_and_invalid_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """audit_dataset should report missing labels, invalid box lines, and valid counts."""
    img_dir = tmp_path / "datasets" / "phase1_clean" / "images"
    lbl_dir = tmp_path / "datasets" / "phase1_clean" / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)

    _write_dummy_jpg(img_dir / "img_01.jpg")
    _write_dummy_jpg(img_dir / "img_missing_lbl.jpg")
    (lbl_dir / "img_01.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n1 0.5 0.5\n",
        encoding="utf-8",
    )
    (tmp_path / "datasets" / "phase1_clean" / "data.yaml").write_text(
        yaml.safe_dump({"nc": 2, "names": {0: "person", 1: "chair"}}, sort_keys=False),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    audit_dataset.audit_dataset()

    out = capsys.readouterr().out
    assert "Images missing a .txt label: ['img_missing_lbl']" in out
    assert "Invalid format in img_01.txt line 2" in out
    assert "Class ID 0: 1 boxes" in out
    assert "Total invalid lines: 1" in out
