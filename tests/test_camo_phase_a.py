"""Unit tests for VehicleDetection-Camo Phase A: ul:// loader, secrets, HF guards, QC, pHash overlap, layouts."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import types

import cv2
import numpy as np
import pytest
import yaml

from vehicle_detection.data import pull_datasets
from vehicle_detection.data.assemble_obb_dataset import assemble_obb_dataset
from vehicle_detection.data.convert_hbb2obb import _find_split_dirs, run_hbb2obb_on_dataset
from vehicle_detection.data.inspect_datasets import (
    discover_image_label_pairs,
    inspect_from_config,
    inspect_single_dataset,
)
from vehicle_detection.data.phash_overlap import compute_phash_overlap_report
from vehicle_detection.data.visual_qc import (
    create_phase_a_contact_sheets,
    create_raw_dataset_contact_sheet,
)
from vehicle_detection.taxonomy import Taxonomy

REPO_ROOT = Path(__file__).resolve().parents[1]
CAMO_CONFIG_PATH = REPO_ROOT / "configs" / "datasets_camo.yaml"
TAXONOMY_PATH = REPO_ROOT / "configs" / "taxonomy.yaml"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "camo_workbench.ipynb"


def _make_textured_image(path: Path, seed: int, size: int = 256) -> None:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    freq_x = 1.0 + (seed % 7) * 0.65
    freq_y = 1.0 + ((seed // 7) % 7) * 0.65
    phase = float(seed) * 1.17
    wave = 127.5 + 85.0 * np.sin(2 * np.pi * freq_x * xx / size + phase) * np.cos(
        2 * np.pi * freq_y * yy / size - phase
    )
    noise = rng.integers(-25, 25, size=(size, size, 3), dtype=np.int16)
    img = np.clip(wave[:, :, None] + noise, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


# ---------------------------------------------------------------------------
# 1. Secrets auto-detection & Workdir detection
# ---------------------------------------------------------------------------
def test_get_secret_auto_detects_env_colab_and_kaggle(monkeypatch):
    # 1) Env var wins
    monkeypatch.setenv("ULTRALYTICS_API_KEY", "  ul_from_env  ")
    assert pull_datasets._get_secret("ULTRALYTICS_API_KEY") == "ul_from_env"

    # 2) Fallback to google.colab.userdata
    monkeypatch.delenv("ULTRALYTICS_API_KEY", raising=False)
    fake_google = types.ModuleType("google")
    fake_colab = types.ModuleType("google.colab")
    fake_userdata = types.ModuleType("google.colab.userdata")
    fake_userdata.get = lambda name: "ul_from_colab" if name == "ULTRALYTICS_API_KEY" else None  # type: ignore[attr-defined]
    fake_colab.userdata = fake_userdata  # type: ignore[attr-defined]
    fake_google.colab = fake_colab  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
    monkeypatch.setitem(sys.modules, "google.colab.userdata", fake_userdata)
    assert pull_datasets._get_secret("ULTRALYTICS_API_KEY") == "ul_from_colab"

    # 3) Fallback to kaggle_secrets.UserSecretsClient
    fake_userdata.get = lambda name: None  # type: ignore[attr-defined]
    fake_kaggle = types.ModuleType("kaggle_secrets")

    class _FakeClient:
        def get_secret(self, name: str) -> str:
            if name == "ULTRALYTICS_API_KEY":
                return "ul_from_kaggle"
            raise KeyError(name)

    fake_kaggle.UserSecretsClient = _FakeClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kaggle_secrets", fake_kaggle)
    assert pull_datasets._get_secret("ULTRALYTICS_API_KEY") == "ul_from_kaggle"
    assert pull_datasets._get_secret("NON_EXISTENT_SECRET") is None


def test_detect_workdir_colab_vs_kaggle(monkeypatch):
    monkeypatch.delenv("CAMO_WORKDIR", raising=False)
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    assert pull_datasets.detect_workdir() == Path("/tmp/work")

    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-colab-2026")
    assert pull_datasets.detect_workdir() == Path("/content/camo_work")


# ---------------------------------------------------------------------------
# 2. Ultralytics Platform (`ul://`) Loader
# ---------------------------------------------------------------------------
def test_pull_ultralytics_requires_api_key_and_valid_uri(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(pull_datasets, "_get_secret", lambda name: None)
    with pytest.raises(RuntimeError, match="ULTRALYTICS_API_KEY"):
        pull_datasets._pull_ultralytics(
            {"name": "zdania_obb", "ul_uri": "ul://badger-34/datasets/zdania"},
            tmp_path / "zdania_obb",
        )

    with pytest.raises(ValueError, match="ul://"):
        pull_datasets._pull_ultralytics(
            {"name": "bad_src", "ul_uri": "https://example.com/not-ul"},
            tmp_path / "bad_src",
        )


def test_pull_ultralytics_converts_and_flattens_to_yolo_layout(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("ULTRALYTICS_API_KEY", raising=False)
    monkeypatch.setattr(
        pull_datasets,
        "_get_secret",
        lambda name: "ul_secret_test_key" if name == "ULTRALYTICS_API_KEY" else None,
    )

    calls: list[tuple[str, Path]] = []

    async def fake_convert_ndjson_to_yolo(ndjson_path, output_path=None, **_kwargs):
        assert pull_datasets.os.environ.get("ULTRALYTICS_API_KEY") == "ul_secret_test_key"
        calls.append((str(ndjson_path), Path(output_path)))
        ds_dir = Path(output_path) / "imav-yolo-obb-153-deadbeef"
        _make_textured_image(ds_dir / "images" / "train" / "001.jpg", seed=10)
        _make_textured_image(ds_dir / "images" / "val" / "002.jpg", seed=11)
        (ds_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
        (ds_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)
        (ds_dir / "labels" / "train" / "001.txt").write_text(
            "0 0.2 0.2 0.4 0.2 0.4 0.4 0.2 0.4\n", encoding="utf-8"
        )
        (ds_dir / "labels" / "val" / "002.txt").write_text(
            "0 0.3 0.3 0.5 0.3 0.5 0.5 0.3 0.5\n", encoding="utf-8"
        )
        yaml_path = ds_dir / "data.yaml"
        yaml_path.write_text(
            "train: images/train\nval: images/val\nnames:\n  0: tank\n",
            encoding="utf-8",
        )
        return yaml_path

    fake_ul = types.ModuleType("ultralytics")
    fake_ul_data = types.ModuleType("ultralytics.data")
    fake_ul_conv = types.ModuleType("ultralytics.data.converter")
    fake_ul_conv.convert_ndjson_to_yolo = fake_convert_ndjson_to_yolo  # type: ignore[attr-defined]
    fake_ul_data.converter = fake_ul_conv  # type: ignore[attr-defined]
    fake_ul.data = fake_ul_data  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ul)
    monkeypatch.setitem(sys.modules, "ultralytics.data", fake_ul_data)
    monkeypatch.setitem(sys.modules, "ultralytics.data.converter", fake_ul_conv)

    cfg_path = tmp_path / "datasets_test.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "workspace": {"raw_root": str(tmp_path / "raw")},
                "sources": [
                    {
                        "name": "imav_yolo_obb_153",
                        "enabled": True,
                        "provider": "ultralytics",
                        "ul_uri": "ul://bartosz-krolik/datasets/imav-yolo-obb-153",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Also test calling from inside a running event loop (Colab/Kaggle notebook behavior!)
    async def _run_inside_loop():
        return pull_datasets.pull_all_datasets(cfg_path, raise_on_error=True)

    pulled = asyncio.run(_run_inside_loop())
    target = tmp_path / "raw" / "imav_yolo_obb_153"
    assert pulled == {"imav_yolo_obb_153": target}
    assert len(calls) == 1
    assert calls[0][0] == "ul://bartosz-krolik/datasets/imav-yolo-obb-153"
    assert (target / "images" / "train" / "001.jpg").is_file()
    assert (target / "labels" / "val" / "002.txt").is_file()
    assert (target / "data.yaml").is_file()
    data_cfg = yaml.safe_load((target / "data.yaml").read_text(encoding="utf-8"))
    assert Path(data_cfg["path"]) == target.resolve()
    assert not (tmp_path / "raw" / ".imav_yolo_obb_153_ul_stage").exists()

    # Re-running skips existing converted dataset without invoking converter again
    pulled_again = pull_datasets.pull_all_datasets(cfg_path, raise_on_error=True)
    assert pulled_again == {"imav_yolo_obb_153": target}
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# 3. Read-Only HF Upload Guard
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "ro_repo",
    [
        "Pokzy/vehicle-detection-obb-processed",
        "pokzy/vehicle-detection-obb-processed",
        "Pokzy/vehicle-detection-phase3-weights",
    ],
)
def test_hf_upload_guards_block_read_only_repos(tmp_path: Path, ro_repo: str):
    dummy_dir = tmp_path / "artifact_dir"
    dummy_dir.mkdir()
    dummy_file = dummy_dir / "file.txt"
    dummy_file.write_text("hi", encoding="utf-8")

    with pytest.raises(ValueError, match="Read-Only"):
        pull_datasets.upload_archive_to_hf(dummy_dir, repo_id=ro_repo)
    with pytest.raises(ValueError, match="Read-Only"):
        pull_datasets.upload_file_to_hf(dummy_file, repo_id=ro_repo, path_in_repo="x.txt")
    with pytest.raises(ValueError, match="Read-Only"):
        pull_datasets.upload_folder_to_hf(dummy_dir, repo_id=ro_repo, path_in_repo="phase_a_qc")


# ---------------------------------------------------------------------------
# 4. Unified Layout Support: `{split}/images`, `images/{split}` (`ul://`), and flat
# ---------------------------------------------------------------------------
def _build_layout_datasets(raw_root: Path) -> None:
    # A) Ultralytics `ul://` layout: images/{train,val} + labels/{train,val} (OBB 9-col)
    ul_dir = raw_root / "ul_obb"
    for split, seed in (("train", 20), ("val", 21)):
        _make_textured_image(ul_dir / "images" / split / "same_stem.jpg", seed=seed)
        (ul_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        cls_id = 0 if split == "train" else 1
        (ul_dir / "labels" / split / "same_stem.txt").write_text(
            f"{cls_id} 0.2 0.2 0.4 0.2 0.4 0.4 0.2 0.4\n", encoding="utf-8"
        )
    (ul_dir / "data.yaml").write_text("names:\n  0: tank\n  1: excavator\n", encoding="utf-8")

    # B) Roboflow layout: {split}/images + {split}/labels (HBB 5-col)
    rf_dir = raw_root / "rf_hbb"
    for split, seed in (("train", 30), ("valid", 31)):
        _make_textured_image(rf_dir / split / "images" / f"{split}_0.jpg", seed=seed)
        (rf_dir / split / "labels").mkdir(parents=True, exist_ok=True)
        (rf_dir / split / "labels" / f"{split}_0.txt").write_text(
            "0 0.5 0.5 0.25 0.20\n", encoding="utf-8"
        )
    (rf_dir / "data.yaml").write_text("names: ['apc']\n", encoding="utf-8")

    # C) Flat layout (no sub-splits): images/ + labels/ (HBB 5-col) with classes.txt fallback
    flat_dir = raw_root / "flat_hbb"
    _make_textured_image(flat_dir / "images" / "solo.jpg", seed=40)
    (flat_dir / "labels").mkdir(parents=True, exist_ok=True)
    (flat_dir / "labels" / "solo.txt").write_text("0 0.4 0.6 0.3 0.2\n", encoding="utf-8")
    (flat_dir / "classes.txt").write_text("military_truck\n", encoding="utf-8")


def test_inspect_contact_sheet_and_hbb2obb_support_all_three_layouts(tmp_path: Path, monkeypatch):
    import shutil
    import subprocess

    tax = Taxonomy.from_yaml(TAXONOMY_PATH)
    raw_root = tmp_path / "raw"
    _build_layout_datasets(raw_root)

    # 1) Inspection + pairing
    rep_ul = inspect_single_dataset("ul_obb", raw_root / "ul_obb", "military_generic", tax)
    assert rep_ul.detected_format == "yolo_obb_9col"
    assert rep_ul.needs_hbb2obb is False
    assert rep_ul.image_count == 2
    assert rep_ul.total_instances == 2
    assert rep_ul.split_image_counts == {"train": 1, "val": 1}

    ul_pairs = discover_image_label_pairs(raw_root / "ul_obb", include_unlabeled=False)
    assert len(ul_pairs) == 2
    for img_p, lbl_p in ul_pairs:
        assert lbl_p is not None
        assert img_p.parent.name == lbl_p.parent.name  # train matches train, val matches val!

    rep_rf = inspect_single_dataset("rf_hbb", raw_root / "rf_hbb", "military_generic", tax)
    assert rep_rf.detected_format == "yolo_hbb_5col"
    assert rep_rf.needs_hbb2obb is True
    assert rep_rf.class_counts == {"apc": 2}

    rep_flat = inspect_single_dataset("flat_hbb", raw_root / "flat_hbb", "military_generic", tax)
    assert rep_flat.detected_format == "yolo_hbb_5col"
    assert rep_flat.needs_hbb2obb is True
    assert rep_flat.split_image_counts == {"all": 1}
    assert rep_flat.class_counts == {"military_truck": 1}

    # 2) Raw Phase A Contact Sheets (OBB + HBB + flat)
    for ds_name in ("ul_obb", "rf_hbb", "flat_hbb"):
        out_jpg = tmp_path / "qc" / f"contact_sheet_{ds_name}.jpg"
        create_raw_dataset_contact_sheet(
            dataset_name=ds_name,
            dataset_dir=raw_root / ds_name,
            output_path=out_jpg,
            num_samples=16,
            cols=4,
            tile_size=160,
        )
        assert out_jpg.is_file()
        loaded = cv2.imread(str(out_jpg))
        assert loaded is not None and loaded.shape[1] == 4 * 160

    # 3) _find_split_dirs handles images/{split}, {split}/images, and flat images/
    ul_splits = {name for name, _, _ in _find_split_dirs(raw_root / "ul_obb")}
    assert ul_splits == {"train", "val"}
    rf_splits = {name for name, _, _ in _find_split_dirs(raw_root / "rf_hbb")}
    assert rf_splits == {"train", "valid"}
    flat_splits = {name for name, _, _ in _find_split_dirs(raw_root / "flat_hbb")}
    assert flat_splits == {"all"}

    # 4) run_hbb2obb_on_dataset works on Ultralytics `images/{split}` HBB + fires `on_chunk_saved`
    ul_hbb = raw_root / "ul_hbb"
    _make_textured_image(ul_hbb / "images" / "train" / "m0.jpg", seed=50, size=400)
    (ul_hbb / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (ul_hbb / "labels" / "train" / "m0.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (ul_hbb / "data.yaml").write_text("names: ['tank']\n", encoding="utf-8")

    def fake_run(cmd, check=True):
        lbl_dir = Path(cmd[cmd.index("--hbb_dir") + 1])
        out_dir = Path(cmd[cmd.index("--obb_dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        for txt in lbl_dir.glob("*.txt"):
            (out_dir / txt.name).write_text("0 0.42 0.44 0.58 0.41 0.60 0.56 0.44 0.59\n", encoding="utf-8")

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/hbb2obb")
    monkeypatch.setattr(subprocess, "run", fake_run)

    uploaded_chunks: list[Path] = []
    st = run_hbb2obb_on_dataset(
        source_name="ul_hbb",
        raw_dataset_dir=ul_hbb,
        converted_dataset_dir=tmp_path / "conv" / "ul_hbb",
        chunk_size=10,
        checkpoint_dir=tmp_path / "ckpt",
        on_chunk_saved=uploaded_chunks.append,
    )
    assert st.files_processed == 1
    assert st.boxes_kept == 1
    assert len(uploaded_chunks) == 1 and uploaded_chunks[0].is_file()

    # 5) assemble_obb_dataset preserves correct per-split class when train/val share stem in images/{split}
    proc_root = tmp_path / "assembled"
    asm_summary = assemble_obb_dataset(
        sources=[{"name": "ul_obb", "enabled": True, "mapping_profile": "military_generic"}],
        raw_root=raw_root,
        converted_root=tmp_path / "empty_conv",
        processed_root=proc_root,
        taxonomy=tax,
    )
    assert asm_summary.coarse_counts == {"armored_vehicle": 1, "heavy_construction": 1}


def test_inspect_from_config_only_sources_and_phase_a_contact_sheets(tmp_path: Path):
    raw_root = tmp_path / "raw"
    _build_layout_datasets(raw_root)
    cfg_path = tmp_path / "mini_camo.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "workspace": {"raw_root": str(raw_root)},
                "sources": [
                    {"name": "ul_obb", "enabled": True, "mapping_profile": "military_generic"},
                    {"name": "rf_hbb", "enabled": True, "mapping_profile": "military_generic"},
                    {"name": "flat_hbb", "enabled": True, "mapping_profile": "military_generic"},
                ],
            }
        ),
        encoding="utf-8",
    )

    out_json = tmp_path / "phase_a_qc" / "camo_inspection_report.json"
    reports = inspect_from_config(
        datasets_config=cfg_path,
        taxonomy_path=TAXONOMY_PATH,
        raw_root_override=raw_root,
        output_json=out_json,
        only_sources=["ul_obb", "flat_hbb"],
    )
    assert [r.name for r in reports] == ["ul_obb", "flat_hbb"]
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(loaded) == 2

    sheets = create_phase_a_contact_sheets(
        datasets_config=cfg_path,
        raw_root=raw_root,
        output_dir=tmp_path / "phase_a_qc",
        only_sources=["ul_obb", "flat_hbb"],
        num_samples=16,
        tile_size=120,
    )
    assert set(sheets.keys()) == {"ul_obb", "flat_hbb"}
    assert all(p.is_file() for p in sheets.values())


# ---------------------------------------------------------------------------
# 5. Phase A pHash Overlap Report (v2 military + full test_v2_locked + cross-candidate)
# ---------------------------------------------------------------------------
def test_phash_overlap_checks_v2_military_and_full_test_v2_locked(tmp_path: Path):
    v2_root = tmp_path / "v2_processed"
    # v2 military sources (train + val + test) mixed with VEDAI `*_co.png` files
    # (regression guard: `*_co.png` must NOT hide non-VEDAI images in merged v2 splits!)
    _make_textured_image(v2_root / "images" / "train" / "vedai_512_000000_co.png", seed=100)
    _make_textured_image(v2_root / "images" / "train" / "mv_detection_fecl_000001_t1.jpg", seed=101)
    _make_textured_image(v2_root / "images" / "val" / "vedai_512_000001_co.png", seed=106)
    _make_textured_image(v2_root / "images" / "val" / "mil_det_000002_m1.jpg", seed=102)
    _make_textured_image(v2_root / "images" / "test" / "mil_det_000003_m_test.jpg", seed=103)
    # v2 non-military locked test images (must also be checked for leakage!)
    _make_textured_image(v2_root / "images" / "test" / "aerial_vehicle_obb_000004_uav.jpg", seed=104)
    _make_textured_image(v2_root / "images" / "test" / "vedai_512_000005_co.png", seed=105)

    # Candidate 1 (`images/{split}` ul:// layout):
    # - 1 recompressed copy of mv_detection_fecl (train)
    # - 1 recompressed copy of aerial_vehicle_obb (test_v2_locked! non-military!)
    # - 1 unique image + 1 intra-dataset recompressed duplicate of that unique image
    cand_a = tmp_path / "raw" / "cand_ul"
    (cand_a / "images" / "train").mkdir(parents=True)
    (cand_a / "images" / "val").mkdir(parents=True)
    cv2.imwrite(
        str(cand_a / "images" / "train" / "dup_fecl.jpg"),
        cv2.imread(str(v2_root / "images" / "train" / "mv_detection_fecl_000001_t1.jpg")),
        [int(cv2.IMWRITE_JPEG_QUALITY), 70],
    )
    cv2.imwrite(
        str(cand_a / "images" / "val" / "leak_uav_test.jpg"),
        cv2.imread(str(v2_root / "images" / "test" / "aerial_vehicle_obb_000004_uav.jpg")),
        [int(cv2.IMWRITE_JPEG_QUALITY), 75],
    )
    _make_textured_image(cand_a / "images" / "train" / "fresh_01.jpg", seed=201)
    cv2.imwrite(
        str(cand_a / "images" / "val" / "fresh_01_copy.jpg"),
        cv2.imread(str(cand_a / "images" / "train" / "fresh_01.jpg")),
        [int(cv2.IMWRITE_JPEG_QUALITY), 85],
    )

    # Candidate 2 (flat layout, no sub-splits):
    # - 1 copy of mil_det (test_v2_locked — hits BOTH v2_military AND test_v2_locked!)
    # - 1 cross-candidate duplicate of cand_a's fresh_01.jpg
    cand_b = tmp_path / "raw" / "cand_flat"
    cand_b.mkdir(parents=True)
    cv2.imwrite(
        str(cand_b / "dup_mil_test.jpg"),
        cv2.imread(str(v2_root / "images" / "test" / "mil_det_000003_m_test.jpg")),
        [int(cv2.IMWRITE_JPEG_QUALITY), 80],
    )
    cv2.imwrite(
        str(cand_b / "cross_dup.jpg"),
        cv2.imread(str(cand_a / "images" / "train" / "fresh_01.jpg")),
        [int(cv2.IMWRITE_JPEG_QUALITY), 75],
    )

    out_json = tmp_path / "camo_phash_overlap_report.json"
    report = compute_phash_overlap_report(
        v2_processed_root=v2_root,
        candidate_dirs={"cand_ul": cand_a, "cand_flat": cand_b},
        max_distance=4,
        expected_v2_test_images=3,
        output_json=out_json,
    )

    assert out_json.is_file()
    assert report["warnings"] == []
    assert report["references"]["v2_military_total"] == 3
    assert report["references"]["test_v2_locked_total"] == 3

    a_rep = report["datasets"]["cand_ul"]
    assert a_rep["total_images"] == 4
    assert a_rep["intra_dataset_duplicates"] == 1
    assert a_rep["overlap_v2_military"]["count"] == 1
    assert a_rep["overlap_v2_military"]["by_source"] == {"mv_detection_fecl": 1}
    assert a_rep["overlap_test_v2_locked"]["count"] == 1
    assert a_rep["overlap_test_v2_locked"]["by_source"] == {"aerial_vehicle_obb": 1}
    assert a_rep["overlap_any_v2_ref_count"] == 2

    b_rep = report["datasets"]["cand_flat"]
    assert b_rep["total_images"] == 2
    assert b_rep["overlap_v2_military"]["count"] == 1
    assert b_rep["overlap_v2_military"]["by_source"] == {"mil_det": 1}
    assert b_rep["overlap_test_v2_locked"]["count"] == 1
    assert b_rep["overlap_any_v2_ref_count"] == 1

    assert len(report["cross_candidate_overlaps"]) == 1
    assert report["cross_candidate_overlaps"][0]["a_matched_in_b"] == 2  # fresh_01 + fresh_01_copy


# ---------------------------------------------------------------------------
# 6. Repo Config, Notebook Syntax & Zero-Google-Drive Integrity Tests
# ---------------------------------------------------------------------------
def test_datasets_camo_yaml_isolation_and_phase_a_sources():
    cfg = yaml.safe_load(CAMO_CONFIG_PATH.read_text(encoding="utf-8"))

    # Read-only legacy sources
    ro = cfg["read_only_sources"]
    assert ro["v2_dataset_repo"] == "Pokzy/vehicle-detection-obb-processed"
    assert ro["v2_archive_name"] == "processed_obb.tar"
    assert ro["expected_v2_test_images"] == 470
    assert ro["base_model_repo"] == "Pokzy/vehicle-detection-phase3-weights"
    assert ro["base_weights_file"] == "obb/coarse_6cls_v2_mil/best.pt"

    # Write targets (new Private HF repos only)
    st = cfg["storage"]
    assert st["dataset_repo_id"] == "Pokzy/vehicle-detection-camo-data"
    assert st["model_repo_id"] == "Pokzy/vehicle-detection-camo-models"
    assert st["archive_name"] == "processed_obb_camo.tar"
    assert st["obb_run_name"] == "coarse_6cls_camo_v1"
    assert st["sync_every_epochs"] == 10

    # Clean v2 base: xView & KIIT-MiTA must NOT be present
    source_names = {s["name"] for s in cfg["sources"]}
    assert "xview_construction" not in source_names
    assert "kiit_mita" not in source_names

    # Exact 5 Phase A candidates
    by_name = {s["name"]: s for s in cfg["sources"]}
    assert cfg["phase_a"]["candidate_sources"] == [
        "imav_yolo_obb_153",
        "uav_obb_urban_vehicle",
        "zdania_obb",
        "amad5_aerial_military",
        "military_vehicle_v1i",
    ]
    assert by_name["imav_yolo_obb_153"]["ul_uri"] == "ul://bartosz-krolik/datasets/imav-yolo-obb-153"
    assert (
        by_name["uav_obb_urban_vehicle"]["kaggle_slug"]
        == "jocelyndumlao/uav-obb-urban-vehicle-detection-dataset"
    )
    assert by_name["zdania_obb"]["ul_uri"] == "ul://badger-34/datasets/zdania"
    assert (
        by_name["amad5_aerial_military"]["kaggle_slug"]
        == "rupankarmajumdar/amad-5-aerial-military-asset-detection-dataset"
    )
    assert (
        by_name["military_vehicle_v1i"]["ul_uri"]
        == "ul://oleksandr-halchenko/datasets/military-vehiclev1iyolov11"
    )


def test_camo_notebook_valid_syntax_and_zero_google_drive_across_repo():
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 10

    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        compile(src, f"camo_workbench.ipynb::cell_{idx}", "exec")
        assert "drive.mount" not in src
        assert "/content/drive" not in src

    # Verify zero Google Drive references in all Python & YAML files under src/ and configs/
    for folder in (REPO_ROOT / "src", REPO_ROOT / "configs"):
        for path in folder.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".py", ".yaml", ".yml"}:
                text = path.read_text(encoding="utf-8", errors="ignore")
                assert "drive.mount" not in text, f"Found drive.mount in {path}"
                assert "/content/drive" not in text, f"Found /content/drive in {path}"
