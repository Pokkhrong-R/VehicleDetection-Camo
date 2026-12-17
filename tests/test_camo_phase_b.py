"""Unit tests for VehicleDetection-Camo Phase B pipeline:
1. Finalized taxonomy mappings (`imav_yolo_obb_153` incl. CCF hard-negative, `military_vehicle_v1i`)
2. `datasets_camo.yaml` Phase B approvals, disabled rejected sources, cap=2000, LR/warmup, anti-shortcut config
3. Pre-SAM intra-dataset pHash dedup + deterministic `max_images` subset staging
4. SAM QC JSON report (drop/mask rate) & SAM QC contact sheet
5. Train-only anti-shortcut Foliage Occlusion Augmentation (15-45% OBB coverage, exact OBB preservation,
   zero val/test modification, idempotency, `foliage_aug_qc.jpg`)
6. End-to-end Phase B assembly (`v2_base_obb` with `vedai_512_*_co.png` + `imav` + `military_v1i` + locked test)
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import yaml

from vehicle_detection.data.assemble_obb_dataset import (
    assemble_obb_dataset,
    build_test_lock_manifest,
)
from vehicle_detection.data.convert_hbb2obb import (
    prepare_deduped_hbb_subset,
    run_hbb2obb_on_dataset,
)
from vehicle_detection.data.foliage_occlusion import (
    AUG_PREFIX,
    apply_foliage_occlusion_to_train_split,
)
from vehicle_detection.data.visual_qc import create_raw_dataset_contact_sheet
from vehicle_detection.taxonomy import Taxonomy

REPO_ROOT = Path(__file__).resolve().parents[1]
TAXONOMY_PATH = REPO_ROOT / "configs" / "taxonomy.yaml"
CAMO_CONFIG_PATH = REPO_ROOT / "configs" / "datasets_camo.yaml"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "camo_workbench.ipynb"


def _make_textured_image(path: Path, seed: int, size: tuple[int, int] = (320, 320)) -> Path:
    rng = np.random.default_rng(seed)
    h, w = size
    # Multi-frequency aerial-like olive/earth texture so pHash & vegetation harmonization work realistically
    coarse = rng.integers(55, 165, size=(16, 16, 3), dtype=np.uint8)
    img = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = int(rng.integers(w // 4, 3 * w // 4)), int(rng.integers(h // 4, 3 * h // 4))
    cv2.rectangle(img, (cx - 40, cy - 25), (cx + 40, cy + 25), (85, 110, 95), -1)
    cv2.circle(img, (w - cx, h - cy), 22, (45, 70, 50), -1)
    wave = (np.sin(xx / 14.0 + seed) * 14.0 + np.cos(yy / 18.0 - seed) * 14.0).astype(np.int16)
    img = np.clip(img.astype(np.int16) + wave[..., None], 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 1. Taxonomy Mappings & Phase B Config Integrity
# ---------------------------------------------------------------------------
def test_phase_b_taxonomy_mappings_imav_and_military_v1i():
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)

    # imav_yolo_obb_153: VBL -> armored_vehicle, VT4/VLTT/GBC180 -> military_utility, CCF -> civilian_heavy
    assert tax.map_dataset_label("imav_yolo_obb_153", "VBL") == (3, "armored_vehicle", "apc_wheeled")
    assert tax.map_dataset_label("imav_yolo_obb_153", "VT4") == (2, "military_utility", "ltv_humvee")
    assert tax.map_dataset_label("imav_yolo_obb_153", "VLTT") == (2, "military_utility", "ltv_humvee")
    assert tax.map_dataset_label("imav_yolo_obb_153", "GBC180") == (2, "military_utility", "military_truck")
    assert tax.map_dataset_label("imav_yolo_obb_153", "CCF") == (1, "civilian_heavy", "truck_cargo")

    # military_vehicle_v1i: single class -> armored_vehicle
    assert tax.map_dataset_label("military_vehicle_v1i", "military-vehicle") == (3, "armored_vehicle", None)


def test_datasets_camo_yaml_phase_b_approval_and_caps():
    cfg = yaml.safe_load(CAMO_CONFIG_PATH.read_text(encoding="utf-8"))
    by_name = {s["name"]: s for s in cfg["sources"]}

    # Approved Phase B datasets
    assert by_name["imav_yolo_obb_153"]["enabled"] is True
    assert by_name["imav_yolo_obb_153"]["mapping_profile"] == "imav_yolo_obb_153"
    assert by_name["military_vehicle_v1i"]["enabled"] is True
    assert by_name["military_vehicle_v1i"]["mapping_profile"] == "military_vehicle_v1i"
    assert by_name["military_vehicle_v1i"]["max_images"] == 2000
    assert by_name["military_vehicle_v1i"]["pre_sam_phash_dedup"] is True

    # Rejected Phase A candidates must be disabled
    for rejected in ("uav_obb_urban_vehicle", "zdania_obb", "amad5_aerial_military"):
        assert by_name[rejected]["enabled"] is False

    # Phase B section & fine-tuning hyperparams
    pb = cfg["phase_b"]
    assert pb["approved_sources"] == ["imav_yolo_obb_153", "military_vehicle_v1i"]
    assert pb["train_lr0"] == 0.0025
    assert pb["train_warmup_epochs"] == 3
    assert cfg["storage"]["phase_b_qc_prefix"] == "phase_b_qc"

    # Anti-shortcut foliage occlusion settings
    fo = cfg["foliage_occlusion"]
    assert fo["enabled"] is True
    assert 0.35 <= float(fo["military_apply_prob"]) <= 0.40
    assert 0.15 <= float(fo["civilian_apply_prob"]) <= 0.20
    assert float(fo["min_occlusion_ratio"]) == 0.15
    assert float(fo["max_occlusion_ratio"]) == 0.45

    # Verify notebook references warmup_epochs and phase_b_qc
    nb_text = NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert "prepare_deduped_hbb_subset" in nb_text
    assert "apply_foliage_occlusion_to_train_split" in nb_text
    assert "foliage_aug_qc.jpg" in nb_text
    assert "warmup_epochs" in nb_text


# ---------------------------------------------------------------------------
# 2. Pre-SAM Intra-Dataset pHash Dedup + Seeded Cap
# ---------------------------------------------------------------------------
def test_prepare_deduped_hbb_subset_dedups_and_caps_deterministically(tmp_path: Path):
    raw_dir = tmp_path / "raw" / "military_vehicle_v1i"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "data.yaml").write_text("names:\n  0: military-vehicle\n", encoding="utf-8")

    # 6 unique images across train/val + 2 near-duplicate recompressed copies (total = 8)
    for idx in range(6):
        split = "train" if idx < 4 else "val"
        img_p = _make_textured_image(raw_dir / "images" / split / f"uniq_{idx}.jpg", seed=300 + idx * 17)
        lbl_p = raw_dir / "labels" / split / f"uniq_{idx}.txt"
        lbl_p.parent.mkdir(parents=True, exist_ok=True)
        lbl_p.write_text("0 0.5 0.5 0.3 0.2\n", encoding="utf-8")
        if idx < 2:
            dup_img = raw_dir / "images" / "train" / f"dup_{idx}.jpg"
            cv2.imwrite(
                str(dup_img),
                cv2.imread(str(img_p)),
                [int(cv2.IMWRITE_JPEG_QUALITY), 85],
            )
            (raw_dir / "labels" / "train" / f"dup_{idx}.txt").write_text(
                "0 0.5 0.5 0.3 0.2\n", encoding="utf-8"
            )

    staged_dir = tmp_path / "pre_sam_staged" / "military_vehicle_v1i"
    summary = prepare_deduped_hbb_subset(
        raw_dataset_dir=raw_dir,
        staged_dir=staged_dir,
        max_images=4,
        phash_max_distance=4,
        seed=42,
    )

    assert summary["total_images"] == 8
    assert summary["intra_duplicates_removed"] == 2
    assert summary["unique_images"] == 6
    assert summary["selected_images"] == 4
    assert (staged_dir / "data.yaml").is_file()
    assert (staged_dir / "prep_manifest.json").is_file()

    # Re-running with identical params reuses the staged manifest deterministically
    summary_reused = prepare_deduped_hbb_subset(
        raw_dataset_dir=raw_dir,
        staged_dir=staged_dir,
        max_images=4,
        phash_max_distance=4,
        seed=42,
    )
    assert summary_reused["selected_rel_paths"] == summary["selected_rel_paths"]


# ---------------------------------------------------------------------------
# 3. SAM QC Report (Drop / Mask Rate) & SAM QC Contact Sheet
# ---------------------------------------------------------------------------
def test_run_hbb2obb_writes_sam_qc_report_and_contact_sheet(tmp_path: Path, monkeypatch):
    staged_dir = tmp_path / "staged_mil"
    _make_textured_image(staged_dir / "images" / "train" / "frame_01.jpg", seed=501)
    (staged_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    # 2 HBBs: first converts to valid rotated OBB, second converts to tiny box (<20px -> dropped & masked)
    (staged_dir / "labels" / "train" / "frame_01.txt").write_text(
        "0 0.50 0.50 0.30 0.20\n0 0.15 0.15 0.04 0.04\n", encoding="utf-8"
    )
    (staged_dir / "data.yaml").write_text("names:\n  0: military-vehicle\n", encoding="utf-8")

    monkeypatch.setattr(shutil, "which", lambda cmd: "hbb2obb" if cmd == "hbb2obb" else None)

    def _fake_sam_run(cmd, check=True):
        out_idx = cmd.index("--obb_dir") + 1
        out_dir = Path(cmd[out_idx])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "frame_01.txt").write_text(
            "0 0.40 0.42 0.62 0.46 0.60 0.60 0.38 0.56\n"
            "0 0.14 0.14 0.16 0.14 0.16 0.16 0.14 0.16\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _fake_sam_run)

    conv_dir = tmp_path / "converted_obb" / "military_vehicle_v1i"
    report_json = tmp_path / "phase_b_qc" / "sam_qc_report_military_vehicle_v1i.json"
    stats = run_hbb2obb_on_dataset(
        source_name="military_vehicle_v1i",
        raw_dataset_dir=staged_dir,
        converted_dataset_dir=conv_dir,
        min_side_px=20.0,
        on_dropped_boxes="mask_objects",
        report_json=report_json,
    )

    assert stats.boxes_kept == 1
    assert stats.small_boxes_dropped == 1
    assert stats.images_masked_missing_label == 1
    assert report_json.is_file()

    rep = json.loads(report_json.read_text(encoding="utf-8"))
    assert rep["box_drop_rate_pct"] == 50.0
    assert rep["image_mask_rate_pct"] == 100.0
    assert rep["converted_images_on_disk"] == 1
    assert rep["converted_boxes_on_disk"] == 1

    qc_jpg = tmp_path / "phase_b_qc" / "sam_qc_military_vehicle_v1i.jpg"
    create_raw_dataset_contact_sheet(
        dataset_name="military_vehicle_v1i",
        dataset_dir=conv_dir,
        output_path=qc_jpg,
        num_samples=16,
        cols=4,
        tile_size=160,
        header_prefix="Phase B SAM OBB QC",
    )
    assert qc_jpg.is_file()


# ---------------------------------------------------------------------------
# 4. Foliage Occlusion Augmentation (Train-Only, Anti-Shortcut, Preserves OBB)
# ---------------------------------------------------------------------------
def test_foliage_occlusion_train_only_anti_shortcut_and_preserves_obb_labels(tmp_path: Path):
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)
    proc = tmp_path / "processed_obb_camo"

    # Build train split: 10 military images + 10 civilian-only images
    obb_box = "0.320000 0.380000 0.680000 0.400000 0.660000 0.620000 0.300000 0.600000"
    for i in range(10):
        _make_textured_image(proc / "images" / "train" / f"mil_{i:02d}.jpg", seed=700 + i)
        (proc / "labels" / "train").mkdir(parents=True, exist_ok=True)
        cls_id = 3 if i % 2 == 0 else 2  # armored_vehicle / military_utility
        (proc / "labels" / "train" / f"mil_{i:02d}.txt").write_text(
            f"{cls_id} {obb_box}\n", encoding="utf-8"
        )
    for i in range(10):
        _make_textured_image(proc / "images" / "train" / f"civ_{i:02d}.jpg", seed=800 + i)
        cls_id = 0 if i % 2 == 0 else 1  # civilian_light / civilian_heavy
        (proc / "labels" / "train" / f"civ_{i:02d}.txt").write_text(
            f"{cls_id} {obb_box}\n", encoding="utf-8"
        )

    # Build val & test_v2_locked splits and fingerprint every file
    protected_hashes: dict[Path, str] = {}
    for split, base_seed in (("val", 900), ("test", 950)):
        for i in range(3):
            img_p = _make_textured_image(
                proc / "images" / split / f"{split}_{i:02d}.jpg", seed=base_seed + i
            )
            lbl_p = proc / "labels" / split / f"{split}_{i:02d}.txt"
            lbl_p.parent.mkdir(parents=True, exist_ok=True)
            lbl_p.write_text(f"3 {obb_box}\n", encoding="utf-8")
            protected_hashes[img_p] = _sha256(img_p)
            protected_hashes[lbl_p] = _sha256(lbl_p)

    qc_jpg = tmp_path / "phase_b_qc" / "foliage_aug_qc.jpg"
    rep_json = tmp_path / "phase_b_qc" / "foliage_occlusion_report.json"

    summary = apply_foliage_occlusion_to_train_split(
        processed_root=proc,
        taxonomy=tax,
        military_apply_prob=0.50,
        civilian_apply_prob=0.30,
        min_occlusion_ratio=0.15,
        max_occlusion_ratio=0.45,
        seed=42,
        qc_contact_sheet_path=qc_jpg,
        qc_samples=16,
        qc_cols=4,
        qc_tile_size=160,
        report_json=rep_json,
    )

    # Anti-shortcut: BOTH military and civilian images augmented
    assert summary.train_original_images == 20
    assert summary.train_military_images == 10
    assert summary.train_civilian_only_images == 10
    assert summary.augmented_military_images > 0
    assert summary.augmented_civilian_images > 0
    assert summary.augmented_total_images == (
        summary.augmented_military_images + summary.augmented_civilian_images
    )
    assert qc_jpg.is_file()
    assert rep_json.is_file()

    # Every actual occlusion ratio lands cleanly within controlled band around 15-45%
    assert summary.occlusion_ratios
    for r in summary.occlusion_ratios:
        assert 0.12 <= r <= 0.52

    # Every augmented copy preserves exact full-vehicle OBB labels and modifies image pixels
    for entry in summary.augmented_entries:
        orig_img = cv2.imread(str(proc / "images" / "train" / entry["orig_image"]))
        aug_img = cv2.imread(str(proc / "images" / "train" / entry["aug_image"]))
        assert orig_img is not None and aug_img is not None
        assert orig_img.shape == aug_img.shape
        assert float(np.mean(np.abs(orig_img.astype(np.float32) - aug_img.astype(np.float32)))) > 0.5

        orig_lbl = (proc / "labels" / "train" / f"{Path(entry['orig_image']).stem}.txt").read_text(
            encoding="utf-8"
        )
        aug_lbl = (proc / "labels" / "train" / entry["aug_label"]).read_text(encoding="utf-8")
        assert aug_lbl == orig_lbl

    # Val and test_v2_locked MUST remain 100% untouched (zero new files, identical byte hashes)
    for split in ("val", "test"):
        assert not list((proc / "images" / split).glob(f"{AUG_PREFIX}*"))
        assert not list((proc / "labels" / split).glob(f"{AUG_PREFIX}*"))
    for path, expected_hash in protected_hashes.items():
        assert _sha256(path) == expected_hash

    # Idempotency: re-running cleans old foliage_aug_* and produces exact same count (no recursion!)
    summary_rerun = apply_foliage_occlusion_to_train_split(
        processed_root=proc,
        taxonomy=tax,
        military_apply_prob=0.50,
        civilian_apply_prob=0.30,
        min_occlusion_ratio=0.15,
        max_occlusion_ratio=0.45,
        seed=42,
    )
    assert summary_rerun.train_original_images == 20
    assert summary_rerun.augmented_total_images == summary.augmented_total_images
    assert not list((proc / "images" / "train").glob(f"{AUG_PREFIX}{AUG_PREFIX}*"))


# ---------------------------------------------------------------------------
# 5. End-to-End Phase B Assembly (`v2_base_obb` with `_co.png` + `imav` + `mil_v1i` + Locked Test)
# ---------------------------------------------------------------------------
def test_assemble_v2_base_with_vedai_co_plus_imav_and_military_v1i(tmp_path: Path):
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)
    tax.dataset_mappings["v2_identity_6cls"] = {
        cname: {"coarse": cname, "fine": None} for cname in tax.coarse_name_to_id
    }

    obb_box = "0.25 0.25 0.55 0.25 0.55 0.45 0.25 0.45"
    conv_root = tmp_path / "converted_obb"
    raw_root = tmp_path / "raw"

    # 1) Clean v2_base_obb with mixed VEDAI `*_co.png` + military `mv_detection_fecl` + locked test
    v2_dir = conv_root / "v2_base_obb"
    v2_dir.mkdir(parents=True, exist_ok=True)
    (v2_dir / "dataset.yaml").write_text(
        yaml.safe_dump({"names": {cid: c.name for cid, c in tax.coarse_classes.items()}}),
        encoding="utf-8",
    )
    v2_files = [
        ("train", "vedai_512_0001_co.png", 0, 1001),
        ("train", "mv_detection_fecl_0002.jpg", 3, 1002),
        ("val", "mil_det_0003.jpg", 2, 1003),
        ("test", "vedai_512_0004_co.png", 0, 1004),
        ("test", "mv_detection_fecl_0005.jpg", 3, 1005),
    ]
    for split, fname, cls_id, seed in v2_files:
        _make_textured_image(v2_dir / "images" / split / fname, seed=seed)
        lbl = v2_dir / "labels" / split / f"{Path(fname).stem}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text(f"{cls_id} {obb_box}\n", encoding="utf-8")

    lock_manifest = tmp_path / "v2_test_lock_manifest.jsonl"
    lock_stats = build_test_lock_manifest(v2_dir, lock_manifest)
    assert lock_stats["images"] == 2

    # 2) imav_yolo_obb_153 (raw OBB in `images/{split}` layout, incl. VBL + VT4 + CCF hard-negative)
    imav_dir = raw_root / "imav_yolo_obb_153"
    imav_dir.mkdir(parents=True, exist_ok=True)
    (imav_dir / "data.yaml").write_text(
        "names:\n  0: VBL\n  1: VT4\n  2: CCF\n", encoding="utf-8"
    )
    _make_textured_image(imav_dir / "images" / "train" / "imav_01.jpg", seed=1101)
    (imav_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (imav_dir / "labels" / "train" / "imav_01.txt").write_text(
        f"0 {obb_box}\n1 {obb_box}\n2 {obb_box}\n", encoding="utf-8"
    )

    # 3) SAM-converted military_vehicle_v1i (in converted_root)
    mil_conv = conv_root / "military_vehicle_v1i"
    mil_conv.mkdir(parents=True, exist_ok=True)
    (mil_conv / "data.yaml").write_text("names:\n  0: military-vehicle\n", encoding="utf-8")
    _make_textured_image(mil_conv / "train" / "images" / "mil_01.jpg", seed=1201)
    (mil_conv / "train" / "labels").mkdir(parents=True, exist_ok=True)
    (mil_conv / "train" / "labels" / "mil_01.txt").write_text(f"0 {obb_box}\n", encoding="utf-8")

    proc_root = tmp_path / "processed_obb_camo"
    asm = assemble_obb_dataset(
        sources=[
            {"name": "v2_base_obb", "enabled": True, "mapping_profile": "v2_identity_6cls"},
            {"name": "imav_yolo_obb_153", "enabled": True, "mapping_profile": "imav_yolo_obb_153"},
            {
                "name": "military_vehicle_v1i",
                "enabled": True,
                "mapping_profile": "military_vehicle_v1i",
                "max_images": 2000,
            },
        ],
        raw_root=raw_root,
        converted_root=conv_root,
        processed_root=proc_root,
        taxonomy=tax,
        lock_test_manifest=lock_manifest,
    )

    # All 7 images survive (VEDAI _co.png did NOT hide non-VEDAI v2 images!)
    assert asm.kept_images == 7
    assert asm.locked_test_matched == 2
    assert asm.locked_test_missing == 0
    assert asm.split_counts["test"] == 2
    # CCF mapped to civilian_heavy, VBL + military-vehicle + 2x v2 -> armored_vehicle (4 total)
    assert asm.coarse_counts["civilian_heavy"] == 1
    assert asm.coarse_counts["military_utility"] == 2
    assert asm.coarse_counts["armored_vehicle"] == 4
    assert asm.coarse_counts["civilian_light"] == 2
