import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vehicle_detection.data.assemble_obb_dataset import (
    ImageRecord,
    ObjectAnnotation,
    assemble_obb_dataset,
    build_test_lock_manifest,
    compute_phash_bits,
    deduplicate_records,
    hamming_distance,
    load_lock_test_manifest,
    phash_bits_to_hex,
)
from vehicle_detection.data import assemble_obb_dataset as assemble_module
from vehicle_detection.data.convert_hbb2obb import (
    _find_split_dirs,
    _split_hbb_and_direct_obb_lines,
    run_hbb2obb_on_dataset,
    validate_and_filter_obb_file,
)
from vehicle_detection.data.extract_rotated_crops import extract_crops_from_manifest
from vehicle_detection.data.inspect_datasets import _load_yolo_names, inspect_single_dataset
from vehicle_detection.data.select_yolo_subset import select_flat_yolo_subset
from vehicle_detection.data.visual_qc import create_visual_qc_grid
from vehicle_detection.taxonomy import Taxonomy

TAXONOMY_PATH = Path(__file__).resolve().parents[1] / "configs" / "taxonomy.yaml"


def _make_textured_image(path: Path, seed: int, size: int = 256) -> None:
    rng = np.random.default_rng(seed)
    # Build distinct low-frequency spatial pattern + high-frequency texture so each seed is visually unique
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    freq_x = 1.0 + (seed % 5) * 0.7
    freq_y = 1.0 + ((seed // 5) % 5) * 0.7
    phase = float(seed) * 1.13
    wave = 127.5 + 85.0 * np.sin(2 * np.pi * freq_x * xx / size + phase) * np.cos(
        2 * np.pi * freq_y * yy / size - phase
    )
    noise = rng.integers(-25, 25, size=(size, size, 3), dtype=np.int16)
    img = np.clip(wave[:, :, None] + noise, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def test_inspect_detects_hbb_vs_obb_vs_dota(tmp_path: Path):
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)

    # 1) 5-col HBB Roboflow-style dataset
    hbb_dir = tmp_path / "rf_hbb"
    _make_textured_image(hbb_dir / "train" / "images" / "a.jpg", seed=1)
    (hbb_dir / "train" / "labels").mkdir(parents=True, exist_ok=True)
    (hbb_dir / "train" / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.1\n1 0.2 0.2 0.1 0.1\n", encoding="utf-8")
    (hbb_dir / "data.yaml").write_text("names: ['tank', 'trench']\n", encoding="utf-8")

    r_hbb = inspect_single_dataset("rf_hbb", hbb_dir, "mv_detection_fecl", tax)
    assert r_hbb.detected_format == "yolo_hbb_5col"
    assert r_hbb.needs_hbb2obb is True
    assert r_hbb.mapped_coarse_counts == {"armored_vehicle": 1}
    assert r_hbb.unmapped_classes == {"trench": 1}

    # 2) 9-col OBB dataset
    obb_dir = tmp_path / "rf_obb"
    _make_textured_image(obb_dir / "train" / "images" / "b.jpg", seed=2)
    (obb_dir / "train" / "labels").mkdir(parents=True, exist_ok=True)
    (obb_dir / "train" / "labels" / "b.txt").write_text(
        "0 0.2 0.2 0.4 0.25 0.35 0.45 0.15 0.4\n", encoding="utf-8"
    )
    (obb_dir / "data.yaml").write_text("names: ['panzer']\n", encoding="utf-8")

    r_obb = inspect_single_dataset("rf_obb", obb_dir, "mil_det", tax)
    assert r_obb.detected_format == "yolo_obb_9col"
    assert r_obb.needs_hbb2obb is False

    # 3) DOTA dataset
    dota_dir = tmp_path / "fair1m_mini"
    _make_textured_image(dota_dir / "images" / "c.png", seed=3)
    (dota_dir / "labels").mkdir(parents=True, exist_ok=True)
    (dota_dir / "labels" / "c.txt").write_text(
        "40 40 120 40 120 90 40 90 Excavator 0\n", encoding="utf-8"
    )
    r_dota = inspect_single_dataset("fair1m_mini", dota_dir, "fair1m", tax)
    assert r_dota.detected_format == "dota_poly"
    assert r_dota.needs_hbb2obb is False
    assert r_dota.mapped_coarse_counts == {"heavy_construction": 1}


def test_hbb2obb_filter_drops_small_0deg_fallback_and_bad_area(tmp_path: Path):
    hbb_lbl = tmp_path / "in_hbb.txt"
    obb_lbl = tmp_path / "raw_obb.txt"
    out_lbl = tmp_path / "clean_obb.txt"

    # Image 1000 x 1000:
    # Box 0: valid rotated OBB (~60x40 px) inside HBB (~80x80 px -> area ratio ~0.375)
    # Box 1: tiny box (~10x10 px -> < 20px min_side) -> must drop
    # Box 2: exact 0-degree HBB fallback -> must drop
    # Box 3: collapsed mask (area ratio < 0.15) -> must drop
    hbb_lbl.write_text(
        "0 0.50 0.50 0.08 0.08\n"
        "0 0.20 0.20 0.02 0.02\n"
        "0 0.70 0.70 0.10 0.10\n"
        "0 0.30 0.70 0.20 0.20\n",
        encoding="utf-8",
    )
    obb_lbl.write_text(
        "0 0.47 0.49 0.52 0.46 0.54 0.50 0.49 0.53\n"
        "0 0.195 0.195 0.205 0.195 0.205 0.205 0.195 0.205\n"
        "0 0.65 0.65 0.75 0.65 0.75 0.75 0.65 0.75\n"
        "0 0.29 0.69 0.315 0.69 0.315 0.715 0.29 0.715\n",
        encoding="utf-8",
    )

    stats = validate_and_filter_obb_file(
        obb_label_path=obb_lbl,
        hbb_label_path=hbb_lbl,
        image_size=(1000, 1000),
        output_label_path=out_lbl,
        min_side_px=20.0,
        min_area_ratio=0.15,
        max_area_ratio=1.35,
        reject_axis_aligned_fallback=True,
    )
    assert stats.boxes_kept == 1
    assert stats.small_boxes_dropped == 1
    assert stats.axis_fallback_dropped == 1
    assert stats.area_ratio_dropped == 1
    kept = out_lbl.read_text(encoding="utf-8").strip().splitlines()
    assert len(kept) == 1
    assert len(kept[0].split()) == 9


def test_phash_deduplication_removes_near_duplicates(tmp_path: Path):
    p1 = tmp_path / "img1.jpg"
    p2 = tmp_path / "img1_recompressed.jpg"
    p3 = tmp_path / "img2_distinct.jpg"
    _make_textured_image(p1, seed=10)
    # Re-encode p1 at lower JPEG quality (simulates cross-dataset duplicate)
    img1 = cv2.imread(str(p1))
    cv2.imwrite(str(p2), img1, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
    _make_textured_image(p3, seed=99)

    dummy_obj = [ObjectAnnotation(3, "armored_vehicle", "mbt_tank", [0.1, 0.1, 0.2, 0.1, 0.2, 0.2, 0.1, 0.2])]
    records = [
        ImageRecord("src_a", p1, dummy_obj, compute_phash_bits(img1)),
        ImageRecord("src_b", p2, dummy_obj, compute_phash_bits(cv2.imread(str(p2)))),
        ImageRecord("src_b", p3, dummy_obj, compute_phash_bits(cv2.imread(str(p3)))),
    ]
    deduped, removed = deduplicate_records(records, max_distance=4)
    assert removed == 1
    assert len(deduped) == 2


def test_assemble_visual_qc_and_stage2_crop_handoff(tmp_path: Path):
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)
    raw_root = tmp_path / "raw"
    conv_root = tmp_path / "converted"
    proc_root = tmp_path / "processed"
    crops_root = tmp_path / "crops"

    # Source 1 (FAIR1M DOTA): 4 distinct images with Excavator -> heavy_construction
    s1 = raw_root / "fair1m"
    for i in range(4):
        _make_textured_image(s1 / "images" / f"f{i}.png", seed=100 + i)
        (s1 / "labels").mkdir(parents=True, exist_ok=True)
        (s1 / "labels" / f"f{i}.txt").write_text(
            "60 60 140 60 140 120 60 120 Excavator 0\n", encoding="utf-8"
        )

    # Source 2 (Converted Roboflow OBB): 4 distinct images with Tank + AFV
    s2 = conv_root / "mv_detection_fecl"
    s2.mkdir(parents=True, exist_ok=True)
    (s2 / "data.yaml").write_text("names: ['tank', 'apc/ifv']\n", encoding="utf-8")
    for i in range(4):
        _make_textured_image(s2 / "train" / "images" / f"m{i}.jpg", seed=200 + i)
        (s2 / "train" / "labels").mkdir(parents=True, exist_ok=True)
        (s2 / "train" / "labels" / f"m{i}.txt").write_text(
            "0 0.20 0.20 0.50 0.25 0.45 0.55 0.15 0.50\n"
            "1 0.60 0.60 0.85 0.62 0.82 0.88 0.58 0.85\n",
            encoding="utf-8",
        )

    sources = [
        {"name": "fair1m", "enabled": True, "mapping_profile": "fair1m"},
        {"name": "mv_detection_fecl", "enabled": True, "mapping_profile": "mv_detection_fecl"},
    ]
    summary = assemble_obb_dataset(
        sources=sources,
        raw_root=raw_root,
        converted_root=conv_root,
        processed_root=proc_root,
        taxonomy=tax,
    )
    assert summary.kept_images == 8
    assert summary.coarse_counts == {"armored_vehicle": 8, "heavy_construction": 4}
    assert summary.fine_counts == {"heavy_construction": 4, "mbt_tank": 4}
    assert (proc_root / "dataset.yaml").exists()
    assert (proc_root / "fine_labels_manifest.jsonl").exists()

    # Visual QC grid
    qc_out = proc_root / "visual_qc_grid.jpg"
    create_visual_qc_grid(proc_root, tax, qc_out, num_samples=6, cols=3, tile_size=240)
    assert qc_out.exists()

    # Stage 2 handoff via manifest (preserves split & fine_species)
    saved, _ = extract_crops_from_manifest(
        processed_root=proc_root,
        manifest_path=proc_root / "fine_labels_manifest.jsonl",
        output_dir=crops_root,
        min_crop_px=16,
        min_sharpness=1.0,
    )
    assert saved == 8  # 4 heavy_construction + 4 mbt_tank (4 apc/ifv had fine=None -> skipped)
    all_crop_files = list(crops_root.rglob("*.jpg"))
    assert len(all_crop_files) == 8
    species_dirs = {p.parent.name for p in all_crop_files}
    assert species_dirs == {"heavy_construction", "mbt_tank"}


def test_hbb2obb_keeps_genuine_0deg_vehicle_and_handles_missing_labels(tmp_path: Path):
    img_path = tmp_path / "scene.png"
    _make_textured_image(img_path, seed=55, size=500)
    img = cv2.imread(str(img_path))

    hbb_lbl = tmp_path / "in_hbb.txt"
    obb_lbl = tmp_path / "raw_obb.txt"

    # Box 0: genuine 0-degree vehicle (SAM mask is tighter than HBB -> MUST BE KEPT!)
    # Box 1: exact HBB rectangle fallback -> MUST BE DROPPED
    # Box 2: tiny box (<20px) -> MUST BE DROPPED
    hbb_lbl.write_text(
        "0 0.50 0.50 0.20 0.12\n"
        "0 0.20 0.20 0.10 0.10\n"
        "0 0.80 0.80 0.02 0.02\n",
        encoding="utf-8",
    )
    obb_lbl.write_text(
        "0 0.41 0.45 0.59 0.45 0.59 0.55 0.41 0.55\n"  # 0-deg axis-aligned, tighter than HBB
        "0 0.15 0.15 0.25 0.15 0.25 0.25 0.15 0.25\n"  # exact HBB fallback
        "0 0.79 0.79 0.81 0.79 0.81 0.81 0.79 0.81\n", # 10x10 px < 20px
        encoding="utf-8",
    )

    # Mode 1: mask_objects -> keeps genuine 0-deg box & masks dropped boxes on output image
    out_lbl_mask = tmp_path / "out_mask.txt"
    out_img_mask = tmp_path / "out_mask.png"
    st_mask = validate_and_filter_obb_file(
        obb_label_path=obb_lbl,
        hbb_label_path=hbb_lbl,
        image_size=(500, 500),
        output_label_path=out_lbl_mask,
        min_side_px=20.0,
        reject_axis_aligned_fallback=True,
        image_bgr=img,
        output_image_path=out_img_mask,
        on_dropped_boxes="mask_objects",
        warn_dropped_per_image=2,
    )
    assert st_mask.boxes_kept == 1
    assert st_mask.axis_fallback_dropped == 1
    assert st_mask.small_boxes_dropped == 1
    assert st_mask.images_warned_missing_label == 1
    assert st_mask.images_masked_missing_label == 1
    assert out_img_mask.exists()

    # Verify dropped region (box 1: x=75..125, y=75..125) was painted flat (per-channel spatial std == 0)
    masked_loaded = cv2.imread(str(out_img_mask))
    assert float(np.std(masked_loaded[80:120, 80:120], axis=(0, 1)).max()) == 0.0

    # Mode 2: drop_image -> drops entire image when >= 2 boxes are dropped
    out_lbl_drop = tmp_path / "out_drop.txt"
    st_drop = validate_and_filter_obb_file(
        obb_label_path=obb_lbl,
        hbb_label_path=hbb_lbl,
        image_size=(500, 500),
        output_label_path=out_lbl_drop,
        min_side_px=20.0,
        reject_axis_aligned_fallback=True,
        on_dropped_boxes="drop_image",
        warn_dropped_per_image=2,
    )
    assert st_drop.images_dropped_missing_label == 1
    assert st_drop.boxes_kept == 0
    assert not out_lbl_drop.exists()


def test_assemble_respects_seeded_max_images_cap(tmp_path: Path):
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)
    raw_root = tmp_path / "raw"
    conv_root = tmp_path / "converted"
    proc_a = tmp_path / "proc_a"
    proc_b = tmp_path / "proc_b"

    src_dir = raw_root / "aerial_vehicle_obb"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "data.yaml").write_text("names: ['car']\n", encoding="utf-8")
    for i in range(10):
        _make_textured_image(src_dir / "images" / f"img_{i:02d}.jpg", seed=300 + i * 7)
        (src_dir / "labels").mkdir(parents=True, exist_ok=True)
        (src_dir / "labels" / f"img_{i:02d}.txt").write_text(
            "0 0.2 0.2 0.4 0.2 0.4 0.4 0.2 0.4\n", encoding="utf-8"
        )

    sources = [
        {
            "name": "aerial_vehicle_obb",
            "enabled": True,
            "mapping_profile": "aerial_vehicle_obb",
            "max_images": 4,
        }
    ]
    sum_a = assemble_obb_dataset(sources, raw_root, conv_root, proc_a, tax, seed=42)
    sum_b = assemble_obb_dataset(sources, raw_root, conv_root, proc_b, tax, seed=42)

    assert sum_a.kept_images == 4
    assert sum_b.kept_images == 4
    stems_a = sorted(p.name for p in (proc_a / "images").rglob("*.jpg"))
    stems_b = sorted(p.name for p in (proc_b / "images").rglob("*.jpg"))
    assert stems_a == stems_b


def test_fair1m_xml_5point_inspect_and_assemble(tmp_path: Path):
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)
    raw_root = tmp_path / "raw"
    conv_root = tmp_path / "converted"
    proc_root = tmp_path / "processed"
    fair_dir = raw_root / "fair1m" / "data"
    _make_textured_image(fair_dir / "images" / "0.tif", seed=77, size=200)
    (fair_dir / "labelXmls").mkdir(parents=True, exist_ok=True)
    # 5-point closed polygon where point 5 repeats point 1
    (fair_dir / "labelXmls" / "0.xml").write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<annotation>
  <source><filename>0.tif</filename></source>
  <size><width>200</width><height>200</height><depth>3</depth></size>
  <objects>
    <object>
      <possibleresult><name>Cargo Truck</name></possibleresult>
      <points>
        <point>40.0,40.0</point>
        <point>120.0,40.0</point>
        <point>120.0,80.0</point>
        <point>40.0,80.0</point>
        <point>40.0,40.0</point>
      </points>
    </object>
    <object>
      <possibleresult><name>Liquid Cargo Ship</name></possibleresult>
      <points>
        <point>10.0,10.0</point>
        <point>30.0,10.0</point>
        <point>30.0,20.0</point>
        <point>10.0,20.0</point>
        <point>10.0,10.0</point>
      </points>
    </object>
  </objects>
</annotation>
""",
        encoding="utf-8",
    )

    rep = inspect_single_dataset("fair1m", raw_root / "fair1m", "fair1m", tax)
    assert rep.detected_format == "fair1m_xml"
    assert rep.needs_hbb2obb is False
    assert rep.mapped_coarse_counts == {"civilian_heavy": 1}
    assert rep.unmapped_classes == {"Liquid Cargo Ship": 1}

    summary = assemble_obb_dataset(
        [{"name": "fair1m", "enabled": True, "mapping_profile": "fair1m"}],
        raw_root,
        conv_root,
        proc_root,
        tax,
    )
    assert summary.kept_images == 1
    assert summary.coarse_counts == {"civilian_heavy": 1}
    lbl_lines = list((proc_root / "labels").rglob("*.txt"))[0].read_text(encoding="utf-8").strip().splitlines()
    assert len(lbl_lines) == 1
    assert len(lbl_lines[0].split()) == 9


def test_convert_hbb2obb_polygon_and_checkpoint_resume(tmp_path: Path, monkeypatch):
    import shutil
    import subprocess

    raw_dir = tmp_path / "raw_mil"
    conv_dir = tmp_path / "conv_mil"
    ckpt_dir = tmp_path / "drive_ckpt"

    # Mixed image 0: 1 HBB line + 1 6-vertex yolo_polygon line
    # Poly-only image 1: 1 5-vertex yolo_polygon line (must convert directly without SAM)
    _make_textured_image(raw_dir / "train" / "images" / "img0.jpg", seed=11, size=400)
    _make_textured_image(raw_dir / "train" / "images" / "img1.jpg", seed=12, size=400)
    (raw_dir / "train" / "labels").mkdir(parents=True, exist_ok=True)
    (raw_dir / "data.yaml").write_text("names: ['panzer']\n", encoding="utf-8")

    (raw_dir / "train" / "labels" / "img0.txt").write_text(
        "0 0.50 0.50 0.20 0.20\n"
        "0 0.10 0.10 0.20 0.10 0.25 0.15 0.20 0.20 0.10 0.20 0.08 0.15\n",
        encoding="utf-8",
    )
    (raw_dir / "train" / "labels" / "img1.txt").write_text(
        "0 0.30 0.30 0.45 0.30 0.48 0.40 0.40 0.45 0.30 0.40\n",
        encoding="utf-8",
    )

    hbb_l, direct_l = _split_hbb_and_direct_obb_lines(raw_dir / "train" / "labels" / "img0.txt", 400, 400)
    assert len(hbb_l) == 1
    assert len(direct_l) == 1 and len(direct_l[0].split()) == 9

    sam_calls = []

    def fake_run(cmd, check=True):
        sam_calls.append(cmd)
        assert "--normalize" in cmd
        assert "--sam_models" in cmd
        lbl_dir = Path(cmd[cmd.index("--hbb_dir") + 1])
        out_dir = Path(cmd[cmd.index("--obb_dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        for txt in lbl_dir.glob("*.txt"):
            # Write rotated OBB for each HBB input
            (out_dir / txt.name).write_text("0 0.42 0.44 0.58 0.41 0.60 0.56 0.44 0.59\n", encoding="utf-8")

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/hbb2obb")
    monkeypatch.setattr(subprocess, "run", fake_run)

    st1 = run_hbb2obb_on_dataset(
        source_name="mil_det",
        raw_dataset_dir=raw_dir,
        converted_dataset_dir=conv_dir,
        chunk_size=1,
        checkpoint_dir=ckpt_dir,
    )
    assert len(sam_calls) == 1  # SAM invoked ONLY for img0, NOT poly-only img1
    assert st1.polygon_boxes_converted == 2
    assert len((conv_dir / "train" / "labels" / "img0.txt").read_text(encoding="utf-8").strip().splitlines()) == 2
    assert len((conv_dir / "train" / "labels" / "img1.txt").read_text(encoding="utf-8").strip().splitlines()) == 1
    assert len(list((ckpt_dir / "mil_det").glob("*.tar"))) == 2

    # Simulate Colab VM wipe & resume from Drive checkpoint
    shutil.rmtree(conv_dir)
    sam_calls.clear()
    st2 = run_hbb2obb_on_dataset(
        source_name="mil_det",
        raw_dataset_dir=raw_dir,
        converted_dataset_dir=conv_dir,
        chunk_size=1,
        checkpoint_dir=ckpt_dir,
    )
    assert st2.files_resumed == 2
    assert len(sam_calls) == 0
    assert (conv_dir / "train" / "images" / "img0.jpg").exists()
    assert (conv_dir / "train" / "images" / "img1.jpg").exists()


def _write_test_lock(path: Path, items: list[tuple[str, np.ndarray]]) -> None:
    lines = [
        json.dumps({"image_rel": rel, "phash": phash_bits_to_hex(bits)})
        for rel, bits in items
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_obb_source(source_dir: Path, stems: list[str], seed_base: int) -> None:
    (source_dir / "labels").mkdir(parents=True, exist_ok=True)
    (source_dir / "data.yaml").write_text("names: ['excavator']\n", encoding="utf-8")
    for offset, stem in enumerate(stems):
        _make_textured_image(source_dir / "images" / f"{stem}.jpg", seed=seed_base + offset)
        (source_dir / "labels" / f"{stem}.txt").write_text(
            "0 0.20 0.20 0.40 0.20 0.40 0.40 0.20 0.40\n", encoding="utf-8"
        )


def test_build_and_load_test_lock_manifest_roundtrip(tmp_path: Path):
    proc = tmp_path / "processed_v2"
    expected_rels = set()
    for i in range(3):
        rel = f"images/test/mil_{i:06d}_stem{i}.jpg"
        _make_textured_image(proc / rel, seed=400 + i)
        expected_rels.add(rel)
    _make_textured_image(proc / "images" / "train" / "mil_000000_train.jpg", seed=450)

    out = tmp_path / "v2_test_lock.jsonl"
    stats = build_test_lock_manifest(proc, out)
    assert stats["images"] == 3

    entries = load_lock_test_manifest(out)
    assert len(entries) == 3
    assert {e.image_rel for e in entries} == expected_rels
    assert all(len(e.phash_hex) == 16 for e in entries)
    assert all(e.phash_bits.shape == (64,) for e in entries)


def test_assemble_locked_v2_test_images_stay_in_test(tmp_path: Path):
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)
    raw_root = tmp_path / "raw"
    conv_root = tmp_path / "converted"
    proc_root = tmp_path / "processed"
    src = raw_root / "fair1m"
    stems = [f"lock{i}" for i in range(10)]
    _make_obb_source(src, stems, seed_base=500)

    locked_stems = [stems[1], stems[4], stems[7]]
    lock_items = []
    for stem in locked_stems:
        img = cv2.imread(str(src / "images" / f"{stem}.jpg"))
        lock_items.append((f"images/test/old_{stem}.jpg", compute_phash_bits(img)))
    lock_path = tmp_path / "v2_test_lock.jsonl"
    _write_test_lock(lock_path, lock_items)

    summary = assemble_obb_dataset(
        [{"name": "fair1m", "enabled": True, "mapping_profile": "fair1m"}],
        raw_root,
        conv_root,
        proc_root,
        tax,
        lock_test_manifest=lock_path,
    )

    assert summary.locked_test_total == 3
    assert summary.locked_test_matched == 3
    assert summary.locked_test_missing == 0
    assert summary.locked_copies_deduped == 0
    assert summary.split_counts == {"train": 6, "val": 1, "test": 3}

    test_stems = {p.stem for p in (proc_root / "images" / "test").glob("*.jpg")}
    assert len(test_stems) == 3
    for stem in locked_stems:
        assert any(name.endswith(f"_{stem}") for name in test_stems)

    meta = json.loads((proc_root / "split_metadata.json").read_text(encoding="utf-8"))
    assert meta["locked_test_matched"] == 3
    assert meta["test_images"] == 3
    assert meta["test_v2_locked"] == 3
    assert meta["test_v3_new"] == 0
    assert (proc_root / "test_lock_manifest.jsonl").read_text(encoding="utf-8") == (
        lock_path.read_text(encoding="utf-8")
    )

    manifest_rows = [
        json.loads(line)
        for line in (proc_root / "fine_labels_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    test_origins = {row["test_origin"] for row in manifest_rows if row["split"] == "test"}
    assert test_origins == {"v2_locked"}


def test_assemble_lock_priority_prevents_train_leakage(tmp_path: Path):
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)
    raw_root = tmp_path / "raw"
    conv_root = tmp_path / "converted"
    proc_root = tmp_path / "processed"

    # Original locked image lives in the SECOND source; a recompressed copy is
    # in the FIRST source, so plain arrival-order dedupe would keep the copy and
    # put it in train/val while the locked original is dropped.
    early = raw_root / "early_src"
    late = raw_root / "late_src"
    _make_obb_source(early, ["copy0", "early1", "early2"], seed_base=600)
    _make_obb_source(late, ["orig0", "late1", "late2", "late3", "late4"], seed_base=610)
    original = cv2.imread(str(late / "images" / "orig0.jpg"))
    cv2.imwrite(
        str(early / "images" / "copy0.jpg"),
        original,
        [int(cv2.IMWRITE_JPEG_QUALITY), 75],
    )
    lock_bits = compute_phash_bits(original)
    copy_bits = compute_phash_bits(cv2.imread(str(early / "images" / "copy0.jpg")))
    copy_distance = hamming_distance(lock_bits, copy_bits)
    # Setup guard: the early copy MUST be a near-duplicate under the policy (1..4 bits)
    # so this test exercises "closest match wins", not "copy is far enough to ignore".
    assert 1 <= copy_distance <= 4
    lock_path = tmp_path / "v2_test_lock.jsonl"
    _write_test_lock(lock_path, [("images/test/old_orig0.jpg", lock_bits)])

    summary = assemble_obb_dataset(
        [
            {"name": "early_src", "enabled": True, "mapping_profile": "fair1m"},
            {"name": "late_src", "enabled": True, "mapping_profile": "fair1m"},
        ],
        raw_root,
        conv_root,
        proc_root,
        tax,
        lock_test_manifest=lock_path,
    )

    assert summary.locked_test_matched == 1
    assert summary.locked_copies_deduped == 1
    assert summary.split_counts["test"] == 1
    test_files = list((proc_root / "images" / "test").glob("*.jpg"))
    assert len(test_files) == 1
    assert test_files[0].stem.startswith("late_src_")
    assert test_files[0].stem.endswith("_orig0")

    # No train/val image may be within the pHash leakage threshold of locked test.
    for split in ("train", "val"):
        for img_path in (proc_root / "images" / split).glob("*.jpg"):
            bits = compute_phash_bits(cv2.imread(str(img_path)))
            assert int(np.count_nonzero(bits != lock_bits)) > 4


def test_assemble_raises_when_lock_manifest_matches_nothing(tmp_path: Path):
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)
    raw_root = tmp_path / "raw"
    conv_root = tmp_path / "converted"
    proc_root = tmp_path / "processed"
    src = raw_root / "fair1m"
    _make_obb_source(src, ["only0", "only1"], seed_base=700)
    unrelated_bits = compute_phash_bits(
        cv2.imread(str(src / "images" / "only0.jpg"))
    )[::-1].copy()
    # Reverse bit order -> guaranteed Hamming distance 64 from the source image.
    lock_path = tmp_path / "v2_test_lock.jsonl"
    _write_test_lock(lock_path, [("images/test/missing.jpg", unrelated_bits)])

    with pytest.raises(ValueError, match="matched 0"):
        assemble_obb_dataset(
            [{"name": "fair1m", "enabled": True, "mapping_profile": "fair1m"}],
            raw_root,
            conv_root,
            proc_root,
            tax,
            lock_test_manifest=lock_path,
        )


def test_main_writes_test_lock_manifest_cli(tmp_path: Path, monkeypatch):
    import sys

    cfg_path = tmp_path / "datasets.yaml"
    cfg_path.write_text(
        "workspace:\n"
        f"  raw_root: {tmp_path / 'raw'}\n"
        f"  converted_root: {tmp_path / 'converted'}\n"
        f"  processed_root: {tmp_path / 'processed'}\n"
        "sources: []\n"
        "assembly: {}\n",
        encoding="utf-8",
    )
    proc_root = tmp_path / "processed"
    _make_textured_image(proc_root / "images" / "test" / "cli0.jpg", seed=800)
    out_path = tmp_path / "v2_test_lock.jsonl"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "assemble_obb_dataset",
            "--datasets-config",
            str(cfg_path),
            "--taxonomy",
            str(TAXONOMY_PATH),
            "--processed-root",
            str(proc_root),
            "--write-test-lock-manifest",
            str(out_path),
        ],
    )

    assert assemble_module.main() == 0
    entries = load_lock_test_manifest(out_path)
    assert [e.image_rel for e in entries] == ["images/test/cli0.jpg"]


def test_find_split_dirs_supports_nested_kaggle_layout(tmp_path: Path):
    root = tmp_path / "KIIT-MiTA"
    for split, seed in (("train", 900), ("valid", 901), ("test", 902)):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        _make_textured_image(root / split / "images" / "scene.jpg", seed=seed)
        (root / split / "labels" / "scene.txt").write_text(
            "0 0.5 0.5 0.2 0.1\n", encoding="utf-8"
        )

    found = {name: (img_dir, lbl_dir) for name, img_dir, lbl_dir in _find_split_dirs(tmp_path)}
    assert set(found) == {"train", "valid", "test"}
    assert found["train"][0] == root / "train" / "images"
    assert found["valid"][1] == root / "valid" / "labels"


def test_load_yolo_names_supports_kaggle_yml_filename(tmp_path: Path):
    (tmp_path / "KIIT-MiTA.yml").write_text(
        "names:\n  - Artilary\n  - Missile\n  - Tank\nnc: 3\n", encoding="utf-8"
    )
    assert _load_yolo_names(tmp_path) == {
        0: "Artilary",
        1: "Missile",
        2: "Tank",
    }


def test_convert_nested_kaggle_hbb_dataset_copies_metadata(tmp_path: Path, monkeypatch):
    import shutil
    import subprocess

    raw_root = tmp_path / "raw_kiit"
    conv_root = tmp_path / "conv_kiit"
    nested = raw_root / "KIIT-MiTA"
    for split, seed in (("train", 910), ("valid", 911)):
        (nested / split / "images").mkdir(parents=True)
        (nested / split / "labels").mkdir(parents=True)
        _make_textured_image(nested / split / "images" / "scene.jpg", seed=seed)
        (nested / split / "labels" / "scene.txt").write_text(
            "0 0.5 0.5 0.2 0.1\n", encoding="utf-8"
        )
    (nested / "KIIT-MiTA.yml").write_text(
        "names: ['Artilary', 'Tank']\nnc: 2\n", encoding="utf-8"
    )

    def fake_run(cmd, check=True):
        lbl_dir = Path(cmd[cmd.index("--hbb_dir") + 1])
        out_dir = Path(cmd[cmd.index("--obb_dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        for txt in lbl_dir.glob("*.txt"):
            (out_dir / txt.name).write_text(
                "0 0.40 0.40 0.60 0.40 0.60 0.60 0.40 0.60\n", encoding="utf-8"
            )

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/hbb2obb")
    monkeypatch.setattr(subprocess, "run", fake_run)

    run_hbb2obb_on_dataset(
        source_name="kiit_mita",
        raw_dataset_dir=raw_root,
        converted_dataset_dir=conv_root,
        chunk_size=10,
    )

    assert (conv_root / "KIIT-MiTA.yml").exists()
    assert (conv_root / "train" / "labels" / "scene.txt").exists()
    assert (conv_root / "valid" / "images" / "scene.jpg").exists()
    assert _load_yolo_names(conv_root) == {0: "Artilary", 1: "Tank"}


def test_phase3_rare_class_dataset_mappings():
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)

    assert tax.map_dataset_label("kiit_mita", "Artilary") == (
        4,
        "artillery_missile",
        "sph_artillery",
    )
    assert tax.map_dataset_label("kiit_mita", "M. Rocket Launcher") == (
        4,
        "artillery_missile",
        "mlrs_sam",
    )
    assert tax.map_dataset_label("kiit_mita", "Tank") == (
        3,
        "armored_vehicle",
        "mbt_tank",
    )
    assert tax.map_dataset_label("kiit_mita", "Soldier") is None

    for label in (
        "Engineering Vehicle",
        "Excavator",
        "Front loader/Bulldozer",
        "Dump Truck",
        "Crane Truck",
    ):
        assert tax.map_dataset_label("xview", label) == (
            5,
            "heavy_construction",
            "heavy_construction",
        )
    assert tax.map_dataset_label("xview", "Fixed-wing Aircraft") is None


def test_select_flat_yolo_subset_replaces_output_symlink_without_deleting_source(
    tmp_path: Path,
):
    src = tmp_path / "cache" / "xview"
    images_dir = src / "images"
    images_dir.mkdir(parents=True)
    (src / "dataset.yaml").write_text("names: ['Excavator', 'Building']\n", encoding="utf-8")
    _make_textured_image(images_dir / "a.jpg", seed=960)
    (images_dir / "a.txt").write_text(
        "0 0.50 0.50 0.20 0.20\n1 0.20 0.20 0.10 0.10\n", encoding="utf-8"
    )

    output = tmp_path / "raw" / "xview_construction"
    output.parent.mkdir(parents=True)
    try:
        output.symlink_to(src, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Directory symlinks are not permitted on this platform")

    stats = select_flat_yolo_subset(
        source_dir=src, output_dir=output, keep_class_names=["excavator"]
    )

    assert stats == {"train": 1}
    assert not output.is_symlink()
    assert (src / "images" / "a.jpg").exists()
    assert (output / "train" / "images" / "a.jpg").exists()


def test_pull_kaggle_falls_back_to_direct_download(tmp_path: Path, monkeypatch):
    import sys
    import types
    import zipfile

    from vehicle_detection.data import pull_datasets

    fake_kagglehub = types.ModuleType("kagglehub")

    def _boom(slug):
        raise RuntimeError("401 unauthorized")

    fake_kagglehub.dataset_download = _boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kagglehub", fake_kagglehub)

    calls = []

    def fake_urlretrieve(url, filename):
        calls.append(url)
        with zipfile.ZipFile(filename, "w") as zf:
            zf.writestr("nested/train/images/a.jpg", b"fake-jpg")
            zf.writestr("nested/data.yaml", "names: ['Excavator']\n")
        return (filename, None)

    monkeypatch.setattr(pull_datasets, "urlretrieve", fake_urlretrieve)

    target = tmp_path / "raw_data" / "demo_kaggle"
    out = pull_datasets._pull_kaggle("owner/demo", target, "demo_kaggle")

    assert out == target
    assert calls == ["https://www.kaggle.com/api/v1/datasets/download/owner/demo"]
    assert (target / "nested" / "train" / "images" / "a.jpg").read_bytes() == b"fake-jpg"
    assert (target / "nested" / "data.yaml").exists()


def test_select_flat_yolo_subset_keeps_target_class_and_split(tmp_path: Path):
    src = tmp_path / "xview_flat"
    images_dir = src / "images"
    images_dir.mkdir(parents=True)
    (src / "data.yaml").write_text(
        "names: ['Excavator', 'Building', 'Aircraft']\n", encoding="utf-8"
    )
    # Image A: target + non-target. Image B: only non-target. Image C: target.
    _make_textured_image(images_dir / "a.jpg", seed=950)
    _make_textured_image(images_dir / "b.jpg", seed=951)
    _make_textured_image(images_dir / "c.jpg", seed=952)
    (images_dir / "a.txt").write_text(
        "0 0.50 0.50 0.20 0.20\n1 0.20 0.20 0.10 0.10\n", encoding="utf-8"
    )
    (images_dir / "b.txt").write_text("1 0.30 0.30 0.10 0.10\n", encoding="utf-8")
    (images_dir / "c.txt").write_text("0 0.40 0.40 0.30 0.10\n", encoding="utf-8")
    splits_dir = src / "YOLO_cfg"
    splits_dir.mkdir()
    (splits_dir / "train.txt").write_text(
        "/kaggle/input/x/images/a.jpg\n/kaggle/input/x/images/b.jpg\n", encoding="utf-8"
    )
    (splits_dir / "val.txt").write_text(
        "/kaggle/input/x/images/c.jpg\n", encoding="utf-8"
    )

    out = tmp_path / "xview_subset"
    stats = select_flat_yolo_subset(
        src,
        out,
        keep_class_names=["excavator"],
        split_files={
            "train": splits_dir / "train.txt",
            "val": splits_dir / "val.txt",
        },
    )

    assert stats == {"train": 1, "val": 1}
    assert (out / "train" / "images" / "a.jpg").exists()
    assert (out / "val" / "images" / "c.jpg").exists()
    assert not (out / "train" / "images" / "b.jpg").exists()
    kept_label = (out / "train" / "labels" / "a.txt").read_text(encoding="utf-8")
    assert kept_label.strip() == "0 0.50 0.50 0.20 0.20"
    # Full class-name list must survive so class IDs still map correctly downstream.
    assert _load_yolo_names(out) == {0: "Excavator", 1: "Building", 2: "Aircraft"}


def test_extract_crops_from_manifest_preserves_train_val_test_zero_overlap(
    tmp_path: Path,
):
    from vehicle_detection.data.extract_rotated_crops import extract_crops_from_manifest

    proc_root = tmp_path / "processed_obb"
    manifest_records = []
    specs = [
        ("train", "src_train_0", 5, "heavy_construction", "heavy_construction", 1001),
        ("train", "src_train_1", 3, "armored_vehicle", "mbt_tank", 1002),
        ("val", "src_val_0", 5, "heavy_construction", "heavy_construction", 1003),
        ("val", "src_val_1", 3, "armored_vehicle", "mbt_tank", 1004),
        ("test", "src_test_0", 3, "armored_vehicle", "mbt_tank", 1005),
        ("test", "src_test_1", 4, "artillery_missile", "mlrs_sam", 1006),
    ]
    for split, stem, cid, cname, fine, seed in specs:
        img_rel = f"images/{split}/{stem}.jpg"
        _make_textured_image(proc_root / img_rel, seed=seed)
        manifest_records.append(
            {
                "split": split,
                "image_rel": img_rel,
                "coarse_id": cid,
                "coarse_name": cname,
                "fine_species": fine,
                "coords_norm": [0.3, 0.3, 0.7, 0.3, 0.7, 0.7, 0.3, 0.7],
            }
        )

    manifest_path = proc_root / "fine_labels_manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(rec) for rec in manifest_records) + "\n",
        encoding="utf-8",
    )

    crops_dir = tmp_path / "classifier_crops"
    saved, rejected = extract_crops_from_manifest(
        processed_root=proc_root,
        manifest_path=manifest_path,
        output_dir=crops_dir,
        output_size=128,
        min_crop_px=16,
        min_sharpness=0.0,
    )

    assert saved == 6
    assert rejected == 0

    stems_by_split: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        split_dir = crops_dir / split
        assert split_dir.exists()
        crop_files = list(split_dir.rglob("*.jpg"))
        assert len(crop_files) == 2
        stems_by_split[split] = {p.stem.rsplit("_", 1)[0] for p in crop_files}

    assert stems_by_split["train"].isdisjoint(stems_by_split["val"])
    assert stems_by_split["train"].isdisjoint(stems_by_split["test"])
    assert stems_by_split["val"].isdisjoint(stems_by_split["test"])



