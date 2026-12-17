"""Extract upright rotated vehicle crops from OBB datasets for fine-grained classifier training."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np

from vehicle_detection.classifier.cropper import extract_rotated_obb_crop
from vehicle_detection.data.map_datasets import parse_dota_line
from vehicle_detection.taxonomy import Taxonomy
from vehicle_detection.types import OBBDetection


def polygon_to_obb(
    coords: list[float], coarse_id: int, coarse_name: str
) -> OBBDetection:
    """Convert 8-point polygon [x1,y1..x4,y4] into OBBDetection via minAreaRect."""
    pts = np.array(coords, dtype=np.float32).reshape(4, 2)
    (cx, cy), (w, h), angle_deg = cv2.minAreaRect(pts)
    return OBBDetection(
        cx=float(cx),
        cy=float(cy),
        width=max(1.0, float(w)),
        height=max(1.0, float(h)),
        angle_rad=math.radians(float(angle_deg)),
        coarse_id=coarse_id,
        coarse_name=coarse_name,
        conf=1.0,
    )


def extract_crops_from_directory(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    dataset_name: str,
    taxonomy: Taxonomy,
    output_size: int = 128,
    min_crop_px: int = 24,
    min_sharpness: float = 20.0,
) -> Tuple[int, int]:
    """Extract upright crops organized as output_dir/<fine_species>/<stem>_<idx>.jpg."""
    saved = 0
    rejected = 0
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in image_exts:
            continue
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        with open(lbl_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                parsed = parse_dota_line(line)
                if parsed is None:
                    continue
                coords, raw_label = parsed
                mapped = taxonomy.map_dataset_label(dataset_name, raw_label)
                if mapped is None:
                    continue
                coarse_id, coarse_name, fine_species = mapped
                if fine_species is None:
                    continue

                det = polygon_to_obb(coords, coarse_id=coarse_id, coarse_name=coarse_name)
                crop_res = extract_rotated_obb_crop(
                    frame_bgr=frame,
                    det=det,
                    min_crop_px=min_crop_px,
                    min_sharpness=min_sharpness,
                    output_size=output_size,
                )
                if not crop_res.is_valid or crop_res.image_bgr is None:
                    rejected += 1
                    continue

                cls_dir = output_dir / fine_species
                cls_dir.mkdir(parents=True, exist_ok=True)
                out_file = cls_dir / f"{img_path.stem}_{idx:04d}.jpg"
                cv2.imwrite(str(out_file), crop_res.image_bgr)
                saved += 1

    return saved, rejected


def extract_crops_from_manifest(
    processed_root: Path,
    manifest_path: Path,
    output_dir: Path,
    output_size: int = 128,
    min_crop_px: int = 20,
    min_sharpness: float = 15.0,
) -> Tuple[int, int]:
    """Extract upright aerial crops from assemble_obb_dataset's fine_labels_manifest.jsonl.

    Preserves train/val/test split boundaries so Stage 2 (ConvNeXt-Tiny) has zero leakage:
        output_dir/<split>/<fine_species>/<stem>_<idx>.jpg
    """
    saved = 0
    rejected = 0
    image_cache: Dict[str, np.ndarray] = {}
    last_img_rel: str = ""

    with open(manifest_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            fine_species = rec.get("fine_species")
            if not fine_species:
                continue

            img_rel = str(rec["image_rel"])
            if img_rel != last_img_rel:
                image_cache.clear()
                img_path = processed_root / img_rel
                frame = cv2.imread(str(img_path))
                if frame is not None:
                    image_cache[img_rel] = frame
                last_img_rel = img_rel

            frame = image_cache.get(img_rel)
            if frame is None:
                continue

            img_h, img_w = frame.shape[:2]
            coords_norm = rec["coords_norm"]
            coords_px = [
                float(val) * float(img_w if i % 2 == 0 else img_h)
                for i, val in enumerate(coords_norm)
            ]
            det = polygon_to_obb(
                coords_px,
                coarse_id=int(rec["coarse_id"]),
                coarse_name=str(rec["coarse_name"]),
            )
            crop_res = extract_rotated_obb_crop(
                frame_bgr=frame,
                det=det,
                min_crop_px=min_crop_px,
                min_sharpness=min_sharpness,
                output_size=output_size,
            )
            if not crop_res.is_valid or crop_res.image_bgr is None:
                rejected += 1
                continue

            split = str(rec.get("split", "train"))
            cls_dir = output_dir / split / str(fine_species)
            cls_dir.mkdir(parents=True, exist_ok=True)
            stem = Path(img_rel).stem
            out_file = cls_dir / f"{stem}_{idx:06d}.jpg"
            cv2.imwrite(str(out_file), crop_res.image_bgr)
            saved += 1

    return saved, rejected


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract rotated upright crops for fine-grained species classifier training."
    )
    parser.add_argument("--manifest", default=None, type=Path, help="Path to fine_labels_manifest.jsonl")
    parser.add_argument("--processed-root", default=None, type=Path, help="Root of assembled OBB dataset")
    parser.add_argument("--images-dir", default=None, type=Path)
    parser.add_argument("--labels-dir", default=None, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--dataset-name",
        default=None,
        choices=["fair1m", "dota", "vedai", "military_generic"],
    )
    parser.add_argument("--taxonomy", default="configs/taxonomy.yaml", type=Path)
    parser.add_argument("--output-size", type=int, default=128)
    parser.add_argument("--min-crop-px", type=int, default=20)
    parser.add_argument("--min-sharpness", type=float, default=15.0)
    args = parser.parse_args()

    if args.manifest is not None:
        root = args.processed_root or args.manifest.parent
        saved, rejected = extract_crops_from_manifest(
            processed_root=root,
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            output_size=args.output_size,
            min_crop_px=args.min_crop_px,
            min_sharpness=args.min_sharpness,
        )
    else:
        if not (args.images_dir and args.labels_dir and args.dataset_name):
            raise ValueError(
                "Provide either --manifest or all of (--images-dir, --labels-dir, --dataset-name)."
            )
        taxonomy = Taxonomy.from_yaml(args.taxonomy)
        saved, rejected = extract_crops_from_directory(
            images_dir=args.images_dir,
            labels_dir=args.labels_dir,
            output_dir=args.output_dir,
            dataset_name=args.dataset_name,
            taxonomy=taxonomy,
            output_size=args.output_size,
            min_crop_px=args.min_crop_px,
            min_sharpness=args.min_sharpness,
        )
    print(f"[DONE] Saved {saved} upright crops | Rejected {rejected} (too small/blurry)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
