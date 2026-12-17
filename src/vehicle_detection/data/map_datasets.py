"""Convert DOTA/FAIR1M/VEDAI OBB annotations to unified 6-class YOLO-OBB format."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import yaml

from vehicle_detection.taxonomy import Taxonomy


@dataclass
class ConversionStats:
    images_processed: int = 0
    objects_kept: int = 0
    objects_skipped: int = 0
    hbb_rejected: int = 0
    per_coarse_counts: Dict[str, int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.per_coarse_counts is None:
            self.per_coarse_counts = {}


# Official VEDAI numeric class ID -> canonical label name (matches taxonomy.yaml)
VEDAI_CLASS_ID_MAP: Dict[int, str] = {
    1: "car",
    2: "truck",
    4: "tractor",
    5: "camping car",
    8: "bus",
    9: "other",
    10: "van",
    11: "pickup",
}


def parse_vedai_line(line: str) -> Optional[Tuple[List[float], str]]:
    """Parse a single VEDAI annotation line (14 columns).

    VEDAI format:
        cx cy orientation class_id is_contained is_occluded x1 x2 x3 x4 y1 y2 y3 y4
    Returns:
        ([x1, y1, x2, y2, x3, y3, x4, y4], raw_label_name)
    """
    parts = line.strip().split()
    if len(parts) < 14:
        return None
    try:
        cls_id = int(float(parts[3]))
        xs = [float(v) for v in parts[6:10]]
        ys = [float(v) for v in parts[10:14]]
    except ValueError:
        return None

    raw_label = VEDAI_CLASS_ID_MAP.get(cls_id)
    if raw_label is None:
        return None

    coords = [xs[0], ys[0], xs[1], ys[1], xs[2], ys[2], xs[3], ys[3]]
    return coords, raw_label


def convert_vedai_directory(
    images_dir: Path,
    annotations_dir: Path,
    output_labels_dir: Path,
    taxonomy: Taxonomy,
) -> ConversionStats:
    """Convert VEDAI per-image annotation files (e.g. 00000000.txt) to YOLO-OBB."""
    output_labels_dir.mkdir(parents=True, exist_ok=True)
    stats = ConversionStats()

    for img_path in sorted(images_dir.glob("*_co.png")):
        stem = img_path.stem.replace("_co", "")
        lbl_path = annotations_dir / f"{stem}.txt"
        if not lbl_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_h, img_w = img.shape[:2]

        yolo_lines: List[str] = []
        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                parsed = parse_vedai_line(line)
                if parsed is None:
                    stats.objects_skipped += 1
                    continue
                coords, raw_label = parsed
                mapped = taxonomy.map_dataset_label("vedai", raw_label)
                if mapped is None:
                    stats.objects_skipped += 1
                    continue
                coarse_id, coarse_name, _ = mapped
                norm = [
                    f"{min(1.0, max(0.0, val / float(img_w if idx % 2 == 0 else img_h))):.6f}"
                    for idx, val in enumerate(coords)
                ]
                yolo_lines.append(f"{coarse_id} " + " ".join(norm))
                stats.objects_kept += 1
                stats.per_coarse_counts[coarse_name] = (
                    stats.per_coarse_counts.get(coarse_name, 0) + 1
                )

        out_path = output_labels_dir / f"{img_path.stem}.txt"
        out_path.write_text(
            "\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8"
        )
        stats.images_processed += 1

    return stats


def remap_roboflow_yolo_obb(
    roboflow_data_yaml: Path,
    labels_dir: Path,
    output_labels_dir: Path,
    taxonomy: Taxonomy,
    mapping_profile: str = "military_generic",
) -> ConversionStats:
    """Remap a Roboflow YOLO11-OBB export (9 columns: cls x1 y1..x4 y4) to our 6-class taxonomy.

    Rejects 5-column HBB lines and records them in stats.hbb_rejected so data quality
    issues are surfaced immediately.
    """
    with open(roboflow_data_yaml, "r", encoding="utf-8") as f:
        rf_cfg = yaml.safe_load(f)

    raw_names = rf_cfg.get("names", [])
    if isinstance(raw_names, dict):
        id_to_name = {int(k): str(v) for k, v in raw_names.items()}
    else:
        id_to_name = {idx: str(v) for idx, v in enumerate(raw_names)}

    output_labels_dir.mkdir(parents=True, exist_ok=True)
    stats = ConversionStats()

    for lbl_path in sorted(labels_dir.glob("*.txt")):
        yolo_lines: List[str] = []
        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                if len(parts) == 5:
                    stats.hbb_rejected += 1
                    continue
                if len(parts) != 9:
                    stats.objects_skipped += 1
                    continue

                src_id = int(float(parts[0]))
                src_name = id_to_name.get(src_id, "")
                mapped = taxonomy.map_dataset_label(mapping_profile, src_name)
                if mapped is None:
                    stats.objects_skipped += 1
                    continue

                coarse_id, coarse_name, _ = mapped
                yolo_lines.append(f"{coarse_id} " + " ".join(parts[1:9]))
                stats.objects_kept += 1
                stats.per_coarse_counts[coarse_name] = (
                    stats.per_coarse_counts.get(coarse_name, 0) + 1
                )

        out_path = output_labels_dir / lbl_path.name
        out_path.write_text(
            "\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8"
        )
        stats.images_processed += 1

    return stats


def polygon_norm_to_obb_norm(
    coords_norm: List[float], img_w: int, img_h: int
) -> List[float]:
    """Convert normalized polygon coordinates (2*N floats) into 4-corner OBB via minAreaRect."""
    pts = np.array(coords_norm, dtype=np.float32).reshape(-1, 2)
    pts[:, 0] *= float(img_w)
    pts[:, 1] *= float(img_h)
    rect = cv2.minAreaRect(pts)
    box = cv2.boxPoints(rect)
    box[:, 0] = np.clip(box[:, 0] / float(img_w), 0.0, 1.0)
    box[:, 1] = np.clip(box[:, 1] / float(img_h), 0.0, 1.0)
    return [float(v) for v in box.reshape(-1)]


def parse_fair1m_xml(
    xml_path: Path,
) -> Tuple[Optional[str], Optional[Tuple[int, int]], List[Tuple[List[float], str]]]:
    """Parse a FAIR1M XML annotation file.

    FAIR1M `<points>` typically stores 5 `<point>x,y</point>` entries where the 5th
    point closes the polygon by repeating the 1st point. This strips the closing
    duplicate so 4 OBB corners `[x1, y1, x2, y2, x3, y3, x4, y4]` are returned.
    """
    try:
        root = ET.fromstring(xml_path.read_text(encoding="utf-8", errors="ignore"))
    except ET.ParseError:
        return None, None, []

    filename = root.findtext("source/filename")
    if filename is not None:
        filename = filename.strip()

    width_txt = root.findtext("size/width")
    height_txt = root.findtext("size/height")
    img_size: Optional[Tuple[int, int]] = None
    if width_txt and height_txt:
        try:
            img_size = (int(float(width_txt)), int(float(height_txt)))
        except ValueError:
            img_size = None

    objects: List[Tuple[List[float], str]] = []
    for obj in root.findall(".//object"):
        raw_name = obj.findtext("possibleresult/name")
        if not raw_name:
            continue
        raw_name = raw_name.strip()

        pts: List[Tuple[float, float]] = []
        for pt_el in obj.findall("points/point"):
            if not pt_el.text:
                continue
            xy = pt_el.text.strip().split(",")
            if len(xy) != 2:
                continue
            try:
                pts.append((float(xy[0]), float(xy[1])))
            except ValueError:
                continue

        if len(pts) >= 5 and abs(pts[0][0] - pts[-1][0]) < 1e-3 and abs(pts[0][1] - pts[-1][1]) < 1e-3:
            pts = pts[:-1]
        if len(pts) < 4:
            continue

        if len(pts) == 4:
            coords = [v for xy in pts for v in xy]
        else:
            rect = cv2.minAreaRect(np.array(pts, dtype=np.float32))
            box = cv2.boxPoints(rect)
            coords = [float(v) for v in box.reshape(-1)]

        objects.append((coords, raw_name))

    return filename, img_size, objects


def parse_dota_line(line: str) -> Optional[Tuple[List[float], str]]:
    """Parse a single DOTA-format OBB annotation line.

    Expected format: x1 y1 x2 y2 x3 y3 x4 y4 class_name [difficulty]
    Also supports multi-word class names (e.g. FAIR1M 'Cargo Truck 0').
    """
    parts = line.strip().split()
    if len(parts) < 9:
        return None
    try:
        coords = [float(v) for v in parts[:8]]
    except ValueError:
        return None

    # Trailing difficulty flag is usually '0', '1', or '2'
    if len(parts) >= 10 and parts[-1] in {"0", "1", "2"}:
        raw_label = " ".join(parts[8:-1])
    else:
        raw_label = " ".join(parts[8:])
    return coords, raw_label


def convert_dota_label_file(
    label_path: Path,
    image_size: Tuple[int, int],
    dataset_name: str,
    taxonomy: Taxonomy,
) -> Tuple[List[str], int, int]:
    """Convert one DOTA label file to normalized YOLO-OBB lines.

    Returns:
        (yolo_obb_lines, kept_count, skipped_count)
    """
    img_w, img_h = image_size
    yolo_lines: List[str] = []
    kept = 0
    skipped = 0

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parsed = parse_dota_line(line)
            if parsed is None:
                continue
            coords, raw_label = parsed
            mapped = taxonomy.map_dataset_label(dataset_name, raw_label)
            if mapped is None:
                skipped += 1
                continue

            coarse_id, _, _ = mapped
            norm: List[str] = []
            for idx, val in enumerate(coords):
                denom = img_w if idx % 2 == 0 else img_h
                clipped = min(1.0, max(0.0, val / float(denom)))
                norm.append(f"{clipped:.6f}")
            yolo_lines.append(f"{coarse_id} " + " ".join(norm))
            kept += 1

    return yolo_lines, kept, skipped


def convert_directory(
    images_dir: Path,
    labels_dir: Path,
    output_labels_dir: Path,
    dataset_name: str,
    taxonomy: Taxonomy,
) -> ConversionStats:
    """Convert all DOTA-format label files matching images in images_dir."""
    output_labels_dir.mkdir(parents=True, exist_ok=True)
    stats = ConversionStats()

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in image_exts:
            continue
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        yolo_lines, kept, skipped = convert_dota_label_file(
            label_path=lbl_path,
            image_size=(w, h),
            dataset_name=dataset_name,
            taxonomy=taxonomy,
        )
        out_path = output_labels_dir / f"{img_path.stem}.txt"
        out_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

        stats.images_processed += 1
        stats.objects_kept += kept
        stats.objects_skipped += skipped

    return stats


def write_ultralytics_dataset_yaml(
    output_yaml: Path,
    dataset_root: Path,
    taxonomy: Taxonomy,
    train_rel: str = "images/train",
    val_rel: str = "images/val",
) -> None:
    """Generate Ultralytics-compatible dataset.yaml for YOLO11-OBB training."""
    names: Dict[int, str] = {
        cid: taxonomy.coarse_name(cid) for cid in sorted(taxonomy.coarse_classes.keys())
    }
    payload = {
        "path": str(dataset_root.as_posix()),
        "train": train_rel,
        "val": val_rel,
        "names": names,
    }
    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    with open(output_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Map FAIR1M / DOTA / VEDAI / Roboflow OBB datasets to unified 6-class YOLO-OBB format."
    )
    parser.add_argument("--images-dir", default=None, type=Path)
    parser.add_argument("--labels-dir", required=True, type=Path)
    parser.add_argument("--output-labels-dir", required=True, type=Path)
    parser.add_argument(
        "--dataset-name",
        required=True,
        choices=["fair1m", "dota", "vedai", "military_generic", "roboflow_obb"],
    )
    parser.add_argument("--roboflow-yaml", default=None, type=Path)
    parser.add_argument("--mapping-profile", default="military_generic")
    parser.add_argument("--taxonomy", default="configs/taxonomy.yaml", type=Path)
    parser.add_argument("--write-dataset-yaml", default=None, type=Path)
    parser.add_argument("--dataset-root", default=None, type=Path)
    args = parser.parse_args()

    taxonomy = Taxonomy.from_yaml(args.taxonomy)

    if args.dataset_name == "vedai":
        if args.images_dir is None:
            raise ValueError("--images-dir is required for vedai")
        stats = convert_vedai_directory(
            images_dir=args.images_dir,
            annotations_dir=args.labels_dir,
            output_labels_dir=args.output_labels_dir,
            taxonomy=taxonomy,
        )
    elif args.dataset_name == "roboflow_obb":
        if args.roboflow_yaml is None:
            raise ValueError("--roboflow-yaml is required for roboflow_obb")
        stats = remap_roboflow_yolo_obb(
            roboflow_data_yaml=args.roboflow_yaml,
            labels_dir=args.labels_dir,
            output_labels_dir=args.output_labels_dir,
            taxonomy=taxonomy,
            mapping_profile=args.mapping_profile,
        )
    else:
        if args.images_dir is None:
            raise ValueError("--images-dir is required for DOTA-format datasets")
        stats = convert_directory(
            images_dir=args.images_dir,
            labels_dir=args.labels_dir,
            output_labels_dir=args.output_labels_dir,
            dataset_name=args.dataset_name,
            taxonomy=taxonomy,
        )

    print(
        f"[DONE] Processed {stats.images_processed} files | "
        f"Kept {stats.objects_kept} OBBs | Skipped {stats.objects_skipped} | "
        f"HBB Rejected {stats.hbb_rejected}"
    )
    if stats.per_coarse_counts:
        print("  Per-class counts:", stats.per_coarse_counts)

    if args.write_dataset_yaml and args.dataset_root:
        write_ultralytics_dataset_yaml(
            output_yaml=args.write_dataset_yaml,
            dataset_root=args.dataset_root,
            taxonomy=taxonomy,
        )
        print(f"[DONE] Wrote Ultralytics dataset YAML: {args.write_dataset_yaml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
