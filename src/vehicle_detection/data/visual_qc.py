"""Generate Visual QC contact sheets for both assembled OBB datasets and raw Phase A candidate datasets.

Supports:
- Post-assembly 6-class YOLO-OBB contact sheets (`create_visual_qc_grid`)
- Raw Phase A contact sheets (`create_raw_dataset_contact_sheet`) supporting:
  * `{split}/images`, `images/{split}` (`ul://`), nested Kaggle, and flat layouts
  * 9-column YOLO-OBB, 5-column YOLO-HBB, and >9-column YOLO polygons
  * Raw class names directly from each dataset's `data.yaml` / `classes.txt`
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from vehicle_detection.data.inspect_datasets import (
    IMAGE_EXTS,
    _load_yolo_names,
    discover_image_label_pairs,
)
from vehicle_detection.taxonomy import Taxonomy

# High-contrast BGR palette for raw dataset class IDs (deterministic by class id)
_RAW_CLASS_PALETTE: List[Tuple[int, int, int]] = [
    (60, 220, 255),   # Yellow-Orange
    (50, 80, 255),    # Red-Orange
    (80, 230, 80),    # Bright Green
    (255, 190, 40),   # Sky Blue
    (230, 70, 230),   # Magenta
    (40, 230, 220),   # Cyan-Yellow
    (255, 120, 120),  # Periwinkle
    (120, 255, 180),  # Mint
    (160, 130, 255),  # Salmon
    (255, 220, 140),  # Ice Blue
]


def _raw_class_color(cid: int) -> Tuple[int, int, int]:
    return _RAW_CLASS_PALETTE[abs(cid) % len(_RAW_CLASS_PALETTE)]


def _draw_yolo_obb_on_image(
    img_bgr: np.ndarray,
    label_path: Path,
    taxonomy: Taxonomy,
    title: str,
) -> np.ndarray:
    canvas = img_bgr.copy()
    h, w = canvas.shape[:2]

    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) != 9:
                continue
            try:
                cid = int(float(parts[0]))
                coords = [float(v) for v in parts[1:9]]
            except ValueError:
                continue

            pts = np.array(coords, dtype=np.float32).reshape(4, 2)
            pts[:, 0] *= float(w)
            pts[:, 1] *= float(h)
            pts_int = pts.astype(np.int32)

            color = taxonomy.coarse_color(cid) if cid in taxonomy.coarse_classes else (0, 255, 0)
            name = taxonomy.coarse_name(cid) if cid in taxonomy.coarse_classes else f"cls_{cid}"

            cv2.polylines(canvas, [pts_int], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
            anchor = (int(np.min(pts_int[:, 0])), max(14, int(np.min(pts_int[:, 1])) - 4))
            cv2.putText(
                canvas,
                name,
                anchor,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

    # Top banner with filename
    cv2.rectangle(canvas, (0, 0), (w, 22), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        title[:48],
        (6, 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _draw_raw_yolo_annotations(
    img_bgr: np.ndarray,
    label_path: Optional[Path],
    id_to_name: Dict[int, str],
    title: str,
) -> np.ndarray:
    """Draw 5-col HBB, 9-col OBB, or >9-col polygon annotations using raw dataset class names."""
    canvas = img_bgr.copy()
    h, w = canvas.shape[:2]
    box_count = 0
    box_kinds: set[str] = set()

    if label_path is not None and label_path.is_file():
        for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            try:
                cid = int(float(parts[0]))
                nums = [float(v) for v in parts[1:]]
            except ValueError:
                continue

            color = _raw_class_color(cid)
            name = id_to_name.get(cid, f"cls_{cid}")

            if len(nums) == 4:
                # 5-column YOLO HBB: cls cx cy bw bh
                cx, cy, bw, bh = nums
                x1 = int(round((cx - bw / 2.0) * w))
                y1 = int(round((cy - bh / 2.0) * h))
                x2 = int(round((cx + bw / 2.0) * w))
                y2 = int(round((cy + bh / 2.0) * h))
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)
                anchor = (max(2, x1), max(28, y1 - 4))
                cv2.putText(
                    canvas,
                    name[:24],
                    anchor,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )
                box_count += 1
                box_kinds.add("HBB")
            elif len(nums) >= 8 and len(nums) % 2 == 0:
                # 9-column YOLO OBB (4 corners) or polygon (>4 vertices)
                pts = np.array(nums, dtype=np.float32).reshape(-1, 2)
                pts[:, 0] *= float(w)
                pts[:, 1] *= float(h)
                pts_int = pts.astype(np.int32)
                cv2.polylines(
                    canvas, [pts_int], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA
                )
                anchor = (
                    max(2, int(np.min(pts_int[:, 0]))),
                    max(28, int(np.min(pts_int[:, 1])) - 4),
                )
                cv2.putText(
                    canvas,
                    name[:24],
                    anchor,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )
                box_count += 1
                box_kinds.add("OBB" if len(nums) == 8 else "POLY")

    kind_tag = "/".join(sorted(box_kinds)) if box_kinds else "NO-LBL"
    banner = f"{title[:36]} [{kind_tag}:{box_count}]"
    cv2.rectangle(canvas, (0, 0), (w, 22), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        banner,
        (6, 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _letterbox_tile(img_bgr: np.ndarray, tile_size: int) -> np.ndarray:
    """Resize image preserving aspect ratio into a square `tile_size x tile_size` tile."""
    h, w = img_bgr.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
    scale = min(tile_size / float(w), tile_size / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    tile = np.full((tile_size, tile_size, 3), 24, dtype=np.uint8)
    y0 = (tile_size - nh) // 2
    x0 = (tile_size - nw) // 2
    tile[y0 : y0 + nh, x0 : x0 + nw] = resized
    return tile


def create_raw_dataset_contact_sheet(
    dataset_name: str,
    dataset_dir: Path,
    output_path: Path,
    num_samples: int = 16,
    cols: int = 4,
    tile_size: int = 480,
    seed: int = 42,
    header_prefix: str = "Phase A Visual QC",
) -> Path:
    """Sample `num_samples` random images from a raw/converted OBB/HBB dataset and save a contact-sheet JPG."""
    pairs = discover_image_label_pairs(dataset_dir, include_unlabeled=True)
    if not pairs:
        raise FileNotFoundError(f"No images found under dataset directory: {dataset_dir}")

    id_to_name = _load_yolo_names(dataset_dir)
    rng = random.Random(seed)
    chosen = rng.sample(pairs, k=min(num_samples, len(pairs)))

    header_h = 44
    rows = math.ceil(len(chosen) / cols)
    grid_w = cols * tile_size
    grid_h = header_h + rows * tile_size
    grid = np.full((grid_h, grid_w, 3), 18, dtype=np.uint8)

    header_text = (
        f"{header_prefix} | {dataset_name} | showing {len(chosen)}/{len(pairs)} images "
        f"(seed={seed}, classes={len(id_to_name)})"
    )
    cv2.putText(
        grid,
        header_text[:120],
        (12, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    for idx, (img_path, lbl_path) in enumerate(chosen):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        annotated = _draw_raw_yolo_annotations(
            img_bgr=img,
            label_path=lbl_path,
            id_to_name=id_to_name,
            title=img_path.name,
        )
        tile = _letterbox_tile(annotated, tile_size)
        r = idx // cols
        c = idx % cols
        y_start = header_h + r * tile_size
        x_start = c * tile_size
        grid[y_start : y_start + tile_size, x_start : x_start + tile_size] = tile

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print(f"[QC] Saved raw contact sheet ({dataset_name}, {len(chosen)} samples) -> {output_path}")
    return output_path


def create_phase_a_contact_sheets(
    datasets_config: Path,
    raw_root: Path,
    output_dir: Path,
    only_sources: Optional[List[str]] = None,
    num_samples: int = 16,
    cols: int = 4,
    tile_size: int = 480,
    seed: int = 42,
) -> Dict[str, Path]:
    """Generate one 16-image contact sheet per candidate raw dataset for Phase A visual inspection."""
    with open(datasets_config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    output_dir.mkdir(parents=True, exist_ok=True)
    created: Dict[str, Path] = {}
    for src in cfg.get("sources", []):
        if not src.get("enabled", True):
            continue
        name = str(src["name"])
        if only_sources and name not in only_sources:
            continue
        dataset_dir = raw_root / name
        if not dataset_dir.exists():
            print(f"[WARN] Skipping contact sheet for missing dataset: {dataset_dir}")
            continue
        out_jpg = output_dir / f"contact_sheet_{name}.jpg"
        try:
            created[name] = create_raw_dataset_contact_sheet(
                dataset_name=name,
                dataset_dir=dataset_dir,
                output_path=out_jpg,
                num_samples=num_samples,
                cols=cols,
                tile_size=tile_size,
                seed=seed,
            )
        except Exception as exc:
            print(f"[WARN] Failed to build contact sheet for '{name}': {exc}")
    return created


def create_visual_qc_grid(
    processed_root: Path,
    taxonomy: Taxonomy,
    output_path: Path,
    num_samples: int = 24,
    cols: int = 4,
    tile_size: int = 480,
    seed: int = 42,
) -> Path:
    """Sample random annotated images across train/val and save a contact-sheet JPG."""
    pairs: List[Tuple[Path, Path]] = []
    for split in ("train", "val"):
        img_dir = processed_root / "images" / split
        lbl_dir = processed_root / "labels" / split
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                pairs.append((img_path, lbl_path))

    if not pairs:
        raise FileNotFoundError(f"No annotated images found under {processed_root}/images/{{train,val}}")

    rng = random.Random(seed)
    chosen = rng.sample(pairs, k=min(num_samples, len(pairs)))
    rows = math.ceil(len(chosen) / cols)
    grid = np.zeros((rows * tile_size, cols * tile_size, 3), dtype=np.uint8)

    for idx, (img_path, lbl_path) in enumerate(chosen):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        annotated = _draw_yolo_obb_on_image(img, lbl_path, taxonomy, title=img_path.name)
        tile = cv2.resize(annotated, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
        r = idx // cols
        c = idx % cols
        grid[r * tile_size : (r + 1) * tile_size, c * tile_size : (c + 1) * tile_size] = tile

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print(f"[QC] Saved Visual QC Grid ({len(chosen)} samples) -> {output_path}")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create Visual QC contact sheets for assembled OBB or raw Phase A datasets."
    )
    parser.add_argument("--processed-root", default=None, type=Path)
    parser.add_argument("--taxonomy", default="configs/taxonomy.yaml", type=Path)
    parser.add_argument("--output", default=None, type=Path)
    # Phase A raw contact-sheet mode
    parser.add_argument("--datasets-config", default=None, type=Path)
    parser.add_argument("--raw-root", default=None, type=Path)
    parser.add_argument("--output-dir", default=None, type=Path)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--num-samples", type=int, default=24)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--tile-size", type=int, default=480)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.datasets_config is not None:
        if args.raw_root is None or args.output_dir is None:
            raise ValueError("--raw-root and --output-dir are required with --datasets-config")
        create_phase_a_contact_sheets(
            datasets_config=args.datasets_config,
            raw_root=args.raw_root,
            output_dir=args.output_dir,
            only_sources=args.only,
            num_samples=args.num_samples,
            cols=args.cols,
            tile_size=args.tile_size,
            seed=args.seed,
        )
        return 0

    if args.processed_root is None or args.output is None:
        raise ValueError("Provide either (--processed-root + --output) or (--datasets-config + --raw-root + --output-dir)")

    taxonomy = Taxonomy.from_yaml(args.taxonomy)
    create_visual_qc_grid(
        processed_root=args.processed_root,
        taxonomy=taxonomy,
        output_path=args.output,
        num_samples=args.num_samples,
        cols=args.cols,
        tile_size=args.tile_size,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
