"""SAM-based HBB-to-OBB conversion wrapper (rfonod/hbb2obb) with strict geometric quality gates."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from vehicle_detection.data.assemble_obb_dataset import compute_phash_bits
from vehicle_detection.data.inspect_datasets import _infer_split_name, discover_image_label_pairs
from vehicle_detection.data.map_datasets import polygon_norm_to_obb_norm

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


@dataclass
class HBB2OBBFilterStats:
    files_processed: int = 0
    files_resumed: int = 0
    boxes_kept: int = 0
    polygon_boxes_converted: int = 0
    small_boxes_dropped: int = 0
    area_ratio_dropped: int = 0
    axis_fallback_dropped: int = 0
    invalid_lines_dropped: int = 0
    images_dropped_missing_label: int = 0
    images_masked_missing_label: int = 0
    images_warned_missing_label: int = 0

    @property
    def total_dropped_boxes(self) -> int:
        return (
            self.small_boxes_dropped
            + self.area_ratio_dropped
            + self.axis_fallback_dropped
            + self.invalid_lines_dropped
        )

    @property
    def total_input_boxes(self) -> int:
        return self.boxes_kept + self.total_dropped_boxes

    @property
    def box_drop_rate_pct(self) -> float:
        denom = self.total_input_boxes
        return round(100.0 * self.total_dropped_boxes / denom, 2) if denom > 0 else 0.0

    @property
    def image_mask_rate_pct(self) -> float:
        denom = self.files_processed
        return round(100.0 * self.images_masked_missing_label / denom, 2) if denom > 0 else 0.0

    @property
    def image_drop_rate_pct(self) -> float:
        denom = self.files_processed
        return round(100.0 * self.images_dropped_missing_label / denom, 2) if denom > 0 else 0.0

    def to_report_dict(self, source_name: str = "") -> Dict[str, Any]:
        denom_boxes = self.total_input_boxes
        denom_imgs = self.files_processed
        return {
            "source_name": source_name,
            "files_processed": self.files_processed,
            "files_resumed": self.files_resumed,
            "total_files": self.files_processed + self.files_resumed,
            "boxes_kept": self.boxes_kept,
            "polygon_boxes_converted": self.polygon_boxes_converted,
            "total_dropped_boxes": self.total_dropped_boxes,
            "total_input_boxes": denom_boxes,
            "small_boxes_dropped": self.small_boxes_dropped,
            "area_ratio_dropped": self.area_ratio_dropped,
            "axis_fallback_dropped": self.axis_fallback_dropped,
            "invalid_lines_dropped": self.invalid_lines_dropped,
            "box_drop_rate_pct": self.box_drop_rate_pct,
            "small_box_drop_rate_pct": (
                round(100.0 * self.small_boxes_dropped / denom_boxes, 2) if denom_boxes > 0 else 0.0
            ),
            "area_ratio_drop_rate_pct": (
                round(100.0 * self.area_ratio_dropped / denom_boxes, 2) if denom_boxes > 0 else 0.0
            ),
            "axis_fallback_drop_rate_pct": (
                round(100.0 * self.axis_fallback_dropped / denom_boxes, 2)
                if denom_boxes > 0
                else 0.0
            ),
            "images_masked_missing_label": self.images_masked_missing_label,
            "images_dropped_missing_label": self.images_dropped_missing_label,
            "images_warned_missing_label": self.images_warned_missing_label,
            "image_mask_rate_pct": self.image_mask_rate_pct,
            "image_drop_rate_pct": self.image_drop_rate_pct,
            "image_warn_rate_pct": (
                round(100.0 * self.images_warned_missing_label / denom_imgs, 2)
                if denom_imgs > 0
                else 0.0
            ),
        }


def _hbb_to_corners_norm(cx: float, cy: float, w: float, h: float) -> np.ndarray:
    x1, y1 = cx - w / 2.0, cy - h / 2.0
    x2, y2 = cx + w / 2.0, cy + h / 2.0
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)


def _is_exact_hbb_fallback(obb_pts_norm: np.ndarray, hbb_corners_norm: np.ndarray, tol: float = 1e-3) -> bool:
    """Detect naive 0-degree HBB->OBB fallback where OBB corners exactly match the input HBB rectangle."""
    # Compare sorted corners so vertex ordering differences don't fool the check
    obb_sorted = obb_pts_norm[np.lexsort((obb_pts_norm[:, 1], obb_pts_norm[:, 0]))]
    hbb_sorted = hbb_corners_norm[np.lexsort((hbb_corners_norm[:, 1], hbb_corners_norm[:, 0]))]
    return bool(np.max(np.abs(obb_sorted - hbb_sorted)) < tol)


def _parse_hbb_lines(hbb_label_path: Path) -> List[Tuple[int, float, float, float, float]]:
    boxes: List[Tuple[int, float, float, float, float]] = []
    if not hbb_label_path.exists():
        return boxes
    for line in hbb_label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) == 5:
            try:
                boxes.append(
                    (
                        int(float(parts[0])),
                        float(parts[1]),
                        float(parts[2]),
                        float(parts[3]),
                        float(parts[4]),
                    )
                )
            except ValueError:
                continue
    return boxes


def _mask_dropped_regions_in_image(
    image_bgr: np.ndarray,
    dropped_boxes_px: List[Tuple[int, int, int, int]],
) -> np.ndarray:
    """Fill dropped vehicle regions with the image median BGR color to avoid Missing-Label FN penalties."""
    masked = image_bgr.copy()
    h, w = masked.shape[:2]
    fill_bgr = tuple(int(v) for v in np.median(masked.reshape(-1, 3), axis=0))
    for x1, y1, x2, y2 in dropped_boxes_px:
        cx1 = max(0, min(w - 1, x1))
        cy1 = max(0, min(h - 1, y1))
        cx2 = max(0, min(w, x2))
        cy2 = max(0, min(h, y2))
        if cx2 > cx1 and cy2 > cy1:
            cv2.rectangle(masked, (cx1, cy1), (cx2, cy2), fill_bgr, -1)
    return masked


def validate_and_filter_obb_file(
    obb_label_path: Path,
    hbb_label_path: Optional[Path],
    image_size: Tuple[int, int],
    output_label_path: Path,
    min_side_px: float = 20.0,
    min_area_ratio: float = 0.15,
    max_area_ratio: float = 1.35,
    reject_axis_aligned_fallback: bool = True,
    image_bgr: Optional[np.ndarray] = None,
    output_image_path: Optional[Path] = None,
    on_dropped_boxes: str = "warn",
    warn_dropped_per_image: int = 2,
) -> HBB2OBBFilterStats:
    """Validate SAM-generated 9-column YOLO-OBB boxes against size, area, and exact HBB fallback rules.

    Note on 0/90-degree vehicles:
        `_is_exact_hbb_fallback` ONLY rejects boxes whose 4 corners match the original input HBB
        rectangle within `tol=1e-3` (indicating SAM failed and copied the HBB verbatim). Genuine
        0-degree or 90-degree vehicles segmented tightly by SAM are preserved.

    Missing-label mitigation (`on_dropped_boxes`):
        - "warn": keep image/labels and count warning if dropped >= `warn_dropped_per_image`.
        - "drop_image": skip writing label & image if dropped >= `warn_dropped_per_image`.
        - "mask_objects": paint over dropped HBB/OBB regions in `output_image_path` with median color.
    """
    img_w, img_h = image_size
    stats = HBB2OBBFilterStats(files_processed=1)
    hbb_boxes = _parse_hbb_lines(hbb_label_path) if hbb_label_path else []

    kept_lines: List[str] = []
    dropped_boxes_px: List[Tuple[int, int, int, int]] = []
    raw_lines = obb_label_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    def _record_drop_region(pts_px_arr: np.ndarray, hbb_idx: int) -> None:
        if hbb_idx < len(hbb_boxes):
            _, hcx, hcy, hw, hh = hbb_boxes[hbb_idx]
            x1 = int((hcx - hw / 2.0) * img_w)
            y1 = int((hcy - hh / 2.0) * img_h)
            x2 = int((hcx + hw / 2.0) * img_w)
            y2 = int((hcy + hh / 2.0) * img_h)
            dropped_boxes_px.append((x1, y1, x2, y2))
        else:
            dropped_boxes_px.append(
                (
                    int(np.min(pts_px_arr[:, 0])),
                    int(np.min(pts_px_arr[:, 1])),
                    int(np.max(pts_px_arr[:, 0])),
                    int(np.max(pts_px_arr[:, 1])),
                )
            )

    for idx, line in enumerate(raw_lines):
        parts = line.strip().split()
        if not parts:
            continue
        if len(parts) != 9:
            stats.invalid_lines_dropped += 1
            continue
        try:
            cls_id = int(float(parts[0]))
            coords_norm = [float(v) for v in parts[1:9]]
        except ValueError:
            stats.invalid_lines_dropped += 1
            continue

        pts_norm = np.array(coords_norm, dtype=np.float32).reshape(4, 2)
        pts_norm = np.clip(pts_norm, 0.0, 1.0)
        pts_px = pts_norm.copy()
        pts_px[:, 0] *= float(img_w)
        pts_px[:, 1] *= float(img_h)

        (_, _), (box_w, box_h), _ = cv2.minAreaRect(pts_px)
        short_side = min(float(box_w), float(box_h))
        if short_side < min_side_px:
            stats.small_boxes_dropped += 1
            _record_drop_region(pts_px, idx)
            continue

        # Cross-check against matching input HBB if available
        if idx < len(hbb_boxes):
            _, hcx, hcy, hw, hh = hbb_boxes[idx]
            hbb_corners = _hbb_to_corners_norm(hcx, hcy, hw, hh)
            if reject_axis_aligned_fallback and _is_exact_hbb_fallback(pts_norm, hbb_corners):
                stats.axis_fallback_dropped += 1
                _record_drop_region(pts_px, idx)
                continue

            hbb_area_px = max(1e-6, (hw * img_w) * (hh * img_h))
            obb_area_px = float(box_w) * float(box_h)
            ratio = obb_area_px / hbb_area_px
            if ratio < min_area_ratio or ratio > max_area_ratio:
                stats.area_ratio_dropped += 1
                _record_drop_region(pts_px, idx)
                continue

        flat = " ".join(f"{float(v):.6f}" for v in pts_norm.reshape(-1))
        kept_lines.append(f"{cls_id} {flat}")
        stats.boxes_kept += 1

    dropped_cnt = stats.total_dropped_boxes
    if dropped_cnt >= warn_dropped_per_image:
        stats.images_warned_missing_label += 1
        if on_dropped_boxes == "drop_image":
            stats.images_dropped_missing_label += 1
            stats.boxes_kept = 0
            return stats

    output_label_path.parent.mkdir(parents=True, exist_ok=True)
    output_label_path.write_text(
        "\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8"
    )

    if output_image_path is not None and image_bgr is not None:
        output_image_path.parent.mkdir(parents=True, exist_ok=True)
        if on_dropped_boxes == "mask_objects" and dropped_boxes_px:
            masked_img = _mask_dropped_regions_in_image(image_bgr, dropped_boxes_px)
            cv2.imwrite(str(output_image_path), masked_img)
            stats.images_masked_missing_label += 1
        else:
            cv2.imwrite(str(output_image_path), image_bgr)

    return stats


def _has_direct_images(directory: Path) -> bool:
    return directory.is_dir() and any(
        p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in directory.iterdir()
    )


def _find_split_dirs(dataset_dir: Path) -> List[Tuple[str, Path, Path]]:
    """Locate (split_name, images_dir, labels_dir) pairs inside a YOLO dataset directory.

    Supports:
    - `{split}/images` + `{split}/labels` (Roboflow)
    - `images/{split}` + `labels/{split}` (Ultralytics Platform `ul://` / standard YOLO)
    - Nested Kaggle wrapper folders for either split style
    - Flat `images/` + `labels/` (or sidecar `.txt` in root) with no sub-splits
    """
    splits: List[Tuple[str, Path, Path]] = []

    # 1) Standard Roboflow layout: <root>/{train,valid,val,test}/{images,labels}
    for split in ("train", "valid", "val", "test"):
        img_d = dataset_dir / split / "images"
        lbl_d = dataset_dir / split / "labels"
        if img_d.is_dir() and lbl_d.is_dir():
            splits.append((split, img_d, lbl_d))
    if splits:
        return splits

    # 2) Ultralytics Platform (`ul://`) / YOLO layout: <root>/{images,labels}/{train,valid,val,test}
    for split in ("train", "valid", "val", "test"):
        img_d = dataset_dir / "images" / split
        lbl_d = dataset_dir / "labels" / split
        if img_d.is_dir() and lbl_d.is_dir():
            splits.append((split, img_d, lbl_d))
    if splits:
        return splits

    # 3) Kaggle nested wrapper folders: <root>/<wrapper>/{split}/{images,labels}
    for split in ("train", "valid", "val", "test"):
        candidates = sorted(
            (p for p in dataset_dir.rglob(split) if p.is_dir()),
            key=lambda p: len(p.parts),
        )
        for cand in candidates:
            img_d = cand / "images"
            lbl_d = cand / "labels"
            if img_d.is_dir() and lbl_d.is_dir():
                splits.append((split, img_d, lbl_d))
                break
    if splits:
        return splits

    # 4) Nested Ultralytics layout: <root>/<wrapper>/images/{split} + <root>/<wrapper>/labels/{split}
    for img_root in sorted(
        (p for p in dataset_dir.rglob("images") if p.is_dir()),
        key=lambda p: len(p.parts),
    ):
        lbl_root = img_root.parent / "labels"
        if not lbl_root.is_dir():
            continue
        for split in ("train", "valid", "val", "test"):
            img_d = img_root / split
            lbl_d = lbl_root / split
            if img_d.is_dir() and lbl_d.is_dir():
                splits.append((split, img_d, lbl_d))
        if splits:
            return splits

    # 5) Flat `images/` + `labels/` (direct or nested wrapper) without sub-splits
    for img_d in sorted(
        (p for p in [dataset_dir / "images", *dataset_dir.rglob("images")] if p.is_dir()),
        key=lambda p: len(p.parts),
    ):
        lbl_d = img_d.parent / "labels"
        if lbl_d.is_dir() and _has_direct_images(img_d):
            return [("all", img_d, lbl_d)]

    # 6) Completely flat directory with sidecar images and .txt labels
    if _has_direct_images(dataset_dir) and any(dataset_dir.glob("*.txt")):
        return [("all", dataset_dir, dataset_dir)]

    return splits


def _split_hbb_and_direct_obb_lines(
    label_path: Path, img_w: int, img_h: int
) -> Tuple[List[str], List[str]]:
    """Split a mixed YOLO label file into 5-col HBB lines and directly converted 9-col OBB lines.

    Any 9-col OBB or >9-col YOLO-polygon line is converted/kept directly via cv2.minAreaRect
    so SAM is only invoked on 5-col HBB lines.
    """
    hbb_lines: List[str] = []
    direct_obb_lines: List[str] = []
    if not label_path.exists():
        return hbb_lines, direct_obb_lines

    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if len(parts) == 5:
            try:
                int(float(parts[0]))
                [float(v) for v in parts[1:5]]
            except ValueError:
                continue
            hbb_lines.append(" ".join(parts))
            continue

        if len(parts) >= 9 and (len(parts) - 1) % 2 == 0:
            try:
                cls_id = int(float(parts[0]))
                coords = [float(v) for v in parts[1:]]
            except ValueError:
                continue
            if len(coords) == 8:
                norm = [min(1.0, max(0.0, v)) for v in coords]
            else:
                norm = polygon_norm_to_obb_norm(coords, img_w, img_h)
            flat = " ".join(f"{float(v):.6f}" for v in norm)
            direct_obb_lines.append(f"{cls_id} {flat}")

    return hbb_lines, direct_obb_lines


def _ensure_image_symlink(src_img: Path, dst_img: Path) -> None:
    if dst_img.exists() or dst_img.is_symlink():
        return
    try:
        dst_img.symlink_to(src_img.resolve())
    except OSError:
        shutil.copy2(src_img, dst_img)


def prepare_deduped_hbb_subset(
    raw_dataset_dir: Path,
    staged_dir: Path,
    *,
    max_images: Optional[int] = None,
    phash_max_distance: int = 4,
    seed: int = 42,
    include_unlabeled: bool = False,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    """Deduplicate an HBB dataset via intra-dataset pHash and optionally cap to `max_images` BEFORE SAM.

    Stages selected image/label pairs into a clean YOLO directory (`images/<split>/`,
    `labels/<split>/`, plus `data.yaml`/`classes.txt`) using symlinks (copy fallback on Windows).
    Writes `prep_manifest.json` so resumed Colab/Kaggle runs reuse the exact same subset.
    """
    raw_dataset_dir = Path(raw_dataset_dir)
    staged_dir = Path(staged_dir)
    manifest_path = staged_dir / "prep_manifest.json"

    if not force_rebuild and manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                existing.get("max_images") == max_images
                and existing.get("phash_max_distance") == phash_max_distance
                and existing.get("seed") == seed
                and int(existing.get("selected_images", 0)) > 0
            ):
                staged_pairs = discover_image_label_pairs(staged_dir, include_unlabeled=include_unlabeled)
                if len(staged_pairs) == int(existing["selected_images"]):
                    print(
                        f"[PRE-SAM SKIP] Reusing staged subset at {staged_dir} "
                        f"({existing['selected_images']} images, seed={seed})"
                    )
                    return existing
        except (ValueError, OSError, KeyError):
            pass

    pairs = discover_image_label_pairs(raw_dataset_dir, include_unlabeled=include_unlabeled)
    if not pairs:
        raise FileNotFoundError(f"No labeled images found under raw HBB dataset: {raw_dataset_dir}")

    # Vectorized greedy intra-dataset 64-bit pHash deduplication (preallocated matrix, zero reallocs)
    unique_pairs: List[Tuple[Path, Optional[Path]]] = []
    accepted_mat = np.empty((len(pairs), 8), dtype=np.uint8)
    n_accepted = 0
    unreadable = 0
    dups_removed = 0

    for img_path, lbl_path in pairs:
        img = cv2.imread(str(img_path))
        if img is None:
            unreadable += 1
            continue
        packed = np.packbits(compute_phash_bits(img).astype(np.uint8))
        is_dup = False
        if n_accepted > 0:
            dists = _POPCOUNT_LUT[np.bitwise_xor(accepted_mat[:n_accepted], packed[None, :])].sum(axis=1)
            if int(dists.min()) <= phash_max_distance:
                is_dup = True

        if is_dup:
            dups_removed += 1
        else:
            unique_pairs.append((img_path, lbl_path))
            accepted_mat[n_accepted] = packed
            n_accepted += 1

    # Seeded deterministic cap AFTER dedup
    if max_images is not None and max_images > 0 and len(unique_pairs) > max_images:
        rng = random.Random(seed)
        chosen_indices = sorted(rng.sample(range(len(unique_pairs)), k=max_images))
        selected_pairs = [unique_pairs[i] for i in chosen_indices]
    else:
        selected_pairs = list(unique_pairs)

    if staged_dir.exists():
        shutil.rmtree(staged_dir)
    staged_dir.mkdir(parents=True, exist_ok=True)

    # Copy dataset metadata (data.yaml / *.yml / classes.txt)
    for meta_name in ("data.yaml", "dataset.yaml", "classes.txt"):
        matches = sorted(raw_dataset_dir.rglob(meta_name))
        if matches:
            shutil.copy2(matches[0], staged_dir / meta_name)
    for yml in sorted(raw_dataset_dir.glob("*.y*ml")):
        if yml.is_file() and not (staged_dir / yml.name).exists():
            shutil.copy2(yml, staged_dir / yml.name)

    selected_rels: List[str] = []
    split_counts: Dict[str, int] = {}
    for img_path, lbl_path in selected_pairs:
        split_name = _infer_split_name(img_path, raw_dataset_dir)
        out_img_dir = staged_dir / "images" / split_name
        out_lbl_dir = staged_dir / "labels" / split_name
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        dst_img = out_img_dir / img_path.name
        if dst_img.exists() or dst_img.is_symlink():
            # Rare stem collision across nested dirs -> disambiguate deterministically
            stem = f"{img_path.parent.name}_{img_path.stem}"
            dst_img = out_img_dir / f"{stem}{img_path.suffix}"
            dst_lbl = out_lbl_dir / f"{stem}.txt"
        else:
            dst_lbl = out_lbl_dir / f"{img_path.stem}.txt"

        _ensure_image_symlink(img_path, dst_img)
        if lbl_path is not None and lbl_path.is_file():
            shutil.copy2(lbl_path, dst_lbl)
        else:
            dst_lbl.write_text("", encoding="utf-8")

        split_counts[split_name] = split_counts.get(split_name, 0) + 1
        selected_rels.append(img_path.relative_to(raw_dataset_dir).as_posix())

    summary: Dict[str, Any] = {
        "source_dir": str(raw_dataset_dir),
        "staged_dir": str(staged_dir),
        "total_images": len(pairs),
        "unreadable_images": unreadable,
        "intra_duplicates_removed": dups_removed,
        "unique_images": len(unique_pairs),
        "selected_images": len(selected_pairs),
        "max_images": max_images,
        "phash_max_distance": phash_max_distance,
        "seed": seed,
        "split_counts": split_counts,
        "selected_rel_paths": selected_rels,
    }
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[PRE-SAM PREP] {raw_dataset_dir.name}: total={len(pairs)} -> "
        f"unique={len(unique_pairs)} (removed {dups_removed} intra-dups, dist<={phash_max_distance}) -> "
        f"selected={len(selected_pairs)} (cap={max_images}, seed={seed}) -> {staged_dir}"
    )
    return summary


def _restore_checkpoints(checkpoint_src_dir: Optional[Path], converted_dataset_dir: Path) -> int:
    """Restore saved chunk .tar archives from persistent checkpoint storage into converted_dataset_dir."""
    if checkpoint_src_dir is None or not checkpoint_src_dir.exists():
        return 0
    archives = sorted(checkpoint_src_dir.glob("*.tar"))
    for tar_path in archives:
        try:
            with tarfile.open(tar_path, "r") as tf:
                tf.extractall(converted_dataset_dir)
        except (tarfile.TarError, OSError) as exc:
            print(f"[WARN] Skipping corrupt checkpoint archive {tar_path.name}: {exc}")
    if archives:
        print(f"[RESUME] Restored {len(archives)} checkpoint archive(s) from {checkpoint_src_dir}")
    return len(archives)


def _sync_chunk_checkpoint(
    checkpoint_src_dir: Optional[Path],
    converted_dataset_dir: Path,
    split_name: str,
    chunk_stems: List[Tuple[str, str]],
) -> Optional[Path]:
    """Atomically write a single .tar archive per chunk containing converted labels + masked images."""
    if checkpoint_src_dir is None or not chunk_stems:
        return None
    checkpoint_src_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(checkpoint_src_dir.glob(f"{split_name}_chunk_*.tar"))
    next_idx = len(existing)
    tar_path = checkpoint_src_dir / f"{split_name}_chunk_{next_idx:04d}.tar"
    tmp_tar = checkpoint_src_dir / f".{tar_path.name}.tmp"

    with tarfile.open(tmp_tar, "w") as tf:
        for yml in converted_dataset_dir.glob("*.yaml"):
            tf.add(yml, arcname=yml.name)
        for stem, img_name in chunk_stems:
            lbl = converted_dataset_dir / split_name / "labels" / f"{stem}.txt"
            if lbl.exists():
                tf.add(lbl, arcname=f"{split_name}/labels/{lbl.name}")
            img = converted_dataset_dir / split_name / "images" / img_name
            # Only archive real files (e.g. masked images); unmasked files are symlinked on resume
            if img.exists() and not img.is_symlink():
                tf.add(img, arcname=f"{split_name}/images/{img.name}")

    tmp_tar.replace(tar_path)
    return tar_path


def run_hbb2obb_on_dataset(
    source_name: str,
    raw_dataset_dir: Path,
    converted_dataset_dir: Path,
    sam_model: str = "sam2.1_b",
    device: str = "cuda",
    min_side_px: float = 20.0,
    min_area_ratio: float = 0.15,
    max_area_ratio: float = 1.35,
    reject_axis_aligned_fallback: bool = True,
    on_dropped_boxes: str = "mask_objects",
    warn_dropped_per_image: int = 2,
    chunk_size: int = 500,
    checkpoint_dir: Optional[Path] = None,
    on_chunk_saved: Optional[Callable[[Path], None]] = None,
    report_json: Optional[Path] = None,
) -> HBB2OBBFilterStats:
    """Invoke rfonod/hbb2obb in resumable chunks on 5-col HBB lines, converting polygons directly."""
    if shutil.which("hbb2obb") is None:
        raise RuntimeError(
            "CLI 'hbb2obb' not found. Install rfonod/hbb2obb first:\n"
            "  pip install git+https://github.com/rfonod/hbb2obb.git"
        )

    splits = _find_split_dirs(raw_dataset_dir)
    if not splits:
        raise FileNotFoundError(f"No YOLO images/labels split directories found under {raw_dataset_dir}")

    converted_dataset_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_src_dir = (checkpoint_dir / source_name) if checkpoint_dir is not None else None
    _restore_checkpoints(checkpoint_src_dir, converted_dataset_dir)

    # Copy data.yaml / *.yml so downstream assembly retains source class names.
    # Kaggle bundles often keep metadata beside a nested wrapper folder (e.g. KIIT-MiTA/).
    meta_dirs = {raw_dataset_dir}
    for _, img_dir, _ in splits:
        for depth in (2, 3):
            cand = img_dir.parents[depth - 1]
            if cand == raw_dataset_dir or raw_dataset_dir in cand.parents:
                meta_dirs.add(cand)
    copied_meta: set[str] = set()
    for meta_dir in sorted(meta_dirs, key=lambda p: len(p.parts)):
        for yml in sorted(
            p
            for p in meta_dir.glob("*")
            if p.is_file() and p.suffix.lower() in {".yaml", ".yml"}
        ):
            if yml.name in copied_meta:
                continue
            shutil.copy2(yml, converted_dataset_dir / yml.name)
            copied_meta.add(yml.name)

    total = HBB2OBBFilterStats()
    for split_name, img_dir, hbb_lbl_dir in splits:
        out_img_dir = converted_dataset_dir / split_name / "images"
        out_lbl_dir = converted_dataset_dir / split_name / "labels"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        all_imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        pending_imgs: List[Path] = []
        for img_path in all_imgs:
            out_lbl = out_lbl_dir / f"{img_path.stem}.txt"
            if out_lbl.exists():
                _ensure_image_symlink(img_path, out_img_dir / img_path.name)
                total.files_resumed += 1
            else:
                pending_imgs.append(img_path)

        if total.files_resumed > 0:
            print(f"[RESUME] {source_name}/{split_name}: skipped {total.files_resumed} already converted image(s).")
        if not pending_imgs:
            continue

        effective_chunk = chunk_size if chunk_size > 0 else len(pending_imgs)
        num_chunks = (len(pending_imgs) + effective_chunk - 1) // effective_chunk

        for chunk_idx in range(num_chunks):
            chunk_imgs = pending_imgs[chunk_idx * effective_chunk : (chunk_idx + 1) * effective_chunk]
            tmp_chunk_in_img = converted_dataset_dir / "_tmp_chunk_in" / split_name / "images"
            tmp_chunk_in_lbl = converted_dataset_dir / "_tmp_chunk_in" / split_name / "labels"
            tmp_raw_obb = converted_dataset_dir / "_tmp_sam_obb" / split_name
            shutil.rmtree(tmp_chunk_in_img.parent, ignore_errors=True)
            shutil.rmtree(tmp_raw_obb, ignore_errors=True)
            tmp_chunk_in_img.mkdir(parents=True, exist_ok=True)
            tmp_chunk_in_lbl.mkdir(parents=True, exist_ok=True)
            tmp_raw_obb.mkdir(parents=True, exist_ok=True)

            # Separate pure/mixed HBB vs direct polygon/OBB per image in chunk
            chunk_meta: Dict[str, Tuple[Path, np.ndarray, List[str], List[str]]] = {}
            sam_count = 0
            for img_path in chunk_imgs:
                im = cv2.imread(str(img_path))
                if im is None:
                    continue
                ih, iw = im.shape[:2]
                raw_lbl = hbb_lbl_dir / f"{img_path.stem}.txt"
                hbb_lines, direct_obb_lines = _split_hbb_and_direct_obb_lines(raw_lbl, iw, ih)
                chunk_meta[img_path.stem] = (img_path, im, hbb_lines, direct_obb_lines)
                if hbb_lines:
                    sam_count += 1
                    _ensure_image_symlink(img_path, tmp_chunk_in_img / img_path.name)
                    (tmp_chunk_in_lbl / f"{img_path.stem}.txt").write_text(
                        "\n".join(hbb_lines) + "\n", encoding="utf-8"
                    )

            if sam_count > 0:
                models_dir = converted_dataset_dir.parent / "_sam_models"
                cmd = [
                    "hbb2obb",
                    str(tmp_chunk_in_img),
                    "--hbb_dir",
                    str(tmp_chunk_in_lbl),
                    "--obb_dir",
                    str(tmp_raw_obb),
                    "--sam_models",
                    sam_model,
                    "--normalize",
                    "--device",
                    device,
                    "--models_dir",
                    str(models_dir),
                ]
                print(
                    f"[HBB2OBB] {source_name}/{split_name} chunk {chunk_idx + 1}/{num_chunks} "
                    f"({sam_count} HBB imgs, {len(chunk_meta) - sam_count} direct poly/OBB)..."
                )
                subprocess.run(cmd, check=True)

            synced_stems: List[Tuple[str, str]] = []
            for stem, (img_path, img, hbb_lines, direct_obb_lines) in chunk_meta.items():
                h, w = img.shape[:2]
                out_lbl = out_lbl_dir / f"{stem}.txt"
                dst_img = out_img_dir / img_path.name
                if dst_img.exists() or dst_img.is_symlink():
                    dst_img.unlink()

                if not hbb_lines:
                    # Direct polygon/OBB only -> write without invoking SAM
                    out_lbl.write_text(
                        "\n".join(direct_obb_lines) + ("\n" if direct_obb_lines else ""),
                        encoding="utf-8",
                    )
                    _ensure_image_symlink(img_path, dst_img)
                    total.files_processed += 1
                    total.boxes_kept += len(direct_obb_lines)
                    total.polygon_boxes_converted += len(direct_obb_lines)
                    synced_stems.append((stem, img_path.name))
                    continue

                raw_obb_txt = tmp_raw_obb / f"{stem}.txt"
                if not raw_obb_txt.exists():
                    alt_txt = tmp_raw_obb / "labels" / f"{stem}.txt"
                    if alt_txt.exists():
                        raw_obb_txt = alt_txt
                    elif direct_obb_lines:
                        out_lbl.write_text("\n".join(direct_obb_lines) + "\n", encoding="utf-8")
                        _ensure_image_symlink(img_path, dst_img)
                        total.files_processed += 1
                        total.boxes_kept += len(direct_obb_lines)
                        total.polygon_boxes_converted += len(direct_obb_lines)
                        synced_stems.append((stem, img_path.name))
                        continue
                    else:
                        continue

                st = validate_and_filter_obb_file(
                    obb_label_path=raw_obb_txt,
                    hbb_label_path=tmp_chunk_in_lbl / f"{stem}.txt",
                    image_size=(w, h),
                    output_label_path=out_lbl,
                    min_side_px=min_side_px,
                    min_area_ratio=min_area_ratio,
                    max_area_ratio=max_area_ratio,
                    reject_axis_aligned_fallback=reject_axis_aligned_fallback,
                    image_bgr=img if on_dropped_boxes == "mask_objects" else None,
                    output_image_path=dst_img if on_dropped_boxes == "mask_objects" else None,
                    on_dropped_boxes=on_dropped_boxes,
                    warn_dropped_per_image=warn_dropped_per_image,
                )
                if direct_obb_lines and out_lbl.exists():
                    existing_txt = out_lbl.read_text(encoding="utf-8").strip()
                    merged = ([existing_txt] if existing_txt else []) + direct_obb_lines
                    out_lbl.write_text("\n".join(merged) + "\n", encoding="utf-8")
                    total.boxes_kept += len(direct_obb_lines)
                    total.polygon_boxes_converted += len(direct_obb_lines)

                if st.images_dropped_missing_label == 0:
                    _ensure_image_symlink(img_path, dst_img)
                    synced_stems.append((stem, img_path.name))

                total.files_processed += st.files_processed
                total.boxes_kept += st.boxes_kept
                total.small_boxes_dropped += st.small_boxes_dropped
                total.area_ratio_dropped += st.area_ratio_dropped
                total.axis_fallback_dropped += st.axis_fallback_dropped
                total.invalid_lines_dropped += st.invalid_lines_dropped
                total.images_dropped_missing_label += st.images_dropped_missing_label
                total.images_masked_missing_label += st.images_masked_missing_label
                total.images_warned_missing_label += st.images_warned_missing_label

            saved_tar = _sync_chunk_checkpoint(
                checkpoint_src_dir, converted_dataset_dir, split_name, synced_stems
            )
            if saved_tar is not None and on_chunk_saved is not None:
                on_chunk_saved(saved_tar)
            shutil.rmtree(tmp_chunk_in_img.parent, ignore_errors=True)
            shutil.rmtree(tmp_raw_obb, ignore_errors=True)

    print(
        f"[HBB2OBB DONE] {source_name}: files={total.files_processed} (resumed={total.files_resumed}) "
        f"| kept={total.boxes_kept} (poly_converted={total.polygon_boxes_converted}) "
        f"| drop_rate={total.box_drop_rate_pct}% "
        f"(small<{min_side_px}px={total.small_boxes_dropped}, area={total.area_ratio_dropped}, "
        f"exact_hbb_fallback={total.axis_fallback_dropped}) "
        f"| missing_lbl_action={on_dropped_boxes} "
        f"(mask_rate={total.image_mask_rate_pct}%, warned={total.images_warned_missing_label}, "
        f"masked={total.images_masked_missing_label}, dropped_imgs={total.images_dropped_missing_label})"
    )
    if total.images_warned_missing_label > 0:
        print(
            f"  [WARN] {total.images_warned_missing_label} image(s) in '{source_name}' had "
            f">= {warn_dropped_per_image} dropped boxes (handled via '{on_dropped_boxes}')."
        )
    if report_json is not None:
        report_payload = total.to_report_dict(source_name=source_name)
        # Count on-disk converted images & boxes as well (remains accurate even on full resume)
        on_disk_pairs = discover_image_label_pairs(converted_dataset_dir, include_unlabeled=False)
        on_disk_boxes = 0
        for _, lbl_p in on_disk_pairs:
            if lbl_p is not None and lbl_p.is_file():
                on_disk_boxes += sum(
                    1
                    for ln in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines()
                    if ln.strip()
                )
        report_payload["converted_images_on_disk"] = len(on_disk_pairs)
        report_payload["converted_boxes_on_disk"] = on_disk_boxes
        report_payload["sam_model"] = sam_model
        report_payload["min_side_px"] = min_side_px
        report_payload["min_area_ratio"] = min_area_ratio
        report_payload["max_area_ratio"] = max_area_ratio
        report_payload["on_dropped_boxes"] = on_dropped_boxes
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
        print(f"[SAVED] SAM QC report -> {report_json}")
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert 5-col HBB datasets to 9-col OBB via SAM.")
    parser.add_argument("--datasets-config", default="configs/datasets_camo.yaml", type=Path)
    parser.add_argument("--inspection-json", required=True, type=Path)
    parser.add_argument("--raw-root", default=None, type=Path)
    parser.add_argument("--converted-root", default=None, type=Path)
    parser.add_argument("--sam-model", default=None, type=str)
    parser.add_argument("--chunk-size", default=None, type=int)
    parser.add_argument("--checkpoint-dir", default=None, type=Path)
    args = parser.parse_args()

    with open(args.datasets_config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_root = args.raw_root or Path(cfg["workspace"]["raw_root"])
    converted_root = args.converted_root or Path(cfg["workspace"]["converted_root"])
    h_cfg = cfg.get("hbb2obb", {})
    sam_model = args.sam_model or str(h_cfg.get("sam_model", "sam2.1_b"))
    chunk_size = args.chunk_size if args.chunk_size is not None else int(h_cfg.get("chunk_size", 500))
    cfg_ckpt = str(h_cfg.get("checkpoint_dir", "")).strip()
    checkpoint_dir = args.checkpoint_dir or (Path(cfg_ckpt) if cfg_ckpt else None)

    reports = json.loads(args.inspection_json.read_text(encoding="utf-8"))
    converted_any = False
    for r in reports:
        if not r.get("needs_hbb2obb"):
            print(f"[SKIP] {r['name']} (format={r['detected_format']} does not need HBB->OBB)")
            continue
        converted_any = True
        run_hbb2obb_on_dataset(
            source_name=r["name"],
            raw_dataset_dir=raw_root / r["name"],
            converted_dataset_dir=converted_root / r["name"],
            sam_model=sam_model,
            device=str(h_cfg.get("device", "cuda")),
            min_side_px=float(h_cfg.get("min_side_px", 20.0)),
            min_area_ratio=float(h_cfg.get("min_area_ratio", 0.15)),
            max_area_ratio=float(h_cfg.get("max_area_ratio", 1.35)),
            reject_axis_aligned_fallback=bool(h_cfg.get("reject_axis_aligned_fallback", True)),
            on_dropped_boxes=str(h_cfg.get("on_dropped_boxes", "mask_objects")),
            warn_dropped_per_image=int(h_cfg.get("warn_dropped_per_image", 2)),
            chunk_size=chunk_size,
            checkpoint_dir=checkpoint_dir,
        )

    if not converted_any:
        print("[INFO] No HBB datasets required SAM conversion.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
