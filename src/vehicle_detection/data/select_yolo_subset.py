"""Select class-focused subsets from flat YOLO HBB datasets (e.g. Kaggle xView tiles).

Some large Kaggle/HF mirrors store images with sidecar `.txt` labels plus separate
split list files. Converting every tile through SAM is wasteful when only a handful of
classes are needed. This module copies only images that contain at least one target
class, filters their labels to those classes, and writes a standard YOLO split layout
that `convert_hbb2obb` / `assemble_obb_dataset` can consume.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import yaml

from vehicle_detection.data.convert_hbb2obb import _find_split_dirs
from vehicle_detection.data.inspect_datasets import IMAGE_EXTS, _load_yolo_names


def _resolve_label(image_path: Path, images_dir: Path) -> Path:
    sidecar = image_path.with_suffix(".txt")
    if sidecar.exists():
        return sidecar
    sibling_labels = images_dir.parent / "labels" / f"{image_path.stem}.txt"
    return sibling_labels


def _collect_split_members(
    source_dir: Path, split_files: Mapping[str, Path]
) -> Dict[str, List[Path]]:
    images_by_name = {
        p.name: p
        for p in source_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }
    members: Dict[str, List[Path]] = {}
    for split, list_path in split_files.items():
        seen: set[str] = set()
        picked: List[Path] = []
        for line in Path(list_path).read_text(encoding="utf-8").splitlines():
            name = Path(line.strip()).name
            if not name or name in seen:
                continue
            image_path = images_by_name.get(name)
            if image_path is None:
                continue
            seen.add(name)
            picked.append(image_path)
        members[split] = picked
    return members


def _collect_dir_members(source_dir: Path) -> Dict[str, List[Path]]:
    members: Dict[str, List[Path]] = {}
    for split, img_dir, _ in _find_split_dirs(source_dir):
        members[split] = sorted(
            p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS
        )
    return members


def _target_class_ids(
    id_to_name: Mapping[int, str], keep_class_names: List[str]
) -> Dict[int, str]:
    wanted = {name.strip().lower() for name in keep_class_names if name.strip()}
    matched = {
        cid: name for cid, name in id_to_name.items() if name.strip().lower() in wanted
    }
    missing = wanted - {name.strip().lower() for name in matched.values()}
    if not matched:
        raise ValueError(
            f"None of keep_class_names={keep_class_names} exist in dataset names "
            f"{list(id_to_name.values())}"
        )
    if missing:
        print(f"[WARN] keep_class_names not present in dataset names: {sorted(missing)}")
    return matched


def _filtered_label_lines(label_path: Path, keep_ids: set[int]) -> List[str]:
    if not label_path.exists():
        return []
    kept: List[str] = []
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        try:
            cid = int(float(parts[0]))
        except ValueError:
            continue
        if cid in keep_ids:
            kept.append(line.strip())
    return kept


def select_flat_yolo_subset(
    source_dir: Path,
    output_dir: Path,
    keep_class_names: List[str],
    split_files: Optional[Mapping[str, Path]] = None,
    max_images_per_split: Optional[Mapping[str, int]] = None,
    seed: int = 42,
) -> Dict[str, int]:
    """Copy target-class images into `<output>/<split>/{images,labels}`.

    Returns per-split counts of written images. The output `data.yaml` preserves the
    source's full class list so original class IDs (and downstream taxonomy mapping)
    stay valid.
    """
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    id_to_name = _load_yolo_names(source_dir)
    if not id_to_name:
        raise FileNotFoundError(f"No YOLO names metadata found under {source_dir}")
    keep_names = _target_class_ids(id_to_name, keep_class_names)
    keep_ids = set(keep_names)

    if split_files:
        members = _collect_split_members(source_dir, split_files)
    else:
        members = _collect_dir_members(source_dir)

    if not members:
        raise FileNotFoundError(f"No YOLO image/label pairs found under {source_dir}")

    if output_dir.is_symlink():
        # A previous Kaggle pull may have left a symlink to the download cache here;
        # unlink it instead of deleting the cache contents.
        output_dir.unlink()
    elif output_dir.exists():
        shutil.rmtree(output_dir)

    counts: Dict[str, int] = {}
    rng = random.Random(seed)
    last_images_dir: Optional[Path] = None
    for split, image_paths in members.items():
        eligible: List[Tuple[Path, List[str]]] = []
        for image_path in image_paths:
            label_path = _resolve_label(image_path, image_path.parent)
            lines = _filtered_label_lines(label_path, keep_ids)
            if lines:
                eligible.append((image_path, lines))
            last_images_dir = image_path.parent
        if not eligible:
            counts[split] = 0
            continue

        cap = None
        if max_images_per_split:
            cap = max_images_per_split.get(split)
        if cap is not None and len(eligible) > cap:
            eligible = sorted(rng.sample(eligible, cap), key=lambda t: t[0].name)

        out_images = output_dir / split / "images"
        out_labels = output_dir / split / "labels"
        out_images.mkdir(parents=True, exist_ok=True)
        out_labels.mkdir(parents=True, exist_ok=True)
        for image_path, lines in eligible:
            shutil.copy2(image_path, out_images / image_path.name)
            (out_labels / f"{image_path.stem}.txt").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
        counts[split] = len(eligible)
        print(
            f"[SELECT] {split}: {len(eligible)}/{len(image_paths)} images "
            f"contain {sorted(keep_names.values())}"
        )

    names = {cid: id_to_name[cid] for cid in sorted(id_to_name)}
    dataset_yaml = {
        "path": output_dir.as_posix(),
        "train": "train/images",
        "val": ("val" if (output_dir / "val").exists() else "valid") + "/images",
        "names": names,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(dataset_yaml, f, sort_keys=False)

    print(f"[SELECT] Wrote subset {output_dir} | counts={counts}")
    return {split: cnt for split, cnt in counts.items() if cnt > 0}


def main() -> int:
    parser = argparse.ArgumentParser(description="Select target-class YOLO HBB subset.")
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--keep-classes",
        required=True,
        help="Comma-separated class names to keep (case-insensitive).",
    )
    parser.add_argument(
        "--split-file",
        action="append",
        default=[],
        metavar="SPLIT=FILE",
        help="Split membership list, e.g. train=YOLO_cfg/train.txt (repeatable).",
    )
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    split_files = {}
    for item in args.split_file:
        split, _, list_file = item.partition("=")
        if not split or not list_file:
            parser.error(f"Invalid --split-file '{item}', expected SPLIT=FILE")
        split_files[split] = args.source_dir / list_file

    select_flat_yolo_subset(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        keep_class_names=[c.strip() for c in args.keep_classes.split(",") if c.strip()],
        split_files=split_files or None,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
