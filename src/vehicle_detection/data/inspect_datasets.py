"""Inspect raw multi-source datasets: image counts, label format (OBB/HBB/Poly/DOTA/VEDAI), and class counts.

Also provides shared dataset-layout discovery helpers (`discover_dataset_images`,
`discover_image_label_pairs`) that consistently support:
- `{split}/images` + `{split}/labels` (Roboflow / nested Kaggle)
- `images/{split}` + `labels/{split}` (Ultralytics Platform `ul://` / YOLO standard)
- Flat `images/` + `labels/` or flat/sidecar directory layouts without sub-splits
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from vehicle_detection.data.map_datasets import (
    VEDAI_CLASS_ID_MAP,
    parse_dota_line,
    parse_fair1m_xml,
    parse_vedai_line,
)
from vehicle_detection.taxonomy import Taxonomy

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IGNORED_TXT_NAMES = {"readme.txt", "classes.txt", "requirements.txt", "notes.txt", "license.txt"}
SPLIT_NAMES = ("train", "val", "valid", "test")


@dataclass
class DatasetInspection:
    name: str
    root_dir: str
    mapping_profile: str
    image_count: int = 0
    label_file_count: int = 0
    total_instances: int = 0
    detected_format: str = "unknown"  # vedai_14col | yolo_obb_9col | yolo_hbb_5col | yolo_polygon | dota_poly | fair1m_xml | empty
    needs_hbb2obb: bool = False
    split_image_counts: Dict[str, int] = field(default_factory=dict)
    class_counts: Dict[str, int] = field(default_factory=dict)
    mapped_coarse_counts: Dict[str, int] = field(default_factory=dict)
    unmapped_classes: Dict[str, int] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


def _infer_split_name(path: Path, root: Path) -> str:
    """Infer split label ('train'/'val'/'test'/'all') from relative path segments."""
    try:
        rel_parts = [p.lower() for p in path.relative_to(root).parts[:-1]]
    except ValueError:
        rel_parts = [p.lower() for p in path.parts[:-1]]
    for part in rel_parts:
        if part == "train":
            return "train"
        if part in {"val", "valid", "validation"}:
            return "val"
        if part == "test":
            return "test"
    return "all"


def discover_dataset_images(dataset_dir: Path, *, filter_vedai_co: bool = True) -> List[Path]:
    """Discover all image files across `{split}/images`, `images/{split}`, nested, or flat layouts."""
    if not dataset_dir.exists():
        return []
    images = sorted(
        p for p in dataset_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if filter_vedai_co:
        has_vedai_co = any(p.name.endswith("_co.png") for p in images)
        if has_vedai_co:
            images = [p for p in images if not p.name.endswith("_ir.png")]
    return images


def _expected_label_path(img_path: Path, dataset_dir: Path) -> Optional[Path]:
    """Try standard YOLO mirrored paths (`images` -> `labels` or sidecar `.txt`)."""
    try:
        rel = img_path.relative_to(dataset_dir)
    except ValueError:
        rel = img_path
    parts = list(rel.parts)

    # Mirror the rightmost 'images' segment to 'labels':
    # - images/train/a.jpg -> labels/train/a.txt (Ultralytics ul://)
    # - train/images/a.jpg -> train/labels/a.txt (Roboflow)
    # - images/a.jpg       -> labels/a.txt       (flat)
    for idx in range(len(parts) - 2, -1, -1):
        if parts[idx].lower() == "images":
            lbl_parts = parts[:idx] + ["labels"] + parts[idx + 1 :]
            cand = dataset_dir.joinpath(*lbl_parts).with_suffix(".txt")
            if cand.is_file():
                return cand

    # Sidecar .txt next to the image (flat / xView style)
    sidecar = img_path.with_suffix(".txt")
    if sidecar.is_file():
        return sidecar

    return None


def discover_image_label_pairs(
    dataset_dir: Path,
    include_unlabeled: bool = True,
) -> List[Tuple[Path, Optional[Path]]]:
    """Pair each image in `dataset_dir` with its matching annotation `.txt` across all YOLO layouts."""
    images = discover_dataset_images(dataset_dir)
    if not images:
        return []

    txt_by_stem: Dict[str, List[Path]] = {}
    for txt in sorted(dataset_dir.rglob("*.txt")):
        if not txt.is_file() or txt.name.lower() in IGNORED_TXT_NAMES:
            continue
        txt_by_stem.setdefault(txt.stem, []).append(txt)

    pairs: List[Tuple[Path, Optional[Path]]] = []
    for img_path in images:
        lbl_path = _expected_label_path(img_path, dataset_dir)
        if lbl_path is None:
            stem = img_path.stem.replace("_co", "") if img_path.name.endswith("_co.png") else img_path.stem
            candidates = txt_by_stem.get(stem, [])
            if len(candidates) == 1:
                lbl_path = candidates[0]
            elif len(candidates) > 1:
                img_split = _infer_split_name(img_path, dataset_dir)
                lbl_path = candidates[0]
                for cand in candidates:
                    if (
                        cand.parent.parent == img_path.parent.parent
                        or _infer_split_name(cand, dataset_dir) == img_split
                    ):
                        lbl_path = cand
                        break

        if lbl_path is not None or include_unlabeled:
            pairs.append((img_path, lbl_path))

    return pairs


def _load_yolo_names(dataset_dir: Path) -> Dict[int, str]:
    candidates: List[Path] = []
    for pattern in ("data.yaml", "dataset.yaml", "data.yml", "dataset.yml", "*.yaml", "*.yml"):
        for path in sorted(dataset_dir.rglob(pattern)):
            if path.is_file() and path not in candidates:
                candidates.append(path)
    for candidate in candidates:
        try:
            with open(candidate, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
        except (OSError, yaml.YAMLError):
            continue
        raw_names = cfg.get("names", []) if isinstance(cfg, dict) else []
        if isinstance(raw_names, dict) and raw_names:
            return {int(k): str(v) for k, v in raw_names.items()}
        if isinstance(raw_names, list) and raw_names:
            return {idx: str(v) for idx, v in enumerate(raw_names)}

    # Fallback: classes.txt (one class name per line)
    for cls_txt in sorted(dataset_dir.rglob("classes.txt")):
        if cls_txt.is_file():
            names = [
                line.strip()
                for line in cls_txt.read_text(encoding="utf-8", errors="ignore").splitlines()
                if line.strip()
            ]
            if names:
                return {idx: name for idx, name in enumerate(names)}
    return {}


def _is_float(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


def _detect_line_format(line: str) -> str:
    parts = line.strip().split()
    if not parts:
        return "empty"
    if len(parts) >= 14 and all(_is_float(p) for p in parts[:14]):
        return "vedai_14col"
    # DOTA: 8 floats + non-float class name (+ optional difficulty)
    if len(parts) >= 9 and all(_is_float(p) for p in parts[:8]) and not _is_float(parts[8]):
        return "dota_poly"
    # YOLO variants start with integer class id followed by normalized floats
    if _is_float(parts[0]) and all(_is_float(p) for p in parts[1:]):
        if len(parts) == 5:
            return "yolo_hbb_5col"
        if len(parts) == 9:
            return "yolo_obb_9col"
        if len(parts) > 9 and (len(parts) - 1) % 2 == 0:
            return "yolo_polygon"
    return "unknown"


def inspect_single_dataset(
    name: str,
    dataset_dir: Path,
    mapping_profile: str,
    taxonomy: Optional[Taxonomy] = None,
) -> DatasetInspection:
    """Inspect a single raw dataset directory and summarize format + class distribution."""
    report = DatasetInspection(
        name=name,
        root_dir=str(dataset_dir),
        mapping_profile=mapping_profile,
    )
    if not dataset_dir.exists():
        report.detected_format = "missing"
        report.notes.append("Directory does not exist.")
        return report

    images = discover_dataset_images(dataset_dir)
    vedai_co = [p for p in images if p.name.endswith("_co.png")]
    report.image_count = len(images)
    split_counts: Counter[str] = Counter(_infer_split_name(p, dataset_dir) for p in images)
    report.split_image_counts = dict(sorted(split_counts.items()))

    txt_files = [
        p
        for p in dataset_dir.rglob("*.txt")
        if p.is_file() and p.name.lower() not in IGNORED_TXT_NAMES
    ]
    if vedai_co:
        # Exclude VEDAI split-fold index files (e.g. fold01.txt, annotation512.txt)
        txt_files = [p for p in txt_files if p.stem.isdigit()]
    report.label_file_count = len(txt_files)

    class_counts: Counter[str] = Counter()

    if not txt_files:
        xml_files = sorted(p for p in dataset_dir.rglob("*.xml") if p.is_file())
        if xml_files:
            report.label_file_count = len(xml_files)
            report.detected_format = "fair1m_xml"
            report.needs_hbb2obb = False
            for xml_path in xml_files:
                _, _, objs = parse_fair1m_xml(xml_path)
                for _, raw_name in objs:
                    class_counts[raw_name] += 1
        else:
            parquets = list(dataset_dir.rglob("*.parquet"))
            if parquets:
                report.detected_format = "hf_parquet"
                report.notes.append(
                    f"Found {len(parquets)} .parquet files (needs HF datasets export before mapping)."
                )
            else:
                report.detected_format = "empty"
                report.notes.append("No annotation .txt or .xml files found.")
            return report
    else:
        id_to_name = _load_yolo_names(dataset_dir)
        fmt_votes: Counter[str] = Counter()

        for txt_path in txt_files:
            try:
                lines = txt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            for line in lines:
                stripped = line.strip()
                if not stripped or stripped.startswith("imagesource:") or stripped.startswith("gsd:"):
                    continue
                fmt = _detect_line_format(stripped)
                if fmt == "empty":
                    continue
                fmt_votes[fmt] += 1
                parts = stripped.split()
                if fmt == "vedai_14col":
                    parsed = parse_vedai_line(stripped)
                    if parsed is not None:
                        class_counts[parsed[1]] += 1
                    else:
                        cls_id = int(float(parts[3]))
                        class_counts[VEDAI_CLASS_ID_MAP.get(cls_id, f"vedai_id_{cls_id}")] += 1
                elif fmt == "dota_poly":
                    parsed = parse_dota_line(stripped)
                    if parsed is not None:
                        class_counts[parsed[1]] += 1
                elif fmt in {"yolo_hbb_5col", "yolo_obb_9col", "yolo_polygon"}:
                    cid = int(float(parts[0]))
                    class_counts[id_to_name.get(cid, f"class_{cid}")] += 1

        if fmt_votes:
            dominant_fmt, _ = fmt_votes.most_common(1)[0]
            report.detected_format = dominant_fmt
            if len(fmt_votes) > 1:
                report.notes.append(f"Mixed label formats detected: {dict(fmt_votes)}")
        else:
            report.detected_format = "empty"

        report.needs_hbb2obb = report.detected_format == "yolo_hbb_5col"

    report.class_counts = dict(sorted(class_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    report.total_instances = sum(report.class_counts.values())

    if taxonomy is not None and mapping_profile in taxonomy.dataset_mappings:
        mapped_coarse: Counter[str] = Counter()
        unmapped: Dict[str, int] = {}
        for raw_cls, cnt in report.class_counts.items():
            res = taxonomy.map_dataset_label(mapping_profile, raw_cls)
            if res is None:
                unmapped[raw_cls] = cnt
            else:
                mapped_coarse[res[1]] += cnt
        report.mapped_coarse_counts = dict(sorted(mapped_coarse.items()))
        report.unmapped_classes = unmapped

    return report


def print_inspection_summary(reports: List[DatasetInspection]) -> None:
    """Print a clean human-readable inspection summary table."""
    print("\n" + "=" * 92)
    print("DATASET INSPECTION REPORT (Pre-Conversion & Pre-Merge Audit)")
    print("=" * 92)
    for r in reports:
        h2o_tag = "YES -> Run SAM hbb2obb" if r.needs_hbb2obb else "NO (Already OBB/Poly)"
        print(
            f"\n[{r.name}] format={r.detected_format} | images={r.image_count} "
            f"| label_files={r.label_file_count} | instances={r.total_instances} "
            f"| needs_hbb2obb={h2o_tag}"
        )
        if r.split_image_counts:
            print(f"  Splits: {r.split_image_counts}")
        if r.class_counts:
            print(f"  Raw classes ({len(r.class_counts)}): {r.class_counts}")
        if r.mapped_coarse_counts:
            print(f"  Mapped Coarse preview: {r.mapped_coarse_counts}")
        if r.unmapped_classes:
            print(f"  Dropped/Unmapped classes: {r.unmapped_classes}")
        for note in r.notes:
            print(f"  [NOTE] {note}")
    print("=" * 92 + "\n")


def inspect_from_config(
    datasets_config: Path,
    taxonomy_path: Path,
    raw_root_override: Optional[Path] = None,
    output_json: Optional[Path] = None,
    only_sources: Optional[List[str]] = None,
) -> List[DatasetInspection]:
    with open(datasets_config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    taxonomy = Taxonomy.from_yaml(taxonomy_path)
    raw_root = raw_root_override or Path(cfg["workspace"]["raw_root"])

    reports: List[DatasetInspection] = []
    for src in cfg.get("sources", []):
        if not src.get("enabled", True):
            continue
        name = str(src["name"])
        if only_sources and name not in only_sources:
            continue
        profile = str(src.get("mapping_profile", "military_generic"))
        reports.append(
            inspect_single_dataset(
                name=name,
                dataset_dir=raw_root / name,
                mapping_profile=profile,
                taxonomy=taxonomy,
            )
        )

    print_inspection_summary(reports)
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps([asdict(r) for r in reports], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[SAVED] Inspection report -> {output_json}")
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect raw datasets before HBB-to-OBB and merging.")
    parser.add_argument("--datasets-config", default="configs/datasets_camo.yaml", type=Path)
    parser.add_argument("--taxonomy", default="configs/taxonomy.yaml", type=Path)
    parser.add_argument("--raw-root", default=None, type=Path)
    parser.add_argument("--output-json", default=None, type=Path)
    parser.add_argument("--only", nargs="*", default=None, help="Inspect only specific source names.")
    args = parser.parse_args()

    inspect_from_config(
        datasets_config=args.datasets_config,
        taxonomy_path=args.taxonomy,
        raw_root_override=args.raw_root,
        output_json=args.output_json,
        only_sources=args.only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
