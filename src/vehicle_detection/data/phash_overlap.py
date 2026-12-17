"""Phase A pHash overlap audit: detect duplicates between new candidate datasets and v2 base.

Checks each candidate dataset against:
1. Legacy v2 military sources (`mv_detection_fecl`, `mil_det`) across all splits (train/val/test)
2. All 470 locked benchmark images in `test_v2_locked` (all classes & sources, e.g., UAV-OBB leakage check)
3. Intra-dataset duplicates and cross-candidate overlaps among the new candidate datasets
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

from vehicle_detection.data.assemble_obb_dataset import compute_phash_bits
from vehicle_detection.data.inspect_datasets import discover_dataset_images

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
DEFAULT_V2_MILITARY_PREFIXES = ("mv_detection_fecl", "mil_det")
KNOWN_V2_SOURCE_PREFIXES = (
    "vedai_512",
    "fair1m",
    "aerial_vehicle_obb",
    "mv_detection_fecl",
    "mil_det",
    "kiit_mita",
    "xview_construction",
)


@dataclass
class HashedImage:
    rel_path: str
    source: str
    split: str
    packed_hash: np.ndarray  # shape (8,), dtype uint8


def _infer_v2_source_prefix(filename: str) -> str:
    lower = filename.lower()
    for prefix in KNOWN_V2_SOURCE_PREFIXES:
        if lower.startswith(f"{prefix}_"):
            return prefix
    parts = filename.split("_")
    return parts[0] if parts else "unknown"


def _hash_image_path(img_path: Path) -> Optional[np.ndarray]:
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    bits = compute_phash_bits(img)
    return np.packbits(bits.astype(np.uint8))


def _collect_v2_references(
    v2_processed_root: Path,
    military_prefixes: Sequence[str] = DEFAULT_V2_MILITARY_PREFIXES,
) -> Tuple[List[HashedImage], List[HashedImage]]:
    """Hash v2 military images (all splits) and all `test_v2_locked` images."""
    v2_processed_root = Path(v2_processed_root)
    if not (v2_processed_root / "images").is_dir():
        raise FileNotFoundError(
            f"Expected v2 processed dataset with 'images/' under: {v2_processed_root}"
        )

    norm_prefixes = tuple(p.lower() for p in military_prefixes)
    military_refs: List[HashedImage] = []
    locked_test_refs: List[HashedImage] = []

    for split in ("train", "val", "test"):
        split_dir = v2_processed_root / "images" / split
        if not split_dir.is_dir():
            continue
        for img_path in discover_dataset_images(split_dir, filter_vedai_co=False):
            src = _infer_v2_source_prefix(img_path.name)
            is_mil = any(img_path.name.lower().startswith(f"{pref}_") for pref in norm_prefixes)
            is_test = split == "test"
            if not is_mil and not is_test:
                continue
            packed = _hash_image_path(img_path)
            if packed is None:
                continue
            rel = img_path.relative_to(v2_processed_root).as_posix()
            item = HashedImage(rel_path=rel, source=src, split=split, packed_hash=packed)
            if is_mil:
                military_refs.append(item)
            if is_test:
                locked_test_refs.append(item)

    return military_refs, locked_test_refs


def _collect_candidate_hashes(
    source_name: str,
    dataset_dir: Path,
) -> Tuple[List[HashedImage], int]:
    """Hash all images in a raw candidate dataset (supports `{split}/images`, `images/{split}`, flat)."""
    images = discover_dataset_images(dataset_dir)
    hashed: List[HashedImage] = []
    unreadable = 0
    for img_path in images:
        packed = _hash_image_path(img_path)
        if packed is None:
            unreadable += 1
            continue
        rel = img_path.relative_to(dataset_dir).as_posix()
        hashed.append(HashedImage(rel_path=rel, source=source_name, split="raw", packed_hash=packed))
    return hashed, unreadable


def _nearest_matches(
    query_items: Sequence[HashedImage],
    ref_items: Sequence[HashedImage],
    max_distance: int,
    chunk_size: int = 512,
) -> List[Tuple[int, int, int]]:
    """Return `(query_idx, best_ref_idx, min_hamming_dist)` for queries with `dist <= max_distance`."""
    if not query_items or not ref_items:
        return []
    q_mat = np.stack([item.packed_hash for item in query_items], axis=0)
    r_mat = np.stack([item.packed_hash for item in ref_items], axis=0)

    matches: List[Tuple[int, int, int]] = []
    for start in range(0, len(query_items), chunk_size):
        q_chunk = q_mat[start : start + chunk_size]
        xor = np.bitwise_xor(q_chunk[:, None, :], r_mat[None, :, :])
        dists = _POPCOUNT_LUT[xor].sum(axis=2)  # shape (chunk, len(ref_items))
        best_ref_indices = np.argmin(dists, axis=1)
        best_dists = dists[np.arange(len(q_chunk)), best_ref_indices]
        for offset, (ref_idx, dist) in enumerate(zip(best_ref_indices, best_dists)):
            if int(dist) <= max_distance:
                matches.append((start + offset, int(ref_idx), int(dist)))
    return matches


def _count_intra_duplicates(
    items: Sequence[HashedImage],
    max_distance: int,
    chunk_size: int = 512,
) -> int:
    """Count near-duplicate images within a single dataset (matches greedy arrival order)."""
    if len(items) < 2:
        return 0
    mat = np.stack([item.packed_hash for item in items], axis=0)
    dup_count = 0
    # Mark index i as duplicate if any earlier index j < i has Hamming <= max_distance
    for start in range(1, len(items), chunk_size):
        end = min(len(items), start + chunk_size)
        q_chunk = mat[start:end]
        # Compare against all items up to `end`, masking out j >= i
        ref_slice = mat[:end]
        xor = np.bitwise_xor(q_chunk[:, None, :], ref_slice[None, :, :])
        dists = _POPCOUNT_LUT[xor].sum(axis=2)
        for local_idx in range(end - start):
            global_idx = start + local_idx
            if int(np.min(dists[local_idx, :global_idx])) <= max_distance:
                dup_count += 1
    return dup_count


def _summarize_match_group(
    query_items: Sequence[HashedImage],
    ref_items: Sequence[HashedImage],
    matches: Sequence[Tuple[int, int, int]],
    sample_limit: int = 20,
) -> Dict[str, Any]:
    by_source: Counter[str] = Counter()
    by_split: Counter[str] = Counter()
    dist_hist: Counter[str] = Counter()
    samples: List[Dict[str, Any]] = []

    sorted_matches = sorted(matches, key=lambda t: (t[2], query_items[t[0]].rel_path))
    for q_idx, r_idx, dist in sorted_matches:
        q_item = query_items[q_idx]
        r_item = ref_items[r_idx]
        by_source[r_item.source] += 1
        by_split[r_item.split] += 1
        dist_hist[str(dist)] += 1
        if len(samples) < sample_limit:
            samples.append(
                {
                    "candidate_image": q_item.rel_path,
                    "reference_image": r_item.rel_path,
                    "reference_source": r_item.source,
                    "reference_split": r_item.split,
                    "hamming_distance": dist,
                }
            )

    total = len(query_items)
    count = len(matches)
    return {
        "count": count,
        "pct": round((100.0 * count / total) if total else 0.0, 2),
        "by_source": dict(sorted(by_source.items())),
        "by_split": dict(sorted(by_split.items())),
        "distance_histogram": dict(sorted(dist_hist.items(), key=lambda kv: int(kv[0]))),
        "sample_matches": samples,
    }


def compute_phash_overlap_report(
    v2_processed_root: Path,
    candidate_dirs: Dict[str, Path],
    max_distance: int = 4,
    military_prefixes: Sequence[str] = DEFAULT_V2_MILITARY_PREFIXES,
    expected_v2_test_images: Optional[int] = 470,
    output_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute pHash overlap of candidate datasets vs v2 military (`mv_detection_fecl`, `mil_det`)
    and the full `test_v2_locked` split (all classes/sources).
    """
    military_refs, locked_test_refs = _collect_v2_references(
        v2_processed_root=v2_processed_root,
        military_prefixes=military_prefixes,
    )

    warnings: List[str] = []
    if expected_v2_test_images is not None and len(locked_test_refs) != expected_v2_test_images:
        warnings.append(
            f"Expected {expected_v2_test_images} test_v2_locked images, found {len(locked_test_refs)}."
        )

    ref_summary = {
        "v2_processed_root": str(v2_processed_root),
        "v2_military_prefixes": list(military_prefixes),
        "v2_military_total": len(military_refs),
        "v2_military_by_source": dict(sorted(Counter(r.source for r in military_refs).items())),
        "v2_military_by_split": dict(sorted(Counter(r.split for r in military_refs).items())),
        "test_v2_locked_total": len(locked_test_refs),
        "test_v2_locked_by_source": dict(sorted(Counter(r.source for r in locked_test_refs).items())),
    }

    candidate_hashes: Dict[str, List[HashedImage]] = {}
    dataset_reports: Dict[str, Dict[str, Any]] = {}

    for name, cdir in candidate_dirs.items():
        if not cdir.exists():
            dataset_reports[name] = {
                "root_dir": str(cdir),
                "status": "missing",
                "total_images": 0,
            }
            candidate_hashes[name] = []
            continue

        items, unreadable = _collect_candidate_hashes(name, cdir)
        candidate_hashes[name] = items

        mil_matches = _nearest_matches(items, military_refs, max_distance=max_distance)
        lock_matches = _nearest_matches(items, locked_test_refs, max_distance=max_distance)
        any_v2_q_indices = {m[0] for m in mil_matches} | {m[0] for m in lock_matches}
        intra_dups = _count_intra_duplicates(items, max_distance=max_distance)

        total = len(items)
        dataset_reports[name] = {
            "root_dir": str(cdir),
            "status": "ok",
            "total_images": total,
            "unreadable_images": unreadable,
            "intra_dataset_duplicates": intra_dups,
            "overlap_v2_military": _summarize_match_group(items, military_refs, mil_matches),
            "overlap_test_v2_locked": _summarize_match_group(items, locked_test_refs, lock_matches),
            "overlap_any_v2_ref_count": len(any_v2_q_indices),
            "overlap_any_v2_ref_pct": round((100.0 * len(any_v2_q_indices) / total) if total else 0.0, 2),
        }

    # Cross-overlap matrix among candidate datasets themselves
    cross_overlaps: List[Dict[str, Any]] = []
    names = list(candidate_dirs.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_name, b_name = names[i], names[j]
            a_items, b_items = candidate_hashes.get(a_name, []), candidate_hashes.get(b_name, [])
            if not a_items or not b_items:
                continue
            ab_matches = _nearest_matches(a_items, b_items, max_distance=max_distance)
            if ab_matches:
                cross_overlaps.append(
                    {
                        "source_a": a_name,
                        "source_b": b_name,
                        "a_matched_in_b": len(ab_matches),
                        "a_matched_pct": round(100.0 * len(ab_matches) / len(a_items), 2),
                    }
                )

    report: Dict[str, Any] = {
        "phash_max_distance": max_distance,
        "references": ref_summary,
        "datasets": dataset_reports,
        "cross_candidate_overlaps": cross_overlaps,
        "warnings": warnings,
    }

    _print_overlap_summary(report)
    if output_json is not None:
        output_json = Path(output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[SAVED] pHash overlap report -> {output_json}")

    return report


def _print_overlap_summary(report: Dict[str, Any]) -> None:
    refs = report["references"]
    print("\n" + "=" * 96)
    print(f"PHASE A pHash OVERLAP REPORT (Hamming <= {report['phash_max_distance']})")
    print("=" * 96)
    print(
        f"References: v2_military={refs['v2_military_total']} {refs['v2_military_by_source']} "
        f"| test_v2_locked={refs['test_v2_locked_total']} {refs['test_v2_locked_by_source']}"
    )
    for w in report.get("warnings", []):
        print(f"  [WARN] {w}")
    print("-" * 96)
    print(
        f"{'Dataset':<26s} {'Imgs':>6s} {'IntraDup':>8s} "
        f"{'vs v2_mil':>14s} {'vs test_v2_locked':>20s}"
    )
    for name, info in report["datasets"].items():
        if info.get("status") != "ok":
            print(f"{name:<26s} {'MISSING':>6s}")
            continue
        mil = info["overlap_v2_military"]
        lck = info["overlap_test_v2_locked"]
        mil_str = f"{mil['count']} ({mil['pct']:.1f}%)"
        lck_str = f"{lck['count']} ({lck['pct']:.1f}%)"
        print(
            f"{name:<26s} {info['total_images']:>6d} {info['intra_dataset_duplicates']:>8d} "
            f"{mil_str:>14s} {lck_str:>20s}"
        )
    if report["cross_candidate_overlaps"]:
        print("\nCross-candidate overlaps:")
        for row in report["cross_candidate_overlaps"]:
            print(
                f"  - {row['source_a']} <-> {row['source_b']}: "
                f"{row['a_matched_in_b']} images ({row['a_matched_pct']:.1f}%)"
            )
    print("=" * 96 + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compute Phase A pHash overlap against v2 military sources and test_v2_locked."
    )
    parser.add_argument("--datasets-config", default="configs/datasets_camo.yaml", type=Path)
    parser.add_argument("--v2-processed-root", required=True, type=Path)
    parser.add_argument("--raw-root", default=None, type=Path)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--max-distance", type=int, default=None)
    parser.add_argument("--expected-v2-test-images", type=int, default=None)
    parser.add_argument("--output-json", required=True, type=Path)
    args = parser.parse_args()

    with open(args.datasets_config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_root = args.raw_root or Path(cfg["workspace"]["raw_root"])
    phase_a = cfg.get("phase_a", {})
    ro = cfg.get("read_only_sources", {})
    only = args.only or phase_a.get("candidate_sources")
    max_dist = (
        args.max_distance
        if args.max_distance is not None
        else int(phase_a.get("phash_max_distance", 4))
    )
    expected_test = (
        args.expected_v2_test_images
        if args.expected_v2_test_images is not None
        else ro.get("expected_v2_test_images", 470)
    )
    mil_prefixes = ro.get("v2_military_prefixes", list(DEFAULT_V2_MILITARY_PREFIXES))

    candidate_dirs: Dict[str, Path] = {}
    for src in cfg.get("sources", []):
        if not src.get("enabled", True):
            continue
        name = str(src["name"])
        if only and name not in only:
            continue
        candidate_dirs[name] = raw_root / name

    compute_phash_overlap_report(
        v2_processed_root=args.v2_processed_root,
        candidate_dirs=candidate_dirs,
        max_distance=max_dist,
        military_prefixes=mil_prefixes,
        expected_v2_test_images=expected_test,
        output_json=args.output_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
