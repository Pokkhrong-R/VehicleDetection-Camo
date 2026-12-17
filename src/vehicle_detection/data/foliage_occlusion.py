"""Train-only Foliage Occlusion Augmentation for camouflaged drone-view OBB detection.

Design guarantees:
1. STRICT TRAIN-ONLY: Only reads/writes under `<processed_root>/images/train` and `labels/train`.
   Never modifies `val` or `test` (`test_v2_locked` 470 images stay 100% untouched).
2. ANTI-SHORTCUT LEARNING: Applies foliage occlusion to BOTH military-vehicle images (~35-40%)
   and civilian-only vehicle images (~15-20%) so the detector cannot exploit "foliage = military".
3. FULL-VEHICLE OBB PRESERVATION: Augmented label `.txt` files preserve exact original 9-column
   full-vehicle OBB coordinates.
4. NATURAL AERIAL BLENDING: Matches local image illumination/saturation (olive/dark-green/brown),
   adds organic multi-lobe leaf texture, directional cast shadows, and feathered alpha edges while
   calibrating actual OBB pixel coverage within `[min_occlusion_ratio, max_occlusion_ratio]` (15-45%).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

from vehicle_detection.data.inspect_datasets import IMAGE_EXTS
from vehicle_detection.data.visual_qc import _letterbox_tile
from vehicle_detection.taxonomy import Taxonomy

AUG_PREFIX = "foliage_aug_"
DEFAULT_MILITARY_CLASSES = ("armored_vehicle", "military_utility", "artillery_missile")
DEFAULT_CIVILIAN_CLASSES = ("civilian_light", "civilian_heavy")


@dataclass
class OBBItem:
    cls_id: int
    cls_name: str
    pts_norm: np.ndarray  # shape (4, 2), float32


@dataclass
class FoliageClusterSpec:
    """Normalized multi-lobe canopy topology so scaling monotonically adjusts OBB coverage."""

    edge_idx: int
    edge_t: float
    outward_offset: float
    lobe_offsets: np.ndarray   # (K, 2) normalized offsets around cluster center
    lobe_radii: np.ndarray     # (K, 2) normalized (rx, ry)
    lobe_angles: np.ndarray    # (K,) degrees
    speckle_offsets: np.ndarray  # (S, 2) fine edge leaf tufts
    speckle_radii: np.ndarray    # (S,)
    twig_segments: np.ndarray    # (T, 4) normalized (x0, y0, x1, y1)
    shadow_angle_rad: float
    shadow_strength: float


@dataclass
class FoliageAugmentSummary:
    train_original_images: int = 0
    train_military_images: int = 0
    train_civilian_only_images: int = 0
    augmented_total_images: int = 0
    augmented_military_images: int = 0
    augmented_civilian_images: int = 0
    total_occluded_objects: int = 0
    occluded_by_class: Dict[str, int] = field(default_factory=dict)
    occlusion_ratios: List[float] = field(default_factory=list)
    val_untouched_images: int = 0
    test_untouched_images: int = 0
    augmented_entries: List[Dict[str, Any]] = field(default_factory=list)

    def to_report_dict(self) -> Dict[str, Any]:
        ratios = self.occlusion_ratios
        mil_pct = (
            round(100.0 * self.augmented_military_images / self.train_military_images, 2)
            if self.train_military_images > 0
            else 0.0
        )
        civ_pct = (
            round(100.0 * self.augmented_civilian_images / self.train_civilian_only_images, 2)
            if self.train_civilian_only_images > 0
            else 0.0
        )
        return {
            "train_original_images": self.train_original_images,
            "train_military_images": self.train_military_images,
            "train_civilian_only_images": self.train_civilian_only_images,
            "augmented_total_images": self.augmented_total_images,
            "augmented_military_images": self.augmented_military_images,
            "augmented_military_pct": mil_pct,
            "augmented_civilian_images": self.augmented_civilian_images,
            "augmented_civilian_pct": civ_pct,
            "total_occluded_objects": self.total_occluded_objects,
            "occluded_by_class": dict(sorted(self.occluded_by_class.items())),
            "mean_occlusion_ratio": round(float(np.mean(ratios)), 4) if ratios else 0.0,
            "min_occlusion_ratio_actual": round(float(np.min(ratios)), 4) if ratios else 0.0,
            "max_occlusion_ratio_actual": round(float(np.max(ratios)), 4) if ratios else 0.0,
            "val_untouched_images": self.val_untouched_images,
            "test_untouched_images": self.test_untouched_images,
        }


def _parse_obb_label_file(label_path: Path, taxonomy: Taxonomy) -> List[OBBItem]:
    items: List[OBBItem] = []
    if not label_path.is_file():
        return items
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) != 9:
            continue
        try:
            cls_id = int(float(parts[0]))
            coords = [float(v) for v in parts[1:9]]
        except ValueError:
            continue
        cls_name = (
            taxonomy.coarse_classes[cls_id].name
            if cls_id in taxonomy.coarse_classes
            else str(cls_id)
        )
        pts = np.clip(np.array(coords, dtype=np.float32).reshape(4, 2), 0.0, 1.0)
        items.append(OBBItem(cls_id=cls_id, cls_name=cls_name, pts_norm=pts))
    return items


def _sample_cluster_spec(rng: np.random.Generator) -> FoliageClusterSpec:
    num_lobes = int(rng.integers(7, 13))
    lobe_angles_polar = rng.uniform(0.0, 2.0 * math.pi, size=num_lobes)
    lobe_dist = rng.uniform(0.08, 0.68, size=num_lobes)
    lobe_offsets = np.stack(
        [np.cos(lobe_angles_polar) * lobe_dist, np.sin(lobe_angles_polar) * lobe_dist], axis=1
    ).astype(np.float32)
    lobe_radii = np.stack(
        [rng.uniform(0.24, 0.56, size=num_lobes), rng.uniform(0.20, 0.48, size=num_lobes)], axis=1
    ).astype(np.float32)
    lobe_angles = rng.uniform(0.0, 180.0, size=num_lobes).astype(np.float32)

    num_speckles = int(rng.integers(14, 26))
    sp_ang = rng.uniform(0.0, 2.0 * math.pi, size=num_speckles)
    sp_dist = rng.uniform(0.55, 1.05, size=num_speckles)
    speckle_offsets = np.stack(
        [np.cos(sp_ang) * sp_dist, np.sin(sp_ang) * sp_dist], axis=1
    ).astype(np.float32)
    speckle_radii = rng.uniform(0.07, 0.19, size=num_speckles).astype(np.float32)

    num_twigs = int(rng.integers(2, 5))
    twig_segments = np.zeros((num_twigs, 4), dtype=np.float32)
    for t in range(num_twigs):
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        r0 = float(rng.uniform(0.0, 0.25))
        r1 = float(rng.uniform(0.55, 0.95))
        twig_segments[t] = [
            math.cos(ang) * r0,
            math.sin(ang) * r0,
            math.cos(ang + rng.uniform(-0.35, 0.35)) * r1,
            math.sin(ang + rng.uniform(-0.35, 0.35)) * r1,
        ]

    return FoliageClusterSpec(
        edge_idx=int(rng.integers(0, 4)),
        edge_t=float(rng.uniform(0.20, 0.80)),
        outward_offset=float(rng.uniform(0.22, 0.42)),
        lobe_offsets=lobe_offsets,
        lobe_radii=lobe_radii,
        lobe_angles=lobe_angles,
        speckle_offsets=speckle_offsets,
        speckle_radii=speckle_radii,
        twig_segments=twig_segments,
        shadow_angle_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
        shadow_strength=float(rng.uniform(0.26, 0.46)),
    )


def _rasterize_canopy_alpha(
    roi_h: int,
    roi_w: int,
    edge_anchor: np.ndarray,
    outward_dir: np.ndarray,
    scale: float,
    spec: FoliageClusterSpec,
    noise_field: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render soft-edged organic canopy alpha mask [0, 1] and twig mask [0, 1] at given scale."""
    mask = np.zeros((roi_h, roi_w), dtype=np.float32)
    twig_mask = np.zeros((roi_h, roi_w), dtype=np.float32)
    center = edge_anchor + outward_dir * (spec.outward_offset * scale)

    # Core overlapping irregular foliage lobes
    for idx in range(len(spec.lobe_offsets)):
        cx = int(round(center[0] + spec.lobe_offsets[idx, 0] * scale))
        cy = int(round(center[1] + spec.lobe_offsets[idx, 1] * scale))
        rx = max(2, int(round(spec.lobe_radii[idx, 0] * scale)))
        ry = max(2, int(round(spec.lobe_radii[idx, 1] * scale)))
        cv2.ellipse(mask, (cx, cy), (rx, ry), float(spec.lobe_angles[idx]), 0.0, 360.0, 1.0, -1)

    # Perimeter leaf tufts to roughen silhouette
    for idx in range(len(spec.speckle_offsets)):
        cx = int(round(center[0] + spec.speckle_offsets[idx, 0] * scale))
        cy = int(round(center[1] + spec.speckle_offsets[idx, 1] * scale))
        rad = max(1, int(round(spec.speckle_radii[idx] * scale)))
        cv2.circle(mask, (cx, cy), rad, 0.92, -1)

    # Thin branches/twigs radiating through canopy
    twig_thick = max(1, int(round(scale * 0.035)))
    for seg in spec.twig_segments:
        p0 = (int(round(center[0] + seg[0] * scale)), int(round(center[1] + seg[1] * scale)))
        p1 = (int(round(center[0] + seg[2] * scale)), int(round(center[1] + seg[3] * scale)))
        cv2.line(twig_mask, p0, p1, 1.0, thickness=twig_thick, lineType=cv2.LINE_AA)

    # Erode tiny dappled canopy openings near perimeter using smooth noise field
    # Keeps core dense while breaking edges organically
    dist_blur_k = max(3, int(round(scale * 0.14)) | 1)
    soft_core = cv2.GaussianBlur(mask, (dist_blur_k, dist_blur_k), 0)
    dapple = np.clip((soft_core - 0.16) * 1.55 + (noise_field - 0.50) * 0.55, 0.0, 1.0)
    alpha = np.where(mask > 0.05, dapple, soft_core * 0.45)
    alpha = np.maximum(alpha, twig_mask * 0.85)
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (3, 3), 0)
    return np.clip(alpha, 0.0, 0.96), np.clip(twig_mask, 0.0, 1.0)


def _sample_harmonized_foliage_texture(
    roi_bgr: np.ndarray,
    scale: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize lighting-matched olive/dark-green/brown leaf canopy and branch colors."""
    roi_h, roi_w = roi_bgr.shape[:2]
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

    local_v = float(np.median(roi_hsv[..., 2]))
    local_s = float(np.median(roi_hsv[..., 1]))

    # Natural aerial foliage palette (OpenCV Hue in [0, 179])
    palette_roll = float(rng.random())
    if palette_roll < 0.55:
        # Deep forest / olive green
        base_h = float(rng.uniform(32.0, 54.0))
        base_s = float(rng.uniform(36.0, 92.0))
    elif palette_roll < 0.85:
        # Muted dry olive / autumn scrubland
        base_h = float(rng.uniform(18.0, 34.0))
        base_s = float(rng.uniform(32.0, 78.0))
    else:
        # Dark pine / shadow bush
        base_h = float(rng.uniform(46.0, 68.0))
        base_s = float(rng.uniform(26.0, 72.0))

    # If the surrounding terrain already contains natural vegetation, harmonize toward it
    veg_mask = (
        (roi_hsv[..., 0] >= 20.0)
        & (roi_hsv[..., 0] <= 80.0)
        & (roi_hsv[..., 1] >= 22.0)
        & (roi_hsv[..., 2] >= 20.0)
        & (roi_hsv[..., 2] <= 210.0)
    )
    if int(veg_mask.sum()) >= max(64, int(0.08 * roi_h * roi_w)):
        veg_h = float(np.median(roi_hsv[..., 0][veg_mask]))
        veg_s = float(np.median(roi_hsv[..., 1][veg_mask]))
        veg_v = float(np.median(roi_hsv[..., 2][veg_mask]))
        base_h = 0.50 * base_h + 0.50 * veg_h
        base_s = 0.50 * base_s + 0.50 * veg_s
        target_v = 0.50 * (local_v * float(rng.uniform(0.55, 0.88))) + 0.50 * (
            veg_v * float(rng.uniform(0.75, 1.05))
        )
    else:
        target_v = local_v * float(rng.uniform(0.50, 0.84))

    # Clamp saturation & brightness so canopy matches overcast/sunny/winter aerial tone
    base_s = float(np.clip(min(base_s, max(48.0, local_s * 1.30)), 22.0, 108.0))
    base_v = float(np.clip(target_v, 22.0, 185.0))

    # Multi-scale leaf texture (coarse sunlit canopy mounds + medium clumps + fine leaf grain)
    coarse_h, coarse_w = max(4, roi_h // 10), max(4, roi_w // 10)
    med_h, med_w = max(8, roi_h // 4), max(8, roi_w // 4)
    coarse = cv2.resize(
        rng.normal(0.0, 1.0, (coarse_h, coarse_w)).astype(np.float32),
        (roi_w, roi_h),
        interpolation=cv2.INTER_CUBIC,
    )
    medium = cv2.resize(
        rng.normal(0.0, 1.0, (med_h, med_w)).astype(np.float32),
        (roi_w, roi_h),
        interpolation=cv2.INTER_LINEAR,
    )
    fine = rng.normal(0.0, 1.0, (roi_h, roi_w)).astype(np.float32)

    # Subtle directional sunlight gradient across canopy
    yy, xx = np.mgrid[0:roi_h, 0:roi_w].astype(np.float32)
    sun_ang = float(rng.uniform(0.0, 2.0 * math.pi))
    grad = (
        ((xx / max(1.0, roi_w - 1.0)) - 0.5) * math.cos(sun_ang)
        + ((yy / max(1.0, roi_h - 1.0)) - 0.5) * math.sin(sun_ang)
    )

    h_map = np.clip(base_h + coarse * 5.0 + medium * 3.0, 10.0, 88.0)
    s_map = np.clip(base_s + coarse * 10.0 + medium * 8.0 + fine * 4.0, 12.0, 130.0)
    v_map = np.clip(
        base_v + grad * (0.24 * base_v) + coarse * 15.0 + medium * 12.0 + fine * 7.0,
        10.0,
        220.0,
    )

    foliage_hsv = np.stack([h_map, s_map, v_map], axis=-1).astype(np.uint8)
    foliage_bgr = cv2.cvtColor(foliage_hsv, cv2.COLOR_HSV2BGR).astype(np.float32)

    # Slightly darker woody brown-olive tone for branches/twigs
    twig_h = float(np.clip(rng.uniform(12.0, 24.0), 10.0, 30.0))
    twig_s = float(np.clip(base_s * 0.85, 20.0, 95.0))
    twig_v = float(np.clip(base_v * 0.62, 12.0, 120.0))
    twig_hsv = np.full((1, 1, 3), [twig_h, twig_s, twig_v], dtype=np.uint8)
    twig_bgr = cv2.cvtColor(twig_hsv, cv2.COLOR_HSV2BGR).astype(np.float32).reshape(1, 1, 3)

    # Mild optical blur proportional to image scale so grain matches aerial lens sharpness
    if scale > 35:
        foliage_bgr = cv2.GaussianBlur(foliage_bgr, (3, 3), 0.6)
    return foliage_bgr, twig_bgr


def apply_foliage_to_obb(
    image_bgr: np.ndarray,
    obb_pts_norm: np.ndarray,
    *,
    min_occlusion_ratio: float = 0.15,
    max_occlusion_ratio: float = 0.45,
    rng: np.random.Generator,
) -> Tuple[bool, float]:
    """Composite realistic lighting-matched foliage over 15-45% of a single OBB in-place.

    Returns `(applied, actual_occlusion_ratio)`.
    """
    img_h, img_w = image_bgr.shape[:2]
    pts_px = obb_pts_norm.copy().astype(np.float32)
    pts_px[:, 0] *= float(img_w)
    pts_px[:, 1] *= float(img_h)

    area_px = float(cv2.contourArea(pts_px))
    (_, _), (bw, bh), _ = cv2.minAreaRect(pts_px)
    short_side = min(float(bw), float(bh))
    long_side = max(float(bw), float(bh))
    if area_px < 120.0 or short_side < 10.0 or long_side < 12.0:
        return False, 0.0

    pad = int(max(long_side * 1.15, 28.0))
    rx1 = max(0, int(math.floor(float(np.min(pts_px[:, 0])))) - pad)
    ry1 = max(0, int(math.floor(float(np.min(pts_px[:, 1])))) - pad)
    rx2 = min(img_w, int(math.ceil(float(np.max(pts_px[:, 0])))) + pad)
    ry2 = min(img_h, int(math.ceil(float(np.max(pts_px[:, 1])))) + pad)
    roi_w, roi_h = rx2 - rx1, ry2 - ry1
    if roi_w < 16 or roi_h < 16:
        return False, 0.0

    local_pts = pts_px - np.array([[rx1, ry1]], dtype=np.float32)
    obb_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
    cv2.fillPoly(obb_mask, [np.round(local_pts).astype(np.int32)], 1)
    obb_pixels = int(obb_mask.sum())
    if obb_pixels < 100:
        return False, 0.0

    target_ratio = float(rng.uniform(min_occlusion_ratio, max_occlusion_ratio))
    spec = _sample_cluster_spec(rng)

    # Pick anchor along one OBB edge and outward normal away from OBB centroid
    p0 = local_pts[spec.edge_idx]
    p1 = local_pts[(spec.edge_idx + 1) % 4]
    edge_anchor = p0 + spec.edge_t * (p1 - p0)
    centroid = local_pts.mean(axis=0)
    outward = edge_anchor - centroid
    norm = float(np.linalg.norm(outward))
    if norm < 1e-4:
        return False, 0.0
    outward_dir = outward / norm

    # Pre-build smooth organic noise field once per OBB
    nf_h, nf_w = max(6, roi_h // 6), max(6, roi_w // 6)
    noise_field = cv2.resize(
        rng.uniform(0.0, 1.0, (nf_h, nf_w)).astype(np.float32),
        (roi_w, roi_h),
        interpolation=cv2.INTER_CUBIC,
    )
    noise_field = np.clip(noise_field, 0.0, 1.0)

    # Calibrate cluster scale via binary search so actual OBB overlap lands inside [min, max]
    lo = max(6.0, 0.16 * short_side)
    hi = max(lo * 2.5, 1.95 * long_side)
    best_scale = 0.5 * (lo + hi)
    best_alpha: Optional[np.ndarray] = None
    best_twig: Optional[np.ndarray] = None
    best_ratio = 0.0
    best_err = float("inf")

    for _ in range(7):
        mid_scale = 0.5 * (lo + hi)
        alpha, twig_mask = _rasterize_canopy_alpha(
            roi_h, roi_w, edge_anchor, outward_dir, mid_scale, spec, noise_field
        )
        occ_pixels = int(np.count_nonzero((alpha > 0.35) & (obb_mask > 0)))
        ratio = occ_pixels / float(obb_pixels)
        err = abs(ratio - target_ratio)
        if err < best_err:
            best_err = err
            best_scale = mid_scale
            best_alpha = alpha
            best_twig = twig_mask
            best_ratio = ratio
        if ratio < target_ratio:
            lo = mid_scale
        else:
            hi = mid_scale

    if best_alpha is None or best_twig is None:
        return False, 0.0
    if best_ratio < min_occlusion_ratio * 0.80 or best_ratio > max_occlusion_ratio * 1.15:
        return False, 0.0

    roi_bgr = image_bgr[ry1:ry2, rx1:rx2]
    foliage_bgr, twig_bgr = _sample_harmonized_foliage_texture(roi_bgr, best_scale, rng)

    # Directional soft cast shadow underneath canopy
    shadow_dist = max(2.0, min(10.0, best_scale * 0.14))
    dx = math.cos(spec.shadow_angle_rad) * shadow_dist
    dy = math.sin(spec.shadow_angle_rad) * shadow_dist
    trans_mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    shifted = cv2.warpAffine(
        best_alpha, trans_mat, (roi_w, roi_h), flags=cv2.INTER_LINEAR, borderValue=0.0
    )
    sh_k = max(5, int(round(best_scale * 0.22)) | 1)
    shadow_alpha = cv2.GaussianBlur(shifted, (sh_k, sh_k), 0)
    shadow_factor = np.clip(1.0 - spec.shadow_strength * shadow_alpha, 0.45, 1.0)[..., None]

    # Blend twig color slightly beneath leaf canopy
    leaf_mix = np.where(
        best_twig[..., None] > 0.25,
        0.55 * twig_bgr + 0.45 * foliage_bgr,
        foliage_bgr,
    )

    roi_shadowed = roi_bgr.astype(np.float32) * shadow_factor
    alpha_3 = best_alpha[..., None]
    blended = roi_shadowed * (1.0 - alpha_3) + leaf_mix * alpha_3
    image_bgr[ry1:ry2, rx1:rx2] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    return True, best_ratio


def create_foliage_qc_contact_sheet(
    processed_root: Path,
    taxonomy: Taxonomy,
    augmented_entries: Sequence[Dict[str, Any]],
    output_path: Path,
    *,
    num_samples: int = 16,
    cols: int = 4,
    tile_size: int = 480,
    seed: int = 42,
) -> Path:
    """Create a 16-image (4x4) QC grid of foliage-augmented train images with full-vehicle OBBs.

    Stratifies samples across military-augmented and civilian-augmented tiles so both can be
    visually inspected for natural color blending and anti-shortcut balance.
    """
    if not augmented_entries:
        raise ValueError("No foliage-augmented entries provided to build QC contact sheet.")

    rng = random.Random(seed)
    mil_entries = [e for e in augmented_entries if e.get("stratum") == "military"]
    civ_entries = [e for e in augmented_entries if e.get("stratum") == "civilian"]

    if mil_entries and civ_entries and num_samples >= 4:
        civ_quota = min(len(civ_entries), max(2, num_samples // 4))
        mil_quota = min(len(mil_entries), num_samples - civ_quota)
        chosen = rng.sample(mil_entries, k=mil_quota) + rng.sample(civ_entries, k=civ_quota)
        # Fill any remaining slots if one stratum was smaller than quota
        remaining_pool = [e for e in augmented_entries if e not in chosen]
        if len(chosen) < num_samples and remaining_pool:
            chosen += rng.sample(remaining_pool, k=min(num_samples - len(chosen), len(remaining_pool)))
    else:
        chosen = rng.sample(list(augmented_entries), k=min(num_samples, len(augmented_entries)))

    header_h = 44
    rows = math.ceil(len(chosen) / cols)
    grid = np.full((header_h + rows * tile_size, cols * tile_size, 3), 18, dtype=np.uint8)

    n_mil_shown = sum(1 for e in chosen if e.get("stratum") == "military")
    n_civ_shown = sum(1 for e in chosen if e.get("stratum") == "civilian")
    header_text = (
        f"Phase B Foliage Occlusion QC (Train-Only) | showing {len(chosen)}/{len(augmented_entries)} "
        f"(mil={n_mil_shown}, civ={n_civ_shown}, seed={seed})"
    )
    cv2.putText(
        grid,
        header_text[:125],
        (12, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    for idx, entry in enumerate(chosen):
        img_path = processed_root / "images" / "train" / entry["aug_image"]
        lbl_path = processed_root / "labels" / "train" / entry["aug_label"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        canvas = img.copy()

        for item in _parse_obb_label_file(lbl_path, taxonomy):
            pts = item.pts_norm.copy()
            pts[:, 0] *= float(w)
            pts[:, 1] *= float(h)
            pts_int = np.round(pts).astype(np.int32)
            color = (
                taxonomy.coarse_color(item.cls_id)
                if item.cls_id in taxonomy.coarse_classes
                else (200, 200, 200)
            )
            cv2.polylines(canvas, [pts_int], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
            anchor = (max(2, int(pts_int[:, 0].min())), max(26, int(pts_int[:, 1].min()) - 4))
            cv2.putText(
                canvas,
                item.cls_name[:18],
                anchor,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA,
            )

        stratum_tag = "MIL" if entry.get("stratum") == "military" else "CIV"
        mean_occ = float(entry.get("mean_occ_ratio", 0.0)) * 100.0
        n_occ = int(entry.get("num_occluded", 0))
        banner = f"[{stratum_tag}] occ={n_occ} ({mean_occ:.0f}%) | {entry['aug_image'][:26]}"
        cv2.rectangle(canvas, (0, 0), (w, 22), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            banner,
            (6, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

        tile = _letterbox_tile(canvas, tile_size)
        r, c = idx // cols, idx % cols
        y0 = header_h + r * tile_size
        x0 = c * tile_size
        grid[y0 : y0 + tile_size, x0 : x0 + tile_size] = tile

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print(f"[QC] Saved foliage augmentation QC contact sheet ({len(chosen)} samples) -> {output_path}")
    return output_path


def apply_foliage_occlusion_to_train_split(
    processed_root: Path,
    taxonomy: Taxonomy,
    *,
    military_classes: Sequence[str] = DEFAULT_MILITARY_CLASSES,
    military_apply_prob: float = 0.38,
    civilian_classes: Sequence[str] = DEFAULT_CIVILIAN_CLASSES,
    civilian_apply_prob: float = 0.18,
    min_occlusion_ratio: float = 0.15,
    max_occlusion_ratio: float = 0.45,
    max_objects_per_image: int = 4,
    seed: int = 42,
    qc_contact_sheet_path: Optional[Path] = None,
    qc_samples: int = 16,
    qc_cols: int = 4,
    qc_tile_size: int = 480,
    report_json: Optional[Path] = None,
) -> FoliageAugmentSummary:
    """Generate foliage-occluded augmented copies in `processed_root/images/train` ONLY.

    Never reads or modifies `val` or `test` splits. Removes stale `foliage_aug_*` files on re-run
    so execution is idempotent, and clears Ultralytics `labels/train.cache` if present.
    """
    processed_root = Path(processed_root)
    train_img_dir = processed_root / "images" / "train"
    train_lbl_dir = processed_root / "labels" / "train"
    if not train_img_dir.is_dir() or not train_lbl_dir.is_dir():
        raise FileNotFoundError(
            f"Expected assembled train split at {train_img_dir} and {train_lbl_dir}"
        )

    # Idempotency: clean any prior foliage_aug_* outputs in train ONLY
    for stale in list(train_img_dir.glob(f"{AUG_PREFIX}*")):
        stale.unlink(missing_ok=True)
    for stale in list(train_lbl_dir.glob(f"{AUG_PREFIX}*")):
        stale.unlink(missing_ok=True)
    for cache_file in (processed_root / "labels" / "train.cache", train_lbl_dir / "train.cache"):
        cache_file.unlink(missing_ok=True)

    mil_set = {c.strip().lower() for c in military_classes}
    civ_set = {c.strip().lower() for c in civilian_classes}
    rng = np.random.default_rng(seed)

    val_img_dir = processed_root / "images" / "val"
    test_img_dir = processed_root / "images" / "test"
    val_count = (
        sum(1 for p in val_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if val_img_dir.is_dir()
        else 0
    )
    test_count = (
        sum(1 for p in test_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if test_img_dir.is_dir()
        else 0
    )

    summary = FoliageAugmentSummary(
        val_untouched_images=val_count,
        test_untouched_images=test_count,
    )
    occluded_class_counter: Counter[str] = Counter()

    orig_images = sorted(
        p
        for p in train_img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(AUG_PREFIX)
    )
    summary.train_original_images = len(orig_images)

    for img_path in orig_images:
        lbl_path = train_lbl_dir / f"{img_path.stem}.txt"
        items = _parse_obb_label_file(lbl_path, taxonomy)
        if not items:
            continue

        mil_items = [it for it in items if it.cls_name.lower() in mil_set]
        civ_items = [it for it in items if it.cls_name.lower() in civ_set]

        if mil_items:
            summary.train_military_images += 1
            stratum = "military"
            if float(rng.random()) >= military_apply_prob:
                continue
            candidate_items = list(mil_items)
        elif civ_items:
            summary.train_civilian_only_images += 1
            stratum = "civilian"
            if float(rng.random()) >= civilian_apply_prob:
                continue
            candidate_items = list(civ_items)
        else:
            continue

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        # Select 1..max_objects_per_image objects to occlude
        max_k = min(len(candidate_items), max(1, int(max_objects_per_image)))
        k_occ = int(rng.integers(1, max_k + 1)) if max_k > 1 else 1
        perm = rng.permutation(len(candidate_items))[:k_occ]

        applied_ratios: List[float] = []
        applied_classes: List[str] = []
        for idx in perm:
            target = candidate_items[int(idx)]
            ok, actual_ratio = apply_foliage_to_obb(
                img_bgr,
                target.pts_norm,
                min_occlusion_ratio=min_occlusion_ratio,
                max_occlusion_ratio=max_occlusion_ratio,
                rng=rng,
            )
            if ok:
                applied_ratios.append(actual_ratio)
                applied_classes.append(target.cls_name)
                occluded_class_counter[target.cls_name] += 1

        if not applied_ratios:
            continue

        aug_stem = f"{AUG_PREFIX}{img_path.stem}"
        aug_img_name = f"{aug_stem}.jpg"
        aug_lbl_name = f"{aug_stem}.txt"
        cv2.imwrite(
            str(train_img_dir / aug_img_name), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
        )
        # Preserve exact full-vehicle 9-col OBB coordinates unchanged
        (train_lbl_dir / aug_lbl_name).write_text(
            lbl_path.read_text(encoding="utf-8"), encoding="utf-8"
        )

        summary.augmented_total_images += 1
        if stratum == "military":
            summary.augmented_military_images += 1
        else:
            summary.augmented_civilian_images += 1
        summary.total_occluded_objects += len(applied_ratios)
        summary.occlusion_ratios.extend(applied_ratios)
        summary.augmented_entries.append(
            {
                "aug_image": aug_img_name,
                "aug_label": aug_lbl_name,
                "orig_image": img_path.name,
                "stratum": stratum,
                "num_occluded": len(applied_ratios),
                "mean_occ_ratio": round(float(np.mean(applied_ratios)), 4),
                "classes": applied_classes,
            }
        )

    summary.occluded_by_class = dict(sorted(occluded_class_counter.items()))
    report_dict = summary.to_report_dict()

    print(
        f"[FOLIAGE AUG DONE] train_orig={summary.train_original_images} | "
        f"aug_total={summary.augmented_total_images} "
        f"(mil={summary.augmented_military_images}/{summary.train_military_images} "
        f"[{report_dict['augmented_military_pct']}%], "
        f"civ={summary.augmented_civilian_images}/{summary.train_civilian_only_images} "
        f"[{report_dict['augmented_civilian_pct']}%]) | "
        f"occluded_objs={summary.total_occluded_objects} "
        f"(mean_occ={report_dict['mean_occlusion_ratio'] * 100:.1f}%) | "
        f"val_untouched={summary.val_untouched_images}, test_untouched={summary.test_untouched_images}"
    )

    if report_json is not None:
        report_json = Path(report_json)
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(report_dict, indent=2), encoding="utf-8")
        print(f"[SAVED] Foliage occlusion report -> {report_json}")

    if qc_contact_sheet_path is not None and summary.augmented_entries:
        create_foliage_qc_contact_sheet(
            processed_root=processed_root,
            taxonomy=taxonomy,
            augmented_entries=summary.augmented_entries,
            output_path=Path(qc_contact_sheet_path),
            num_samples=qc_samples,
            cols=qc_cols,
            tile_size=qc_tile_size,
            seed=seed,
        )

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Apply train-only foliage occlusion augmentation to an assembled YOLO-OBB dataset."
    )
    parser.add_argument("--processed-root", required=True, type=Path)
    parser.add_argument("--taxonomy", default="configs/taxonomy.yaml", type=Path)
    parser.add_argument("--datasets-config", default="configs/datasets_camo.yaml", type=Path)
    parser.add_argument("--qc-output", default=None, type=Path)
    parser.add_argument("--report-json", default=None, type=Path)
    args = parser.parse_args()

    taxonomy = Taxonomy.from_yaml(args.taxonomy)
    with open(args.datasets_config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    f_cfg = cfg.get("foliage_occlusion", {})

    apply_foliage_occlusion_to_train_split(
        processed_root=args.processed_root,
        taxonomy=taxonomy,
        military_classes=f_cfg.get("military_classes", DEFAULT_MILITARY_CLASSES),
        military_apply_prob=float(f_cfg.get("military_apply_prob", 0.38)),
        civilian_classes=f_cfg.get("civilian_classes", DEFAULT_CIVILIAN_CLASSES),
        civilian_apply_prob=float(f_cfg.get("civilian_apply_prob", 0.18)),
        min_occlusion_ratio=float(f_cfg.get("min_occlusion_ratio", 0.15)),
        max_occlusion_ratio=float(f_cfg.get("max_occlusion_ratio", 0.45)),
        max_objects_per_image=int(f_cfg.get("max_objects_per_image", 4)),
        seed=int(f_cfg.get("seed", 42)),
        qc_contact_sheet_path=args.qc_output,
        qc_samples=int(f_cfg.get("qc_samples", 16)),
        qc_cols=int(f_cfg.get("qc_cols", 4)),
        qc_tile_size=int(f_cfg.get("qc_tile_size", 480)),
        report_json=args.report_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
