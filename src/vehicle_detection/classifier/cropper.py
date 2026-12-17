"""Rotated OBB crop extraction with sharpness and size gating."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import cv2
import numpy as np

from vehicle_detection.types import OBBDetection


@dataclass
class CropResult:
    image_bgr: Optional[np.ndarray]
    sharpness: float
    short_side_px: float
    rejected_reason: Optional[str] = None

    @property
    def is_valid(self) -> bool:
        return self.image_bgr is not None and self.rejected_reason is None


def compute_sharpness(image_bgr: np.ndarray) -> float:
    """Estimate image sharpness via variance of Laplacian (higher = sharper)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_rotated_obb_crop(
    frame_bgr: np.ndarray,
    det: OBBDetection,
    pad_ratio: float = 0.15,
    min_crop_px: int = 24,
    min_sharpness: float = 30.0,
    output_size: Optional[int] = None,
) -> CropResult:
    """Warp-affine extract an upright crop from an Oriented Bounding Box.

    Aligns the vehicle's long axis horizontally so the fine-grained classifier
    receives canonical orientation regardless of drone heading.
    """
    short_side = det.short_side
    if short_side < min_crop_px:
        return CropResult(
            image_bgr=None,
            sharpness=0.0,
            short_side_px=short_side,
            rejected_reason=f"too_small ({short_side:.1f}px < {min_crop_px}px)",
        )

    pad_w = max(2.0, det.width * (1.0 + pad_ratio))
    pad_h = max(2.0, det.height * (1.0 + pad_ratio))
    angle_deg = math.degrees(det.angle_rad)

    # Rotate so the long axis lies horizontally for consistent classifier input
    if pad_h > pad_w:
        pad_w, pad_h = pad_h, pad_w
        angle_deg += 90.0

    dst_w = max(1, int(round(pad_w)))
    dst_h = max(1, int(round(pad_h)))

    rot_mat = cv2.getRotationMatrix2D((det.cx, det.cy), angle_deg, 1.0)
    rot_mat[0, 2] += (dst_w / 2.0) - det.cx
    rot_mat[1, 2] += (dst_h / 2.0) - det.cy

    crop = cv2.warpAffine(
        frame_bgr,
        rot_mat,
        (dst_w, dst_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if crop.size == 0:
        return CropResult(
            image_bgr=None,
            sharpness=0.0,
            short_side_px=short_side,
            rejected_reason="empty_crop",
        )

    sharpness = compute_sharpness(crop)
    if sharpness < min_sharpness:
        return CropResult(
            image_bgr=None,
            sharpness=sharpness,
            short_side_px=short_side,
            rejected_reason=f"blurry ({sharpness:.1f} < {min_sharpness:.1f})",
        )

    if output_size is not None and output_size > 0:
        crop = _letterbox_square(crop, output_size)

    return CropResult(
        image_bgr=crop,
        sharpness=sharpness,
        short_side_px=short_side,
        rejected_reason=None,
    )


def _letterbox_square(image_bgr: np.ndarray, size: int) -> np.ndarray:
    """Resize preserving aspect ratio and pad to (size, size)."""
    h, w = image_bgr.shape[:2]
    scale = size / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    y0 = (size - new_h) // 2
    x0 = (size - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas
