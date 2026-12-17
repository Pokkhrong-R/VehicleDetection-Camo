import math

import cv2
import numpy as np

from vehicle_detection.classifier.cropper import extract_rotated_obb_crop
from vehicle_detection.types import OBBDetection


def _make_textured_frame() -> np.ndarray:
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    # Draw high-contrast checkerboard pattern inside center region so Laplacian sharpness is high
    for y in range(80, 220, 8):
        for x in range(120, 280, 8):
            if ((x // 8) + (y // 8)) % 2 == 0:
                cv2.rectangle(frame, (x, y), (x + 7, y + 7), (240, 240, 240), -1)
    return frame


def test_cropper_extracts_valid_upright_square():
    frame = _make_textured_frame()
    det = OBBDetection(
        cx=200.0,
        cy=150.0,
        width=80.0,
        height=40.0,
        angle_rad=math.radians(35.0),
        coarse_id=4,
        coarse_name="armored_tracked",
        conf=0.9,
        track_id=1,
    )
    res = extract_rotated_obb_crop(
        frame_bgr=frame,
        det=det,
        min_crop_px=24,
        min_sharpness=20.0,
        output_size=128,
    )
    assert res.is_valid
    assert res.image_bgr is not None
    assert res.image_bgr.shape == (128, 128, 3)


def test_cropper_rejects_too_small():
    frame = _make_textured_frame()
    det = OBBDetection(
        cx=200.0,
        cy=150.0,
        width=30.0,
        height=14.0,
        angle_rad=0.0,
        coarse_id=0,
        coarse_name="civilian_light",
        conf=0.8,
    )
    res = extract_rotated_obb_crop(frame_bgr=frame, det=det, min_crop_px=24)
    assert not res.is_valid
    assert res.rejected_reason is not None and "too_small" in res.rejected_reason


def test_cropper_rejects_flat_blurry_region():
    flat_frame = np.full((300, 400, 3), 120, dtype=np.uint8)
    det = OBBDetection(
        cx=200.0,
        cy=150.0,
        width=80.0,
        height=40.0,
        angle_rad=0.0,
        coarse_id=0,
        coarse_name="civilian_light",
        conf=0.8,
    )
    res = extract_rotated_obb_crop(frame_bgr=flat_frame, det=det, min_sharpness=30.0)
    assert not res.is_valid
    assert res.rejected_reason is not None and "blurry" in res.rejected_reason
