"""YOLO11-OBB detector & integrated BoT-SORT tracker wrapper."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from vehicle_detection.taxonomy import Taxonomy
from vehicle_detection.types import OBBDetection


class BaseOBBDetector(ABC):
    """Abstract interface for OBB detection + tracking backends."""

    @abstractmethod
    def track_frame(self, frame_bgr: np.ndarray) -> List[OBBDetection]:
        """Run OBB detection and multi-object tracking on a single BGR frame."""

    def reset_tracker(self) -> None:
        """Reset tracker state between independent videos (no-op by default)."""


class YOLOOBBDetector(BaseOBBDetector):
    """Ultralytics YOLO11-OBB detector with BoT-SORT Visual CMC tracking."""

    def __init__(
        self,
        weights: str | Path,
        taxonomy: Taxonomy,
        imgsz: int = 1024,
        conf: float = 0.25,
        iou: float = 0.45,
        device: str = "auto",
        half: bool = True,
        tracker_config: Optional[str | Path] = None,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for YOLOOBBDetector. "
                "Install with: pip install -e '.[ml]'"
            ) from exc

        self.taxonomy = taxonomy
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = None if device == "auto" else device
        self.half = half
        self._precision_kwargs = _resolve_precision_kwargs(half=half, device=self.device)
        self.tracker_config = str(tracker_config) if tracker_config else "botsort.yaml"
        self.model = YOLO(str(weights))

    def track_frame(self, frame_bgr: np.ndarray) -> List[OBBDetection]:
        results = self.model.track(
            source=frame_bgr,
            persist=True,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            **self._precision_kwargs,
            tracker=self.tracker_config,
            verbose=False,
        )
        if not results:
            return []

        res = results[0]
        if res.obb is None or len(res.obb) == 0:
            return []

        xywhr = res.obb.xywhr.cpu().numpy()
        confs = res.obb.conf.cpu().numpy()
        cls_ids = res.obb.cls.cpu().numpy().astype(int)
        track_ids = (
            res.obb.id.cpu().numpy().astype(int)
            if res.obb.id is not None
            else [None] * len(xywhr)
        )

        detections: List[OBBDetection] = []
        for box, score, cid, tid in zip(xywhr, confs, cls_ids, track_ids):
            cx, cy, w, h, angle_rad = [float(v) for v in box]
            # Fallback name if using pretrained COCO/DOTA weights with extra classes
            if cid in self.taxonomy.coarse_classes:
                coarse_name = self.taxonomy.coarse_name(cid)
            else:
                coarse_name = str(res.names.get(cid, f"class_{cid}"))
                cid = cid % self.taxonomy.num_coarse

            detections.append(
                OBBDetection(
                    cx=cx,
                    cy=cy,
                    width=w,
                    height=h,
                    angle_rad=angle_rad,
                    coarse_id=int(cid),
                    coarse_name=coarse_name,
                    conf=float(score),
                    track_id=int(tid) if tid is not None else None,
                )
            )
        return detections

    def reset_tracker(self) -> None:
        """Drop the persistent Ultralytics predictor and its per-video tracker state."""
        self.model.predictor = None


class MockOBBDetector(BaseOBBDetector):
    """Deterministic mock detector for offline unit/smoke testing without GPU."""

    def __init__(self, taxonomy: Taxonomy) -> None:
        self.taxonomy = taxonomy
        self._frame_count = 0

    def track_frame(self, frame_bgr: np.ndarray) -> List[OBBDetection]:
        h, w = frame_bgr.shape[:2]
        step = self._frame_count
        self._frame_count += 1

        # Simulate two moving vehicles: one civilian_light and one armored_vehicle
        cx1 = min(w - 50.0, 80.0 + step * 6.0)
        cy1 = h * 0.35
        cx2 = max(50.0, w - 90.0 - step * 4.0)
        cy2 = h * 0.65

        return [
            OBBDetection(
                cx=cx1,
                cy=cy1,
                width=64.0,
                height=32.0,
                angle_rad=0.15,
                coarse_id=0,
                coarse_name=self.taxonomy.coarse_name(0),
                conf=0.88,
                track_id=1,
            ),
            OBBDetection(
                cx=cx2,
                cy=cy2,
                width=84.0,
                height=44.0,
                angle_rad=2.85,
                coarse_id=3,
                coarse_name=self.taxonomy.coarse_name(3),
                conf=0.92,
                track_id=2,
            ),
        ]


def _resolve_precision_kwargs(half: bool, device: Optional[str]) -> Dict[str, Any]:
    """Return the precision argument accepted by the installed Ultralytics version.

    Ultralytics >= 8.4 replaced the deprecated `half` flag with `quantize=16`.
    FP16 is only requested on CUDA devices so CPU/MPS fallbacks stay in FP32.
    """
    device_str = "" if device is None else str(device).lower()
    if device is not None and not (
        device_str.startswith("cuda") or device_str.isdigit()
    ):
        half = False
    elif device is None:
        try:
            import torch

            half = bool(half) and torch.cuda.is_available()
        except Exception:
            half = False

    try:
        from ultralytics.cfg import DEFAULT_CFG

        if hasattr(DEFAULT_CFG, "quantize"):
            return {"quantize": 16 if half else None}
    except Exception:
        pass
    return {"half": bool(half)}


def build_detector(cfg: Dict[str, Any], taxonomy: Taxonomy) -> BaseOBBDetector:
    backend = str(cfg.get("backend", "yolo_obb")).lower()
    if backend == "mock":
        return MockOBBDetector(taxonomy=taxonomy)
    if backend == "yolo_obb":
        return YOLOOBBDetector(
            weights=cfg["weights"],
            taxonomy=taxonomy,
            imgsz=int(cfg.get("imgsz", 1024)),
            conf=float(cfg.get("conf", 0.25)),
            iou=float(cfg.get("iou", 0.45)),
            device=str(cfg.get("device", "auto")),
            half=bool(cfg.get("half", True)),
            tracker_config=cfg.get("tracker_config"),
        )
    raise ValueError(f"Unsupported detector backend: {backend}")
