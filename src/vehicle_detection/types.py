"""Core data structures shared across detection, tracking, classification, and telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class OBBDetection:
    """Single Oriented Bounding Box detection/track output.

    Attributes:
        cx: Center x coordinate in pixels.
        cy: Center y coordinate in pixels.
        width: Box width in pixels.
        height: Box height in pixels.
        angle_rad: Rotation angle in radians (counter-clockwise / OpenCV-YOLO convention).
        coarse_id: Coarse class ID (0..5 per taxonomy.yaml).
        coarse_name: Coarse class name.
        conf: Detector confidence in [0, 1].
        track_id: Assigned tracker ID (None if untracked).
    """

    cx: float
    cy: float
    width: float
    height: float
    angle_rad: float
    coarse_id: int
    coarse_name: str
    conf: float
    track_id: Optional[int] = None

    @property
    def short_side(self) -> float:
        return min(self.width, self.height)

    @property
    def long_side(self) -> float:
        return max(self.width, self.height)

    @property
    def heading_deg(self) -> float:
        """Orientation angle in degrees normalized to [0, 360)."""
        return math.degrees(self.angle_rad) % 360.0

    def corners(self) -> np.ndarray:
        """Return 4 corner points as shape (4, 2) float32 array in image coordinates."""
        cos_a = math.cos(self.angle_rad)
        sin_a = math.sin(self.angle_rad)
        hw = self.width / 2.0
        hh = self.height / 2.0
        local = np.array(
            [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]],
            dtype=np.float32,
        )
        rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
        pts = local @ rot.T
        pts[:, 0] += self.cx
        pts[:, 1] += self.cy
        return pts


@dataclass
class SpeciesDecision:
    """Aggregated species identity for a tracked vehicle."""

    coarse_name: str
    fine_species: Optional[str]
    confidence: float
    votes: int
    is_locked: bool

    @property
    def display_label(self) -> str:
        if self.fine_species and self.is_locked:
            return f"{self.fine_species} ({self.confidence:.0%})"
        return f"{self.coarse_name} (identifying...)"


@dataclass
class TelemetryFrame:
    """Optional drone telemetry synchronized to a video frame."""

    frame_idx: int
    timestamp_s: float
    lat: Optional[float] = None
    lon: Optional[float] = None
    altitude_agl_m: Optional[float] = None
    gimbal_pitch_deg: Optional[float] = None
    gimbal_yaw_deg: Optional[float] = None
    gimbal_roll_deg: Optional[float] = None
    hfov_deg: Optional[float] = None


@dataclass
class GeoEstimate:
    """Optional world-space estimate produced by TelemetryProvider."""

    lat: Optional[float] = None
    lon: Optional[float] = None
    est_length_m: Optional[float] = None
    est_width_m: Optional[float] = None
    speed_kmh: Optional[float] = None


@dataclass
class TrackedVehicle:
    """Complete per-frame state of a single tracked vehicle."""

    detection: OBBDetection
    species: SpeciesDecision
    geo: Optional[GeoEstimate] = None

    def to_dict(self, frame_idx: int) -> Dict[str, object]:
        d = self.detection
        record: Dict[str, object] = {
            "frame_idx": frame_idx,
            "track_id": d.track_id,
            "coarse_id": d.coarse_id,
            "coarse_name": d.coarse_name,
            "fine_species": self.species.fine_species,
            "species_conf": round(float(self.species.confidence), 4),
            "species_locked": self.species.is_locked,
            "species_votes": self.species.votes,
            "det_conf": round(float(d.conf), 4),
            "obb_xywhr": [
                round(float(d.cx), 2),
                round(float(d.cy), 2),
                round(float(d.width), 2),
                round(float(d.height), 2),
                round(float(d.angle_rad), 4),
            ],
            "heading_deg": round(float(d.heading_deg), 1),
        }
        if self.geo is not None:
            record["geo"] = {
                "lat": self.geo.lat,
                "lon": self.geo.lon,
                "est_length_m": self.geo.est_length_m,
                "est_width_m": self.geo.est_width_m,
                "speed_kmh": self.geo.speed_kmh,
            }
        return record


@dataclass
class FrameResult:
    """All tracked vehicles and metadata for a single video frame."""

    frame_idx: int
    vehicles: List[TrackedVehicle] = field(default_factory=list)
    telemetry: Optional[TelemetryFrame] = None
    inference_ms: float = 0.0
