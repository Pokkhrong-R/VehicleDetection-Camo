"""Optional Drone Telemetry plugin interface (MAVLink / KLV / CSV extensible)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from vehicle_detection.types import GeoEstimate, OBBDetection, TelemetryFrame


class TelemetryProvider(ABC):
    """Pluggable interface for drone metadata and world-space projection.

    Default implementation is NoOpTelemetryProvider so the core pipeline runs
    purely on RGB video without requiring telemetry hardware.
    """

    @abstractmethod
    def get_frame_telemetry(self, frame_idx: int) -> Optional[TelemetryFrame]:
        """Return synchronized drone telemetry for the given frame index."""

    @abstractmethod
    def estimate_geo(
        self,
        detection: OBBDetection,
        telemetry: Optional[TelemetryFrame],
        frame_shape: tuple[int, int],
    ) -> Optional[GeoEstimate]:
        """Project pixel OBB into approximate ground coordinates & physical dimensions."""


class NoOpTelemetryProvider(TelemetryProvider):
    """RGB-only fallback provider that performs no geo-projection."""

    def get_frame_telemetry(self, frame_idx: int) -> Optional[TelemetryFrame]:
        return None

    def estimate_geo(
        self,
        detection: OBBDetection,
        telemetry: Optional[TelemetryFrame],
        frame_shape: tuple[int, int],
    ) -> Optional[GeoEstimate]:
        return None


def build_telemetry_provider(cfg: Dict[str, Any]) -> TelemetryProvider:
    if not cfg.get("enabled", False):
        return NoOpTelemetryProvider()

    provider = str(cfg.get("provider", "noop")).lower()
    if provider == "noop":
        return NoOpTelemetryProvider()
    raise NotImplementedError(
        f"Telemetry provider '{provider}' is not implemented yet. "
        "Set telemetry.enabled=false or provider='noop' for RGB-only mode."
    )
