"""Interactive local web applications for VehicleDetection."""

from __future__ import annotations

from typing import Any

__all__ = ["build_demo", "main"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from vehicle_detection.app.gradio_app import build_demo, main

        return {"build_demo": build_demo, "main": main}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
