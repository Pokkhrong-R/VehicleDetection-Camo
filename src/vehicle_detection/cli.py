"""Command-line interface for Drone Vehicle & Military Species Tracking."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

from vehicle_detection.pipeline import VideoPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vehicle-track",
        description="Drone-view civilian & military vehicle OBB detection and species tracking.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    track_cmd = sub.add_parser("track", help="Run OBB tracking & species voting on a video.")
    track_cmd.add_argument("--source", required=True, help="Path to input video file.")
    track_cmd.add_argument(
        "--config", default="configs/pipeline.yaml", help="Path to pipeline YAML config."
    )
    track_cmd.add_argument(
        "--output-dir", default="runs/track", help="Directory for output video and logs."
    )
    track_cmd.add_argument("--weights", default=None, help="Override YOLO-OBB weights path.")
    track_cmd.add_argument(
        "--detector-backend",
        choices=["yolo_obb", "mock"],
        default=None,
        help="Override detector backend.",
    )
    track_cmd.add_argument(
        "--classifier-backend",
        choices=["timm", "mock"],
        default=None,
        help="Override classifier backend.",
    )
    track_cmd.add_argument(
        "--classifier-weights",
        default=None,
        help="Override fine-grained classifier weights path (.pt).",
    )
    track_cmd.add_argument(
        "--max-frames", type=int, default=None, help="Optional cap on number of frames."
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "track":
        overrides: Dict[str, Any] = {}
        if args.weights:
            overrides.setdefault("detector", {})["weights"] = args.weights
        if args.detector_backend:
            overrides.setdefault("detector", {})["backend"] = args.detector_backend
        if args.classifier_backend:
            overrides.setdefault("classifier", {})["backend"] = args.classifier_backend
        if args.classifier_weights:
            overrides.setdefault("classifier", {})["weights"] = args.classifier_weights

        pipeline = VideoPipeline.from_config_file(args.config, overrides=overrides)
        summary = pipeline.run_video(
            source_path=Path(args.source),
            output_dir=Path(args.output_dir),
            max_frames=args.max_frames,
        )
        print(
            f"[DONE] Frames: {summary.total_frames} | Unique Tracks: {summary.unique_tracks} "
            f"| Avg FPS: {summary.avg_fps:.1f}"
        )
        if summary.video_output:
            print(f"  Video: {summary.video_output}")
        if summary.jsonl_output:
            print(f"  JSONL: {summary.jsonl_output}")
        if summary.csv_output:
            print(f"  CSV:   {summary.csv_output}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
