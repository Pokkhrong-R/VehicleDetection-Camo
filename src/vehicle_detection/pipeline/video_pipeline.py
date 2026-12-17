"""End-to-end Drone Video Vehicle Detection, Tracking & Species Voting Pipeline."""

from __future__ import annotations

from collections import Counter, deque
import csv
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from vehicle_detection.classifier import (
    BaseSpeciesClassifier,
    TemporalVotingAggregator,
    build_classifier,
    extract_rotated_obb_crop,
)
from vehicle_detection.detector import BaseOBBDetector, build_detector
from vehicle_detection.taxonomy import Taxonomy
from vehicle_detection.telemetry import TelemetryProvider, build_telemetry_provider
from vehicle_detection.types import FrameResult, OBBDetection, SpeciesDecision, TrackedVehicle


@dataclass
class _TrackLifecycle:
    track_id: int
    first_frame: int
    last_frame: int
    frame_count: int = 0
    coarse_name: str = ""
    coarse_counts: Counter[str] = field(default_factory=Counter)
    fine_species: Optional[str] = None
    species_conf: float = 0.0
    species_locked: bool = False
    max_det_conf: float = 0.0
    trail: Deque[Tuple[int, int]] = field(default_factory=lambda: deque(maxlen=30))

    def resolved_coarse_name(self, taxonomy: Taxonomy) -> str:
        if (
            self.species_locked
            and self.fine_species is not None
            and self.fine_species in taxonomy.fine_to_coarse
        ):
            return taxonomy.fine_to_coarse[self.fine_species]
        if self.coarse_counts:
            return self.coarse_counts.most_common(1)[0][0]
        return self.coarse_name


@dataclass
class PipelineSummary:
    total_frames: int
    unique_tracks: int
    avg_fps: float
    video_output: Optional[Path]
    jsonl_output: Optional[Path]
    csv_output: Optional[Path]


class VideoPipeline:
    """Orchestrates OBB detection, BoT-SORT tracking, interval species voting,
    optional telemetry projection, rendering, and structured logging."""

    def __init__(
        self,
        config: Dict[str, Any],
        taxonomy: Taxonomy,
        detector: BaseOBBDetector,
        classifier: Optional[BaseSpeciesClassifier],
        telemetry_provider: TelemetryProvider,
    ) -> None:
        self.config = config
        self.taxonomy = taxonomy
        self.detector = detector
        self.classifier = classifier
        self.telemetry_provider = telemetry_provider

        clf_cfg = config.get("classifier", {})
        vote_cfg = config.get("voting", {})
        self.min_crop_px = int(clf_cfg.get("min_crop_px", 24))
        self.min_sharpness = float(clf_cfg.get("min_sharpness", 30.0))
        self.pad_ratio = float(clf_cfg.get("pad_ratio", 0.15))
        self.clf_input_size = int(clf_cfg.get("input_size", 128))

        self.aggregator = TemporalVotingAggregator(
            taxonomy=taxonomy,
            ema_alpha=float(vote_cfg.get("ema_alpha", 0.35)),
            min_votes=int(vote_cfg.get("min_votes", 2)),
            confidence_threshold=float(vote_cfg.get("confidence_threshold", 0.55)),
            restrict_to_coarse=bool(vote_cfg.get("restrict_to_coarse", True)),
            interval_frames=int(clf_cfg.get("interval_frames", 5)),
        )

        out_cfg = config.get("output", {})
        self.save_video = bool(out_cfg.get("save_video", True))
        self.save_jsonl = bool(out_cfg.get("save_jsonl", True))
        self.save_csv = bool(out_cfg.get("save_csv", True))
        self.draw_heading = bool(out_cfg.get("draw_heading", True))
        self.draw_trails = bool(out_cfg.get("draw_trails", True))
        self.trail_length = int(out_cfg.get("trail_length", 30))
        self.min_track_frames = max(1, int(out_cfg.get("min_track_frames", 1)))

        self._lifecycles: Dict[int, _TrackLifecycle] = {}

    def reset_tracking_state(
        self,
        ema_alpha: Optional[float] = None,
        min_votes: Optional[int] = None,
    ) -> None:
        """Reset per-video tracking/voting state and optionally update voting params."""
        self._lifecycles.clear()
        self.aggregator.reset()
        if ema_alpha is not None:
            self.aggregator.ema_alpha = float(ema_alpha)
        if min_votes is not None:
            self.aggregator.min_votes = int(min_votes)

    @classmethod
    def from_config_file(
        cls,
        config_path: str | Path,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> "VideoPipeline":
        cfg_path = Path(config_path)
        with open(cfg_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        if overrides:
            _deep_update(config, overrides)

        taxonomy_path = Path(config["taxonomy_path"])
        if not taxonomy_path.is_absolute() and not taxonomy_path.exists():
            taxonomy_path = cfg_path.parent.parent / taxonomy_path

        taxonomy = Taxonomy.from_yaml(taxonomy_path)
        detector = build_detector(config.get("detector", {}), taxonomy=taxonomy)
        classifier = build_classifier(config.get("classifier", {}), taxonomy=taxonomy)
        telemetry = build_telemetry_provider(config.get("telemetry", {}))

        return cls(
            config=config,
            taxonomy=taxonomy,
            detector=detector,
            classifier=classifier,
            telemetry_provider=telemetry,
        )

    def process_frame(self, frame_bgr: np.ndarray, frame_idx: int) -> FrameResult:
        t0 = time.perf_counter()
        detections = self.detector.track_frame(frame_bgr)
        telemetry = self.telemetry_provider.get_frame_telemetry(frame_idx)
        frame_h, frame_w = frame_bgr.shape[:2]

        # Stage 2: collect all crops due for classification this frame, then run
        # one (internally chunked) forward pass instead of one call per detection.
        pending: Dict[int, Tuple[OBBDetection, np.ndarray, float]] = {}
        if self.classifier is not None:
            for det in detections:
                if det.track_id is None or not self.aggregator.should_classify(
                    det.track_id, frame_idx
                ):
                    continue
                crop_res = extract_rotated_obb_crop(
                    frame_bgr=frame_bgr,
                    det=det,
                    pad_ratio=self.pad_ratio,
                    min_crop_px=self.min_crop_px,
                    min_sharpness=self.min_sharpness,
                    output_size=self.clf_input_size,
                )
                if crop_res.is_valid and crop_res.image_bgr is not None:
                    # Weight votes slightly higher for larger, sharper crops
                    size_weight = min(1.5, max(0.5, crop_res.short_side_px / 48.0))
                    pending[int(det.track_id)] = (det, crop_res.image_bgr, size_weight)

        species_by_track: Dict[int, SpeciesDecision] = {}
        if pending and self.classifier is not None:
            track_ids = list(pending.keys())
            probs_batch = self.classifier.predict_probs_batch(
                [pending[tid][1] for tid in track_ids],
                coarse_names=[pending[tid][0].coarse_name for tid in track_ids],
            )
            for tid, probs in zip(track_ids, probs_batch):
                det, _, size_weight = pending[tid]
                species_by_track[tid] = self.aggregator.update(
                    track_id=tid,
                    coarse_name=det.coarse_name,
                    probs=probs,
                    frame_idx=frame_idx,
                    quality_weight=size_weight,
                )

        vehicles: List[TrackedVehicle] = []
        for det in detections:
            species = (
                species_by_track[det.track_id]
                if det.track_id is not None and det.track_id in species_by_track
                else self.aggregator.get_decision(det.track_id, det.coarse_name)
            )
            geo = self.telemetry_provider.estimate_geo(
                detection=det, telemetry=telemetry, frame_shape=(frame_h, frame_w)
            )
            vehicle = TrackedVehicle(detection=det, species=species, geo=geo)
            vehicles.append(vehicle)
            self._record_lifecycle(vehicle, frame_idx)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return FrameResult(
            frame_idx=frame_idx,
            vehicles=vehicles,
            telemetry=telemetry,
            inference_ms=elapsed_ms,
        )

    def run_video(
        self,
        source_path: str | Path,
        output_dir: str | Path,
        max_frames: Optional[int] = None,
    ) -> PipelineSummary:
        src = Path(source_path)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video source: {src}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        safe_stem = _sanitize_output_stem(src.stem)
        video_out_path = out_dir / f"{safe_stem}_tracked.mp4" if self.save_video else None
        jsonl_out_path = (
            out_dir / f"{safe_stem}_frame_detections.jsonl" if self.save_jsonl else None
        )
        csv_out_path = (
            out_dir / f"{safe_stem}_tracks_summary.csv" if self.save_csv else None
        )

        writer = None
        if video_out_path is not None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_out_path), fourcc, fps, (width, height))

        jsonl_fp = (
            open(jsonl_out_path, "w", encoding="utf-8")
            if jsonl_out_path is not None
            else None
        )

        frame_idx = 0
        t_start = time.perf_counter()
        try:
            while True:
                if max_frames is not None and frame_idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break

                result = self.process_frame(frame, frame_idx)

                if jsonl_fp is not None:
                    for v in result.vehicles:
                        jsonl_fp.write(json.dumps(v.to_dict(frame_idx)) + "\n")

                if writer is not None:
                    annotated = self.render_frame(frame, result)
                    writer.write(annotated)

                frame_idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if jsonl_fp is not None:
                jsonl_fp.close()

        if csv_out_path is not None:
            self._write_tracks_csv(csv_out_path)

        total_time = max(1e-6, time.perf_counter() - t_start)
        valid_tracks = sum(
            1
            for lc in self._lifecycles.values()
            if lc.frame_count >= self.min_track_frames
        )
        return PipelineSummary(
            total_frames=frame_idx,
            unique_tracks=valid_tracks,
            avg_fps=frame_idx / total_time,
            video_output=video_out_path,
            jsonl_output=jsonl_out_path,
            csv_output=csv_out_path,
        )

    def render_frame(self, frame_bgr: np.ndarray, result: FrameResult) -> np.ndarray:
        canvas = frame_bgr.copy()
        for v in result.vehicles:
            d = v.detection
            color = self.taxonomy.coarse_color(d.coarse_id % self.taxonomy.num_coarse)
            pts = np.round(d.corners()).astype(np.int32)
            cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)

            if self.draw_heading:
                arrow_len = max(16.0, d.long_side * 0.45)
                x2 = int(round(d.cx + arrow_len * math.cos(d.angle_rad)))
                y2 = int(round(d.cy + arrow_len * math.sin(d.angle_rad)))
                cv2.arrowedLine(
                    canvas,
                    (int(round(d.cx)), int(round(d.cy))),
                    (x2, y2),
                    color,
                    2,
                    tipLength=0.3,
                )

            if self.draw_trails and d.track_id is not None and d.track_id in self._lifecycles:
                trail_pts = list(self._lifecycles[d.track_id].trail)
                for i in range(1, len(trail_pts)):
                    cv2.line(canvas, trail_pts[i - 1], trail_pts[i], color, 2)

            id_prefix = f"ID:{d.track_id} " if d.track_id is not None else ""
            label = f"{id_prefix}{v.species.display_label}"
            anchor = (int(pts[:, 0].min()), max(18, int(pts[:, 1].min()) - 6))
            cv2.putText(
                canvas,
                label,
                anchor,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                label,
                anchor,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

        hud = (
            f"Frame: {result.frame_idx} | Active: {len(result.vehicles)} "
            f"| Total Tracks: {len(self._lifecycles)} | {result.inference_ms:.1f} ms"
        )
        cv2.putText(
            canvas,
            hud,
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return canvas

    def _record_lifecycle(self, vehicle: TrackedVehicle, frame_idx: int) -> None:
        tid = vehicle.detection.track_id
        if tid is None:
            return
        lc = self._lifecycles.get(tid)
        if lc is None:
            lc = _TrackLifecycle(
                track_id=tid,
                first_frame=frame_idx,
                last_frame=frame_idx,
                trail=deque(maxlen=self.trail_length),
            )
            self._lifecycles[tid] = lc

        lc.last_frame = frame_idx
        lc.frame_count += 1
        lc.coarse_counts[vehicle.detection.coarse_name] += 1
        lc.fine_species = vehicle.species.fine_species
        lc.species_conf = vehicle.species.confidence
        lc.species_locked = vehicle.species.is_locked
        lc.coarse_name = lc.resolved_coarse_name(self.taxonomy)
        lc.max_det_conf = max(lc.max_det_conf, vehicle.detection.conf)
        lc.trail.append(
            (int(round(vehicle.detection.cx)), int(round(vehicle.detection.cy)))
        )

    def _write_tracks_csv(self, path: Path) -> None:
        fieldnames = [
            "track_id",
            "first_frame",
            "last_frame",
            "frame_count",
            "coarse_name",
            "fine_species",
            "species_conf",
            "species_locked",
            "max_det_conf",
        ]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for tid in sorted(self._lifecycles.keys()):
                lc = self._lifecycles[tid]
                if lc.frame_count < self.min_track_frames:
                    continue
                writer.writerow(
                    {
                        "track_id": lc.track_id,
                        "first_frame": lc.first_frame,
                        "last_frame": lc.last_frame,
                        "frame_count": lc.frame_count,
                        "coarse_name": lc.resolved_coarse_name(self.taxonomy),
                        "fine_species": lc.fine_species or "",
                        "species_conf": round(lc.species_conf, 4),
                        "species_locked": lc.species_locked,
                        "max_det_conf": round(lc.max_det_conf, 4),
                    }
                )


def _sanitize_output_stem(stem: str, max_len: int = 48) -> str:
    """Build a filesystem-safe stem for browser-uploaded video names.

    Gradio uploads can carry long titles, brackets, and non-ASCII characters;
    the raw stem is unsafe for output paths on Windows.
    """
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    if not cleaned:
        cleaned = "video"
    return cleaned[:max_len].rstrip("._-") or "video"


def _deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> None:
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
