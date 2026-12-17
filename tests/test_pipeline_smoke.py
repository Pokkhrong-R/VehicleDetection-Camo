import csv
import json
from pathlib import Path

import cv2
import numpy as np

from vehicle_detection.pipeline import VideoPipeline

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "pipeline.yaml"


def _create_synthetic_video(path: Path, num_frames: int = 12) -> None:
    w, h = 480, 320
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 15.0, (w, h))
    rng = np.random.default_rng(42)
    base = rng.integers(40, 210, size=(h, w, 3), dtype=np.uint8)
    for idx in range(num_frames):
        frame = base.copy()
        # Add moving high-contrast rectangle so crops pass sharpness check
        x = min(w - 60, 40 + idx * 6)
        cv2.rectangle(frame, (x, 80), (x + 50, 120), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


def test_end_to_end_pipeline_smoke(tmp_path: Path):
    video_in = tmp_path / "synthetic_drone.mp4"
    out_dir = tmp_path / "outputs"
    _create_synthetic_video(video_in, num_frames=12)

    pipeline = VideoPipeline.from_config_file(
        CONFIG_PATH,
        overrides={
            "detector": {"backend": "mock"},
            "classifier": {"backend": "mock", "interval_frames": 3, "min_sharpness": 5.0},
            "voting": {"min_votes": 2},
        },
    )
    summary = pipeline.run_video(video_in, out_dir)

    assert summary.total_frames == 12
    assert summary.unique_tracks == 2
    assert summary.video_output is not None and summary.video_output.exists()
    assert summary.jsonl_output is not None and summary.jsonl_output.exists()
    assert summary.csv_output is not None and summary.csv_output.exists()

    # Verify JSONL content
    lines = summary.jsonl_output.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 24  # 12 frames x 2 simulated vehicles
    last_record = json.loads(lines[-1])
    assert last_record["species_locked"] is True
    assert last_record["fine_species"] in {"sedan", "mbt_tank"}

    # Verify CSV summary
    with open(summary.csv_output, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert {r["coarse_name"] for r in rows} == {"civilian_light", "armored_vehicle"}
    assert all(r["species_locked"] == "True" for r in rows)


def test_pipeline_filters_short_noise_tracks_and_uses_majority_coarse(tmp_path: Path):
    from vehicle_detection.detector.obb_detector import BaseOBBDetector
    from vehicle_detection.taxonomy import Taxonomy
    from vehicle_detection.telemetry import NoOpTelemetryProvider
    from vehicle_detection.types import OBBDetection

    class _FlickerDetector(BaseOBBDetector):
        def __init__(self) -> None:
            self.idx = 0

        def track_frame(self, frame_bgr: np.ndarray):
            i = self.idx
            self.idx += 1
            # Track 1 persists for 5 frames: 4x civilian_heavy, last frame flickers civilian_light
            coarse_id = 0 if i == 4 else 1
            coarse_name = "civilian_light" if i == 4 else "civilian_heavy"
            dets = [
                OBBDetection(
                    cx=120.0 + i * 4,
                    cy=100.0,
                    width=40.0,
                    height=22.0,
                    angle_rad=0.0,
                    conf=0.8,
                    coarse_id=coarse_id,
                    coarse_name=coarse_name,
                    track_id=1,
                )
            ]
            # Track 99 is a 1-frame noise detection on frame 2
            if i == 2:
                dets.append(
                    OBBDetection(
                        cx=300.0,
                        cy=200.0,
                        width=30.0,
                        height=18.0,
                        angle_rad=0.0,
                        conf=0.45,
                        coarse_id=0,
                        coarse_name="civilian_light",
                        track_id=99,
                    )
                )
            return dets

    video_in = tmp_path / "flicker.mp4"
    out_dir = tmp_path / "out_flicker"
    _create_synthetic_video(video_in, num_frames=5)

    tax = Taxonomy.from_yaml(Path(__file__).resolve().parents[1] / "configs" / "taxonomy.yaml")
    pipeline = VideoPipeline(
        config={
            "output": {
                "save_video": False,
                "save_jsonl": False,
                "save_csv": True,
                "min_track_frames": 3,
            }
        },
        taxonomy=tax,
        detector=_FlickerDetector(),
        classifier=None,
        telemetry_provider=NoOpTelemetryProvider(),
    )
    summary = pipeline.run_video(video_in, out_dir)
    assert summary.unique_tracks == 1
    assert summary.csv_output is not None

    with open(summary.csv_output, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["track_id"] == "1"
    assert rows[0]["coarse_name"] == "civilian_heavy"


def test_process_frame_batches_stage2_crops_for_same_frame():
    from vehicle_detection.classifier.species_classifier import BaseSpeciesClassifier
    from vehicle_detection.detector.obb_detector import BaseOBBDetector
    from vehicle_detection.telemetry import NoOpTelemetryProvider
    from vehicle_detection.taxonomy import Taxonomy
    from vehicle_detection.types import OBBDetection

    class _TwoTrackDetector(BaseOBBDetector):
        def track_frame(self, frame_bgr: np.ndarray):
            return [
                OBBDetection(
                    cx=100.0,
                    cy=100.0,
                    width=40.0,
                    height=24.0,
                    angle_rad=0.0,
                    coarse_id=0,
                    coarse_name="civilian_light",
                    conf=0.9,
                    track_id=1,
                ),
                OBBDetection(
                    cx=200.0,
                    cy=120.0,
                    width=44.0,
                    height=26.0,
                    angle_rad=0.0,
                    coarse_id=0,
                    coarse_name="civilian_light",
                    conf=0.9,
                    track_id=2,
                ),
            ]

    class _RecordingClassifier(BaseSpeciesClassifier):
        def __init__(self) -> None:
            self.batch_sizes = []

        def predict_probs(self, crop_bgr, coarse_name=None):
            raise AssertionError("per-crop predict_probs should not be called")

        def predict_probs_batch(self, crops_bgr, coarse_names=None):
            self.batch_sizes.append(len(crops_bgr))
            return [{"sedan": 1.0} for _ in crops_bgr]

    tax = Taxonomy.from_yaml(Path(__file__).resolve().parents[1] / "configs" / "taxonomy.yaml")
    classifier = _RecordingClassifier()
    pipeline = VideoPipeline(
        config={
            "classifier": {
                "min_sharpness": 0.0,
                "min_crop_px": 1,
                "pad_ratio": 0.0,
                "input_size": 32,
            },
            "voting": {"min_votes": 1},
            "output": {},
        },
        taxonomy=tax,
        detector=_TwoTrackDetector(),
        classifier=classifier,
        telemetry_provider=NoOpTelemetryProvider(),
    )

    result = pipeline.process_frame(np.zeros((240, 320, 3), dtype=np.uint8), 0)

    assert classifier.batch_sizes == [2]
    assert len(result.vehicles) == 2
    assert all(v.species.fine_species == "sedan" for v in result.vehicles)
