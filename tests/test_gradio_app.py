from pathlib import Path

import cv2
import numpy as np
import pytest

from vehicle_detection.app.gradio_app import (
    DEFAULT_CLASSIFIER_WEIGHTS,
    DEFAULT_DETECTOR_WEIGHTS,
    DEFAULT_HF_CLASSIFIER_FILE,
    DEFAULT_HF_DETECTOR_FILE,
    EXPERIMENTAL_HF_DETECTOR_FILE,
    PRESET_HYBRID_DEFAULT,
    PRESET_V3_EXPERIMENTAL,
    PipelineManager,
    build_pipeline_overrides,
    download_weights_from_hf,
    resolve_ffmpeg_executable,
    resolve_stage1_preset,
    run_inference_job,
    summarize_tracks_csv,
)


def _make_dummy_video(path: Path, num_frames: int = 8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (320, 240))
    for idx in range(num_frames):
        frame = np.full((240, 320, 3), 40 + idx * 10, dtype=np.uint8)
        cv2.rectangle(frame, (80 + idx * 4, 80), (160 + idx * 4, 140), (200, 180, 50), -1)
        writer.write(frame)
    writer.release()


def test_build_pipeline_overrides_enforces_fp16_and_batch_cap():
    overrides = build_pipeline_overrides(
        detector_weights="best.pt",
        classifier_weights="clf.pt",
        enable_classifier=True,
        imgsz=1024,
        conf=0.40,
        ema_alpha=0.35,
        min_votes=2,
        min_sharpness=18.0,
        min_track_frames=4,
        draw_trails=False,
        classifier_max_batch_size=128,
    )
    assert overrides["detector"]["half"] is True
    assert overrides["classifier"]["half"] is True
    assert overrides["classifier"]["max_batch_size"] == 32
    assert overrides["output"]["min_track_frames"] == 4
    assert overrides["output"]["draw_trails"] is False


def test_summarize_tracks_csv_aggregates_counts(tmp_path: Path):
    csv_path = tmp_path / "sample_tracks_summary.csv"
    csv_path.write_text(
        "track_id,first_frame,last_frame,frame_count,coarse_name,fine_species,species_conf,species_locked,max_det_conf\n"
        "1,0,20,21,civilian_light,sedan,0.9800,True,0.9100\n"
        "2,2,18,17,civilian_light,sedan,0.9500,True,0.8900\n"
        "3,5,15,11,heavy_construction,heavy_construction,0.4000,False,0.7200\n",
        encoding="utf-8",
    )
    breakdown, details = summarize_tracks_csv(csv_path)
    assert breakdown[0] == ["civilian_light", "sedan", 2]
    assert breakdown[1] == ["heavy_construction", "heavy_construction", 1]
    assert len(details) == 3


def test_resolve_ffmpeg_executable_returns_existing_path_or_none():
    exe = resolve_ffmpeg_executable()
    assert exe is None or Path(exe).exists()


def test_run_inference_job_smoke_mock_backend(tmp_path: Path):
    long_name = (
        "Iran Military Parade 4K ｜ Missiles, Drones & Tanks Displayed in Tehran "
        "Army Day Parade [925180193711137]_extra_long_title_test.mp4"
    )
    video_path = tmp_path / long_name
    _make_dummy_video(video_path, num_frames=6)

    mgr = PipelineManager()
    try:
        vid_out, status_md, breakdown, details, csv_out, jsonl_out = run_inference_job(
            video_path=str(video_path),
            detector_weights="",
            classifier_weights="",
            enable_classifier=True,
            imgsz=640,
            conf=0.35,
            ema_alpha=0.35,
            min_votes=2,
            min_sharpness=0.0,
            min_track_frames=1,
            max_frames=6,
            draw_trails=True,
            device="cpu",
            detector_backend="mock",
            classifier_backend="mock",
            manager=mgr,
            output_root=tmp_path / "out",
        )
        assert vid_out is not None and Path(vid_out).exists()
        assert "Frames" in status_md
        assert csv_out is not None and Path(csv_out).exists()
        assert jsonl_out is not None and Path(jsonl_out).exists()
        assert isinstance(breakdown, list)
        assert isinstance(details, list)
    finally:
        mgr.clear()


def test_run_inference_job_rejects_empty_stage1_weights(tmp_path: Path):
    video_path = tmp_path / "clip.mp4"
    _make_dummy_video(video_path, num_frames=2)

    vid_out, status_md, breakdown, details, csv_out, jsonl_out = run_inference_job(
        video_path=str(video_path),
        detector_weights="",
        classifier_weights="",
        enable_classifier=False,
        imgsz=640,
        conf=0.35,
        ema_alpha=0.35,
        min_votes=2,
        min_sharpness=0.0,
        min_track_frames=1,
        max_frames=2,
        draw_trails=False,
        device="cpu",
        detector_backend="yolo_obb",
        classifier_backend="mock",
        output_root=tmp_path / "out",
    )
    assert vid_out is None
    assert "ไม่พบไฟล์ Stage 1 weights" in status_md
    assert breakdown == [] and details == []
    assert csv_out is None and jsonl_out is None


def test_download_weights_from_hf_preserves_existing_paths_when_nothing_requested():
    pytest.importorskip("huggingface_hub")

    det_path, clf_path, status = download_weights_from_hf(
        repo_id="owner/repo",
        detector_filename="",
        classifier_filename="",
        hf_token="",
        current_detector_path="local_det.pt",
        current_classifier_path="local_clf.pt",
    )
    assert det_path == "local_det.pt"
    assert clf_path == "local_clf.pt"
    assert "ไม่ได้ระบุชื่อไฟล์" in status


def test_hybrid_default_constants_and_stage1_presets():
    assert DEFAULT_DETECTOR_WEIGHTS.as_posix().endswith(
        "obb/coarse_6cls_v2_mil/weights/best.pt"
    )
    assert DEFAULT_CLASSIFIER_WEIGHTS.as_posix().endswith(
        "classifier/species_convnext_tiny_v3.pt"
    )
    assert DEFAULT_HF_DETECTOR_FILE == "obb/coarse_6cls_v2_mil/best.pt"
    assert DEFAULT_HF_CLASSIFIER_FILE == "classifier/species_convnext_tiny_v3.pt"

    _, hf_default = resolve_stage1_preset(PRESET_HYBRID_DEFAULT)
    _, hf_exp = resolve_stage1_preset(PRESET_V3_EXPERIMENTAL)
    assert hf_default == DEFAULT_HF_DETECTOR_FILE
    assert hf_exp == EXPERIMENTAL_HF_DETECTOR_FILE
    assert hf_exp == "obb/coarse_6cls_v3/best.pt"
