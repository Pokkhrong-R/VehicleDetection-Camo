from pathlib import Path

import cv2
import numpy as np
import pytest

from vehicle_detection.app import gradio_app as gradio_mod
from vehicle_detection.app.gradio_app import (
    CAMO_DETECTOR_WEIGHTS,
    CAMO_DETECTOR_WEIGHTS_FALLBACK,
    CAMO_HF_DETECTOR_FILE,
    CAMO_HF_REPO,
    DEFAULT_CLASSIFIER_WEIGHTS,
    DEFAULT_DETECTOR_WEIGHTS,
    DEFAULT_HF_CLASSIFIER_FILE,
    DEFAULT_HF_DETECTOR_FILE,
    DEFAULT_HF_REPO,
    EXPERIMENTAL_HF_DETECTOR_FILE,
    PRESET_CAMO_V1,
    PRESET_HYBRID_DEFAULT,
    PRESET_V3_EXPERIMENTAL,
    STAGE1_PRESETS,
    PipelineManager,
    build_demo,
    build_pipeline_overrides,
    download_weights_from_hf,
    resolve_ffmpeg_executable,
    resolve_stage1_preset,
    run_inference_job,
    summarize_tracks_csv,
    switch_stage1_preset,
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


def test_hybrid_default_constants_and_stage1_presets(tmp_path: Path, monkeypatch):
    assert list(STAGE1_PRESETS.keys())[0] == PRESET_HYBRID_DEFAULT
    assert PRESET_CAMO_V1 in STAGE1_PRESETS
    assert DEFAULT_DETECTOR_WEIGHTS.as_posix().endswith(
        "obb/coarse_6cls_v2_mil/weights/best.pt"
    )
    assert CAMO_DETECTOR_WEIGHTS.as_posix().endswith(
        "obb/coarse_6cls_camo_v1/weights/best.pt"
    )
    assert CAMO_DETECTOR_WEIGHTS != DEFAULT_DETECTOR_WEIGHTS
    assert CAMO_DETECTOR_WEIGHTS_FALLBACK != DEFAULT_DETECTOR_WEIGHTS
    assert DEFAULT_CLASSIFIER_WEIGHTS.as_posix().endswith(
        "classifier/species_convnext_tiny_v3.pt"
    )
    assert DEFAULT_HF_REPO == "Pokzy/vehicle-detection-phase3-weights"
    assert CAMO_HF_REPO == "Pokzy/vehicle-detection-camo-models"
    assert DEFAULT_HF_DETECTOR_FILE == "obb/coarse_6cls_v2_mil/best.pt"
    assert CAMO_HF_DETECTOR_FILE == "obb/coarse_6cls_camo_v1/best.pt"
    assert DEFAULT_HF_CLASSIFIER_FILE == "classifier/species_convnext_tiny_v3.pt"

    _, repo_default, hf_default = resolve_stage1_preset(PRESET_HYBRID_DEFAULT)
    _, repo_exp, hf_exp = resolve_stage1_preset(PRESET_V3_EXPERIMENTAL)
    _, repo_camo, hf_camo = resolve_stage1_preset(PRESET_CAMO_V1)
    assert repo_default == DEFAULT_HF_REPO
    assert hf_default == DEFAULT_HF_DETECTOR_FILE
    assert repo_exp == DEFAULT_HF_REPO
    assert hf_exp == EXPERIMENTAL_HF_DETECTOR_FILE
    assert hf_exp == "obb/coarse_6cls_v3/best.pt"
    assert repo_camo == CAMO_HF_REPO
    assert hf_camo == "obb/coarse_6cls_camo_v1/best.pt"

    # Verify fallback local path resolution stays isolated from v2_mil
    fake_primary = tmp_path / "missing" / "best.pt"
    fake_fallback = tmp_path / "camo_work" / "coarse_6cls_camo_v1_final_best.pt"
    fake_fallback.parent.mkdir(parents=True, exist_ok=True)
    fake_fallback.write_bytes(b"camo")
    monkeypatch.setitem(
        STAGE1_PRESETS,
        PRESET_CAMO_V1,
        ((fake_primary, fake_fallback), CAMO_HF_REPO, CAMO_HF_DETECTOR_FILE),
    )
    resolved_local, resolved_repo, resolved_file = resolve_stage1_preset(PRESET_CAMO_V1)
    assert resolved_local == str(fake_fallback)
    assert resolved_repo == CAMO_HF_REPO
    assert resolved_file == CAMO_HF_DETECTOR_FILE


def test_download_weights_from_hf_handles_separate_stage1_and_stage2_repos(
    tmp_path: Path, monkeypatch
):
    hf_hub = pytest.importorskip("huggingface_hub")
    calls = []

    def fake_hf_hub_download(*, repo_id: str, filename: str, token=None):
        calls.append((repo_id, filename, token))
        safe_repo = repo_id.replace("/", "__")
        target = tmp_path / safe_repo / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"weights")
        return str(target)

    monkeypatch.setattr(hf_hub, "hf_hub_download", fake_hf_hub_download)

    v2_det, v2_clf, _ = download_weights_from_hf(
        repo_id=DEFAULT_HF_REPO,
        detector_filename=DEFAULT_HF_DETECTOR_FILE,
        classifier_filename=DEFAULT_HF_CLASSIFIER_FILE,
        hf_token="tok",
        classifier_repo_id=DEFAULT_HF_REPO,
    )
    camo_det, camo_clf, status = download_weights_from_hf(
        repo_id=CAMO_HF_REPO,
        detector_filename=CAMO_HF_DETECTOR_FILE,
        classifier_filename=DEFAULT_HF_CLASSIFIER_FILE,
        hf_token="tok",
        classifier_repo_id=DEFAULT_HF_REPO,
    )

    assert calls[-2] == (CAMO_HF_REPO, CAMO_HF_DETECTOR_FILE, "tok")
    assert calls[-1] == (DEFAULT_HF_REPO, DEFAULT_HF_CLASSIFIER_FILE, "tok")
    # Camo Stage 1 cache path must never collide with or overwrite v2_mil Stage 1
    assert camo_det != v2_det
    assert Path(v2_det).exists() and Path(camo_det).exists()
    assert camo_clf == v2_clf
    assert CAMO_HF_REPO in status and DEFAULT_HF_REPO in status


def test_switch_stage1_preset_unloads_cached_pipeline_and_clears_vram(monkeypatch):
    vram_clears = []
    monkeypatch.setattr(gradio_mod, "release_gpu_memory", lambda: vram_clears.append(True))

    mgr = PipelineManager()
    mgr._pipeline = object()  # simulate loaded GPU pipeline
    mgr._cache_key = ("yolo_obb", "v2_mil.pt")

    _, repo_camo, hf_camo = switch_stage1_preset(PRESET_CAMO_V1, manager=mgr)
    assert mgr._pipeline is None
    assert mgr._cache_key is None
    assert len(vram_clears) == 1
    assert repo_camo == CAMO_HF_REPO
    assert hf_camo == CAMO_HF_DETECTOR_FILE


def test_build_demo_preserves_hybrid_default_and_exposes_camo_preset():
    pytest.importorskip("gradio")
    demo = build_demo()
    config = demo.get_config_file()
    radios = [
        comp["props"]
        for comp in config.get("components", [])
        if comp.get("type") == "radio"
        and comp.get("props", {}).get("label") == "Stage 1 Preset"
    ]
    assert len(radios) == 1
    preset_props = radios[0]
    assert preset_props["value"] == PRESET_HYBRID_DEFAULT
    raw_choices = preset_props["choices"]
    choice_labels = [c[0] if isinstance(c, (list, tuple)) else c for c in raw_choices]
    assert PRESET_HYBRID_DEFAULT in choice_labels
    assert PRESET_V3_EXPERIMENTAL in choice_labels
    assert PRESET_CAMO_V1 in choice_labels
