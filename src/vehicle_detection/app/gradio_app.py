"""Local Gradio Web UI for testing the 2-stage OBB detection & species tracking pipeline.

Optimized for 6GB GPUs (e.g. RTX 3050 Laptop):
- Forces FP16 (`half=True`) on CUDA and runs inside `torch.inference_mode()`.
- Caps Stage 2 crop batch size (`<= 32`).
- Releases GPU VRAM (`del` + `gc.collect()` + `torch.cuda.empty_cache()`) whenever weights
  or device settings change.
- Transcodes tracked MP4 output to H.264 (`libx264` + `yuv420p` + `faststart`) using system
  `ffmpeg` or `imageio-ffmpeg` fallback so browsers play the result without a black screen.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import csv
import gc
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from vehicle_detection.classifier import MAX_CLASSIFIER_BATCH_SIZE
from vehicle_detection.pipeline import VideoPipeline

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "pipeline.yaml"
DEFAULT_DETECTOR_WEIGHTS = (
    REPO_ROOT / "VehicleDetection_Runs" / "obb" / "coarse_6cls_v2_mil" / "weights" / "best.pt"
)
EXPERIMENTAL_DETECTOR_WEIGHTS = (
    REPO_ROOT / "VehicleDetection_Runs" / "obb" / "coarse_6cls_v3" / "weights" / "best.pt"
)
CAMO_DETECTOR_WEIGHTS = (
    REPO_ROOT / "VehicleDetection_Runs" / "obb" / "coarse_6cls_camo_v1" / "weights" / "best.pt"
)
CAMO_DETECTOR_WEIGHTS_FALLBACK = (
    REPO_ROOT / ".camo_work" / "weights" / "coarse_6cls_camo_v1_final_best.pt"
)
DEFAULT_CLASSIFIER_WEIGHTS = (
    REPO_ROOT / "VehicleDetection_Runs" / "classifier" / "species_convnext_tiny_v3.pt"
)
DEFAULT_HF_REPO = "Pokzy/vehicle-detection-phase3-weights"
CAMO_HF_REPO = "Pokzy/vehicle-detection-camo-models"
DEFAULT_HF_DETECTOR_FILE = "obb/coarse_6cls_v2_mil/best.pt"
EXPERIMENTAL_HF_DETECTOR_FILE = "obb/coarse_6cls_v3/best.pt"
CAMO_HF_DETECTOR_FILE = "obb/coarse_6cls_camo_v1/best.pt"
DEFAULT_HF_CLASSIFIER_FILE = "classifier/species_convnext_tiny_v3.pt"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "runs" / "gradio_ui"

PRESET_HYBRID_DEFAULT = "Hybrid Default (Stage 1 v2 + Stage 2 v3)"
PRESET_V3_EXPERIMENTAL = "High-Sensitivity / Experimental (Stage 1 v3 + Stage 2 v3)"
PRESET_CAMO_V1 = "Camo / Wooded Foliage (Stage 1 camo_v1 + Stage 2 v3)"
# Maps preset label -> (candidate_local_paths, hf_detector_repo, hf_detector_filename).
STAGE1_PRESETS: Dict[str, Tuple[Tuple[Path, ...], str, str]] = {
    PRESET_HYBRID_DEFAULT: (
        (DEFAULT_DETECTOR_WEIGHTS,),
        DEFAULT_HF_REPO,
        DEFAULT_HF_DETECTOR_FILE,
    ),
    PRESET_V3_EXPERIMENTAL: (
        (EXPERIMENTAL_DETECTOR_WEIGHTS,),
        DEFAULT_HF_REPO,
        EXPERIMENTAL_HF_DETECTOR_FILE,
    ),
    PRESET_CAMO_V1: (
        (CAMO_DETECTOR_WEIGHTS, CAMO_DETECTOR_WEIGHTS_FALLBACK),
        CAMO_HF_REPO,
        CAMO_HF_DETECTOR_FILE,
    ),
}


def resolve_stage1_preset(preset_name: str) -> Tuple[str, str, str]:
    """Return `(local_detector_path, hf_detector_repo, hf_detector_filename)` for a Stage 1 preset."""
    candidate_paths, hf_repo, hf_filename = STAGE1_PRESETS.get(
        preset_name, STAGE1_PRESETS[PRESET_HYBRID_DEFAULT]
    )
    resolved_local = ""
    for candidate in candidate_paths:
        if candidate.exists():
            resolved_local = str(candidate)
            break
    return resolved_local, hf_repo, hf_filename


def switch_stage1_preset(
    preset_name: str,
    manager: Optional["PipelineManager"] = None,
) -> Tuple[str, str, str]:
    """Unload any cached GPU pipeline (clearing VRAM) and resolve the newly selected preset."""
    if manager is not None:
        manager.clear()
    return resolve_stage1_preset(preset_name)


def _get_torch() -> Any:
    try:
        import torch

        return torch
    except ImportError:
        return None


def release_gpu_memory() -> None:
    """Trigger garbage collection and clear cached CUDA VRAM."""
    gc.collect()
    torch = _get_torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def resolve_ffmpeg_executable() -> Optional[str]:
    """Return path to `ffmpeg`, falling back to `imageio-ffmpeg` bundled binary."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return str(exe)
    except Exception:
        return None
    return None


def transcode_to_h264(input_mp4: Path, output_mp4: Optional[Path] = None) -> Tuple[Path, bool]:
    """Transcode OpenCV `mp4v` video to browser-compatible H.264 (`libx264`).

    Returns `(final_video_path, transcoded_ok)`.
    """
    ffmpeg_exe = resolve_ffmpeg_executable()
    if not ffmpeg_exe or not input_mp4.exists():
        return input_mp4, False

    target = output_mp4 or input_mp4.with_name(f"{input_mp4.stem}_h264.mp4")
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(input_mp4),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(target),
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode == 0 and target.exists() and target.stat().st_size > 0:
            return target, True
    except Exception:
        pass
    return input_mp4, False


def build_pipeline_overrides(
    *,
    detector_weights: str,
    classifier_weights: str,
    enable_classifier: bool = True,
    detector_backend: str = "yolo_obb",
    classifier_backend: str = "timm",
    imgsz: int = 1024,
    conf: float = 0.35,
    iou: float = 0.45,
    ema_alpha: float = 0.35,
    min_votes: int = 2,
    min_sharpness: float = 15.0,
    min_track_frames: int = 3,
    draw_trails: bool = True,
    device: str = "auto",
    classifier_max_batch_size: int = 32,
) -> Dict[str, Any]:
    """Build nested `VideoPipeline.from_config_file` overrides with RTX 3050 6GB guardrails."""
    clf_enabled = bool(enable_classifier)
    resolved_clf_backend = classifier_backend if clf_enabled else "mock"
    if clf_enabled and resolved_clf_backend == "timm" and not classifier_weights.strip():
        clf_enabled = False

    return {
        "detector": {
            "backend": detector_backend,
            "weights": detector_weights.strip(),
            "imgsz": int(imgsz),
            "conf": float(conf),
            "iou": float(iou),
            "device": device,
            "half": True,  # Always use FP16 on CUDA for 6GB VRAM safety
        },
        "classifier": {
            "enabled": clf_enabled,
            "backend": resolved_clf_backend,
            "weights": classifier_weights.strip() or None,
            "min_sharpness": float(min_sharpness),
            "device": device,
            "half": True,
            "max_batch_size": max(
                1, min(MAX_CLASSIFIER_BATCH_SIZE, int(classifier_max_batch_size))
            ),
        },
        "voting": {
            "ema_alpha": float(ema_alpha),
            "min_votes": int(min_votes),
        },
        "output": {
            "save_video": True,
            "save_jsonl": True,
            "save_csv": True,
            "draw_trails": bool(draw_trails),
            "min_track_frames": max(1, int(min_track_frames)),
        },
    }


def summarize_tracks_csv(
    csv_path: Optional[Path],
) -> Tuple[List[List[Any]], List[List[Any]]]:
    """Parse `*_tracks_summary.csv` into `(class_breakdown_rows, track_detail_rows)`."""
    if csv_path is None or not csv_path.exists():
        return [], []

    detail_rows: List[List[Any]] = []
    pair_counts: Counter[Tuple[str, str]] = Counter()

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            coarse = str(row.get("coarse_name") or row.get("coarse_class") or "")
            fine = str(row.get("fine_species", "") or "-")
            locked = str(row.get("species_locked", ""))
            pair_counts[(coarse, fine)] += 1
            detail_rows.append(
                [
                    row.get("track_id", ""),
                    coarse,
                    fine,
                    locked,
                    row.get("species_conf", ""),
                    row.get("frame_count", ""),
                    row.get("first_frame", ""),
                    row.get("last_frame", ""),
                    row.get("max_det_conf", ""),
                ]
            )

    breakdown_rows = [
        [coarse, fine, count]
        for (coarse, fine), count in pair_counts.most_common()
    ]
    return breakdown_rows, detail_rows


class PipelineManager:
    """Caches loaded model weights and cleanly frees CUDA VRAM on reload."""

    def __init__(self, config_path: Path = DEFAULT_CONFIG_PATH) -> None:
        self.config_path = Path(config_path)
        self._cache_key: Optional[Tuple[Any, ...]] = None
        self._pipeline: Optional[VideoPipeline] = None

    def clear(self) -> None:
        if self._pipeline is not None:
            del self._pipeline
            self._pipeline = None
        self._cache_key = None
        release_gpu_memory()

    def get_or_load(self, overrides: Dict[str, Any]) -> VideoPipeline:
        det = overrides["detector"]
        clf = overrides["classifier"]
        key = (
            det["backend"],
            det["weights"],
            det["device"],
            det["half"],
            clf["enabled"],
            clf["backend"],
            clf["weights"],
            clf["device"],
            clf["half"],
            clf["max_batch_size"],
        )

        if self._pipeline is None or self._cache_key != key:
            self.clear()
            self._pipeline = VideoPipeline.from_config_file(
                self.config_path, overrides=overrides
            )
            self._cache_key = key

        pipe = self._pipeline
        # Apply live UI hyperparameters, then reset per-video tracking state.
        for attr, value in (
            ("conf", float(det["conf"])),
            ("iou", float(det["iou"])),
            ("imgsz", int(det["imgsz"])),
        ):
            if hasattr(pipe.detector, attr):
                setattr(pipe.detector, attr, value)
        pipe.detector.reset_tracker()

        pipe.min_sharpness = float(clf["min_sharpness"])
        pipe.draw_trails = bool(overrides["output"]["draw_trails"])
        pipe.min_track_frames = int(overrides["output"]["min_track_frames"])
        pipe.reset_tracking_state(
            ema_alpha=float(overrides["voting"]["ema_alpha"]),
            min_votes=int(overrides["voting"]["min_votes"]),
        )
        return pipe


def _normalize_video_path(value: Any) -> Optional[str]:
    """Normalize Gradio `gr.Video` input values to a local file path string."""
    if value is None:
        return None
    if isinstance(value, (str, Path)):
        return str(value)
    if isinstance(value, dict):
        for key in ("video", "path", "name"):
            candidate = value.get(key)
            if candidate:
                return str(candidate)
        return None
    name = getattr(value, "name", None)
    return str(name) if name else None


def run_inference_job(
    *,
    video_path: Any,
    detector_weights: str,
    classifier_weights: str,
    enable_classifier: bool,
    imgsz: int,
    conf: float,
    ema_alpha: float,
    min_votes: int,
    min_sharpness: float,
    min_track_frames: int,
    max_frames: int,
    draw_trails: bool,
    device: str = "auto",
    detector_backend: str = "yolo_obb",
    classifier_backend: str = "timm",
    classifier_max_batch_size: int = MAX_CLASSIFIER_BATCH_SIZE,
    manager: Optional[PipelineManager] = None,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
) -> Tuple[Optional[str], str, List[List[Any]], List[List[Any]], Optional[str], Optional[str]]:
    """Run end-to-end tracking on one uploaded video and return UI outputs."""
    normalized_path = _normalize_video_path(video_path)
    if not normalized_path:
        return None, "กรุณาอัปโหลดคลิปวิดีโอก่อนเริ่มทดสอบครับ", [], [], None, None

    src_path = Path(normalized_path)
    if not src_path.exists():
        return None, f"ไม่พบไฟล์วิดีโอ: `{src_path}`", [], [], None, None

    if detector_backend == "yolo_obb" and (
        not detector_weights.strip() or not Path(detector_weights).exists()
    ):
        return (
            None,
            f"ไม่พบไฟล์ Stage 1 weights: `{detector_weights}`",
            [],
            [],
            None,
            None,
        )

    if (
        enable_classifier
        and classifier_backend == "timm"
        and classifier_weights.strip()
        and not Path(classifier_weights).exists()
    ):
        return (
            None,
            f"ไม่พบไฟล์ Stage 2 classifier weights: `{classifier_weights}`",
            [],
            [],
            None,
            None,
        )

    overrides = build_pipeline_overrides(
        detector_weights=detector_weights,
        classifier_weights=classifier_weights,
        enable_classifier=enable_classifier,
        detector_backend=detector_backend,
        classifier_backend=classifier_backend,
        imgsz=imgsz,
        conf=conf,
        ema_alpha=ema_alpha,
        min_votes=min_votes,
        min_sharpness=min_sharpness,
        min_track_frames=min_track_frames,
        draw_trails=draw_trails,
        device=device,
        classifier_max_batch_size=classifier_max_batch_size,
    )

    mgr = manager or PipelineManager()
    run_dir = Path(tempfile.mkdtemp(prefix="run_", dir=_ensure_dir(output_root)))
    cap_frames = int(max_frames) if int(max_frames) > 0 else None

    torch = _get_torch()
    inf_ctx = torch.inference_mode() if torch is not None else nullcontext()

    try:
        pipeline = mgr.get_or_load(overrides)
        with inf_ctx:
            summary = pipeline.run_video(
                source_path=src_path,
                output_dir=run_dir,
                max_frames=cap_frames,
            )
    except Exception as exc:
        # Drop the cached pipeline so the next run reloads clean weights.
        mgr.clear()
        return (
            None,
            f"### เกิดข้อผิดพลาด\n`{type(exc).__name__}: {exc}`",
            [],
            [],
            None,
            None,
        )
    finally:
        release_gpu_memory()

    video_out: Optional[Path] = summary.video_output
    h264_ok = False
    if video_out is not None and video_out.exists():
        video_out, h264_ok = transcode_to_h264(video_out)

    breakdown_rows, detail_rows = summarize_tracks_csv(summary.csv_output)

    device_label = "CPU"
    if torch is not None and torch.cuda.is_available() and device != "cpu":
        device_label = f"CUDA FP16 ({torch.cuda.get_device_name(0)})"

    codec_note = "H.264 (browser-ready)" if h264_ok else "mp4v (fallback — download if player fails)"
    status_md = (
        f"### ผลลัพธ์การทดสอบ (`{src_path.name}`)\n"
        f"- **Device:** `{device_label}`\n"
        f"- **Frames:** `{summary.total_frames}` | **Unique Tracks:** `{summary.unique_tracks}` "
        f"| **Avg FPS:** `{summary.avg_fps:.2f}`\n"
        f"- **Video Codec:** `{codec_note}`"
    )

    return (
        str(video_out) if video_out else None,
        status_md,
        breakdown_rows,
        detail_rows,
        str(summary.csv_output) if summary.csv_output else None,
        str(summary.jsonl_output) if summary.jsonl_output else None,
    )


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def download_weights_from_hf(
    repo_id: str,
    detector_filename: str,
    classifier_filename: str,
    hf_token: str,
    current_detector_path: str = "",
    current_classifier_path: str = "",
    classifier_repo_id: Optional[str] = None,
) -> Tuple[str, str, str]:
    """Download Stage 1 & Stage 2 weights from Private HF Hub into repo-isolated local cache.

    `hf_hub_download` namespaces files per `(repo_id, revision, filename)`, ensuring Stage 1
    weights from different repos (e.g. `camo_v1` vs `v2_mil`) never overwrite each other.
    Existing local paths are preserved when a download is skipped or fails.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return (
            current_detector_path,
            current_classifier_path,
            "ไม่พบ `huggingface_hub` — กรุณาติดตั้งก่อนครับ",
        )

    token = hf_token.strip() or os.environ.get("HF_TOKEN") or None
    det_repo = repo_id.strip()
    clf_repo = (classifier_repo_id or "").strip() or det_repo
    det_path = current_detector_path
    clf_path = current_classifier_path
    msgs: List[str] = []

    try:
        if detector_filename.strip():
            det_path = hf_hub_download(
                repo_id=det_repo,
                filename=detector_filename.strip(),
                token=token,
            )
            msgs.append(f"Stage 1 ({det_repo}): `{det_path}`")
        if classifier_filename.strip():
            clf_path = hf_hub_download(
                repo_id=clf_repo,
                filename=classifier_filename.strip(),
                token=token,
            )
            msgs.append(f"Stage 2 ({clf_repo}): `{clf_path}`")
        if not msgs:
            return det_path, clf_path, "ไม่ได้ระบุชื่อไฟล์ weights ที่ต้องการดาวน์โหลด"
        return det_path, clf_path, "ดาวน์โหลดสำเร็จ:\n- " + "\n- ".join(msgs)
    except Exception as exc:
        return det_path, clf_path, f"ดาวน์โหลดไม่สำเร็จ: `{exc}`"


def build_demo(config_path: Path = DEFAULT_CONFIG_PATH) -> Any:
    """Build and return the Gradio Blocks application."""
    import gradio as gr

    manager = PipelineManager(config_path=config_path)
    default_det = str(DEFAULT_DETECTOR_WEIGHTS) if DEFAULT_DETECTOR_WEIGHTS.exists() else ""
    default_clf = str(DEFAULT_CLASSIFIER_WEIGHTS) if DEFAULT_CLASSIFIER_WEIGHTS.exists() else ""

    torch = _get_torch()
    cuda_available = torch is not None and torch.cuda.is_available()
    device_choices = ["auto", "cpu"]
    if cuda_available:
        device_choices.insert(1, "cuda:0")
    hw_badge = (
        f"CUDA Ready: **{torch.cuda.get_device_name(0)}** (FP16 Enabled)"
        if cuda_available
        else "CPU Mode (No CUDA GPU detected)"
    )

    with gr.Blocks(title="VehicleDetection — Local Drone Video Evaluator") as demo:
        gr.Markdown(
            "# VehicleDetection — Local 2-Stage OBB & Species Evaluator\n"
            f"อัปโหลดคลิปโดรนเพื่อทดสอบ Stage 1 (`YOLO11-OBB`) + Stage 2 (`ConvNeXt-Tiny` + EMA Voting) "
            f"บนเครื่อง Local ได้ทันที | {hw_badge}"
        )

        with gr.Row():
            with gr.Column(scale=1):
                video_input = gr.Video(label="1. อัปโหลดคลิปโดรน (MP4 / MOV / AVI)")
                run_btn = gr.Button("Run 2-Stage Tracking", variant="primary")
                clear_vram_btn = gr.Button("Unload Models & Clear VRAM", variant="secondary")

                with gr.Accordion("2. Model Weights (Local / HF Hub)", open=True):
                    preset_radio = gr.Radio(
                        choices=list(STAGE1_PRESETS.keys()),
                        value=PRESET_HYBRID_DEFAULT,
                        label="Stage 1 Preset",
                    )
                    det_weights = gr.Textbox(
                        label="Stage 1 OBB Weights (.pt)",
                        value=default_det,
                        placeholder="Path to best.pt",
                    )
                    clf_weights = gr.Textbox(
                        label="Stage 2 Classifier Weights (.pt)",
                        value=default_clf,
                        placeholder="Path to species_convnext_tiny_v3.pt",
                    )
                    enable_clf = gr.Checkbox(
                        label="Enable Stage 2 Species Classifier (ConvNeXt-Tiny)",
                        value=bool(default_clf),
                    )
                    device_radio = gr.Radio(
                        choices=device_choices,
                        value="auto",
                        label="Inference Device",
                    )

                with gr.Accordion("3. Download Weights from Private HF Hub", open=False):
                    hf_repo = gr.Textbox(
                        label="Stage 1 HF Model Repo ID", value=DEFAULT_HF_REPO
                    )
                    hf_det_file = gr.Textbox(
                        label="Stage 1 Filename in Repo", value=DEFAULT_HF_DETECTOR_FILE
                    )
                    hf_clf_repo = gr.Textbox(
                        label="Stage 2 HF Model Repo ID", value=DEFAULT_HF_REPO
                    )
                    hf_clf_file = gr.Textbox(
                        label="Stage 2 Filename in Repo", value=DEFAULT_HF_CLASSIFIER_FILE
                    )
                    hf_token = gr.Textbox(
                        label="HF Token (เว้นว่างเพื่อใช้ env HF_TOKEN)",
                        type="password",
                        value="",
                    )
                    hf_btn = gr.Button("Download & Fill Weight Paths")
                    hf_status = gr.Markdown("")

                with gr.Accordion("4. Pipeline Hyperparameters", open=True):
                    imgsz = gr.Radio(
                        choices=[640, 1024, 1280],
                        value=1024,
                        label="Detector imgsz",
                    )
                    conf = gr.Slider(0.10, 0.85, value=0.35, step=0.05, label="Detector conf")
                    ema_alpha = gr.Slider(0.10, 0.80, value=0.35, step=0.05, label="Voting ema_alpha")
                    min_votes = gr.Slider(1, 5, value=2, step=1, label="Voting min_votes")
                    min_sharpness = gr.Slider(
                        0.0, 50.0, value=15.0, step=1.0, label="Crop min_sharpness"
                    )
                    min_track_frames = gr.Slider(
                        1, 10, value=3, step=1, label="CSV min_track_frames"
                    )
                    max_frames = gr.Number(
                        value=0,
                        precision=0,
                        label="Max Frames (0 = รันทั้งคลิป)",
                    )
                    draw_trails = gr.Checkbox(value=True, label="Draw Track Trails")

            with gr.Column(scale=2):
                video_output = gr.Video(label="Tracked Video Output (H.264)")
                status_md = gr.Markdown("พร้อมทดสอบ — เลือกคลิปวิดีโอแล้วกด **Run 2-Stage Tracking**")
                breakdown_df = gr.Dataframe(
                    headers=["Coarse Class", "Fine Species", "Track Count"],
                    label="Summary by Class / Species",
                    interactive=False,
                )
                tracks_df = gr.Dataframe(
                    headers=[
                        "track_id",
                        "coarse_class",
                        "fine_species",
                        "locked",
                        "species_conf",
                        "frame_count",
                        "first_frame",
                        "last_frame",
                        "max_det_conf",
                    ],
                    label="Per-Track Details (from CSV)",
                    interactive=False,
                )
                with gr.Row():
                    csv_file = gr.File(label="Download Tracks Summary (.csv)")
                    jsonl_file = gr.File(label="Download Frame Detections (.jsonl)")

        def _on_run(
            vid: Optional[str],
            d_w: str,
            c_w: str,
            use_c: bool,
            sz: int,
            cf: float,
            alpha: float,
            votes: int,
            sharp: float,
            min_f: int,
            max_f: int,
            trails: bool,
            dev: str,
        ) -> Any:
            return run_inference_job(
                video_path=vid,
                detector_weights=d_w,
                classifier_weights=c_w,
                enable_classifier=use_c,
                imgsz=int(sz),
                conf=float(cf),
                ema_alpha=float(alpha),
                min_votes=int(votes),
                min_sharpness=float(sharp),
                min_track_frames=int(min_f),
                max_frames=int(max_f or 0),
                draw_trails=bool(trails),
                device=dev,
                manager=manager,
            )

        def _on_clear_vram() -> str:
            manager.clear()
            return "เคลียร์โมเดลและ GPU VRAM เรียบร้อยแล้วครับ"

        run_btn.click(
            fn=_on_run,
            inputs=[
                video_input,
                det_weights,
                clf_weights,
                enable_clf,
                imgsz,
                conf,
                ema_alpha,
                min_votes,
                min_sharpness,
                min_track_frames,
                max_frames,
                draw_trails,
                device_radio,
            ],
            outputs=[
                video_output,
                status_md,
                breakdown_df,
                tracks_df,
                csv_file,
                jsonl_file,
            ],
        )
        def _on_preset_change(preset_name: str) -> Tuple[str, str, str]:
            return switch_stage1_preset(preset_name, manager=manager)

        clear_vram_btn.click(fn=_on_clear_vram, inputs=[], outputs=[status_md])
        preset_radio.change(
            fn=_on_preset_change,
            inputs=[preset_radio],
            outputs=[det_weights, hf_repo, hf_det_file],
        )
        hf_btn.click(
            fn=download_weights_from_hf,
            inputs=[
                hf_repo,
                hf_det_file,
                hf_clf_file,
                hf_token,
                det_weights,
                clf_weights,
                hf_clf_repo,
            ],
            outputs=[det_weights, clf_weights, hf_status],
        )

    demo.queue(default_concurrency_limit=1)
    return demo


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vehicle-ui",
        description="Launch local Gradio Web UI for VehicleDetection.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Server port (default: 7860).")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to pipeline.yaml configuration.",
    )
    args = parser.parse_args(argv)

    demo = build_demo(config_path=args.config)
    demo.launch(server_name=args.host, server_port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
