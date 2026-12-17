# VehicleDetection-Camo

Standalone experimentation repository forked from `VehicleDetection` to develop and evaluate **Stage 1 `coarse_6cls_camo_v1`** — a YOLO11-OBB detector specialized for **camouflaged military vehicles partially occluded under trees and foliage**.

## Repo & Artifact Isolation Rules (100% Private HF — Zero Google Drive)

- **No Google Drive (`drive.mount`) anywhere** in this repository. All temporary compute uses local VM storage (`/content/camo_work/` on Colab or `/tmp/work/` on Kaggle) and syncs artifacts strictly to Private Hugging Face Hub.
- **Write Targets (exclusive to this project):**
  - GitHub: `https://github.com/Pokkhrong-R/VehicleDetection-Camo.git`
  - Private HF Dataset: `Pokzy/vehicle-detection-camo-data` (`phase_a_qc/`, `hbb2obb_checkpoints/`, `processed_obb_camo.tar`)
  - Private HF Model: `Pokzy/vehicle-detection-camo-models` (`obb/coarse_6cls_camo_v1/{last,best}.pt`)
- **Read-Only Sources (never overwritten — enforced by upload guard):**
  - HF Dataset (`v2` base + `test_v2_locked` 470 images): `Pokzy/vehicle-detection-obb-processed` (`processed_obb.tar`)
  - HF Model (`v2` Stage 1 base weights for fine-tuning): `Pokzy/vehicle-detection-phase3-weights` (`obb/coarse_6cls_v2_mil/best.pt`)

## Workflow Overview (`notebooks/camo_workbench.ipynb`)

1. **Phase A (CPU-Only — Data Discovery & QC):**
   - Pulls 5 candidate datasets (`ul://` Ultralytics Platform + Kaggle) into `<workdir>/raw/`.
   - Reads clean `v2` snapshot (`processed_obb.tar`) from `Pokzy/vehicle-detection-obb-processed` (read-only) and verifies `test_v2_locked` (470 images).
   - Generates `camo_inspection_report.json`, 16-image (4x4) raw contact sheets per dataset (`OBB` & `HBB`), and `camo_phash_overlap_report.json` against `mv_detection_fecl`, `mil_det`, and all 470 `test_v2_locked` images.
   - Uploads all QC outputs to `Pokzy/vehicle-detection-camo-data/phase_a_qc/`.
2. **Phase B (GPU L4 / T4x2 — Run After Phase A Approval):**
   - Resumable SAM `hbb2obb` with HF checkpoint sync, train-only foliage occlusion augmentation scaffold, `processed_obb_camo.tar` assembly with `test_v2_locked` (470) protection, and fine-tuning `coarse_6cls_camo_v1` with 10-epoch HF checkpoint sync.

## Local Development & Tests

```bash
pip install -e ".[dev,data]"
pytest -q
```
