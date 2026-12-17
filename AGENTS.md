---
description: Project-specific guardrails for VehicleDetection-Camo (100% Private HF, Zero Google Drive)
---

# VehicleDetection-Camo — Workspace Rules

## 1. Strict Artifact & Repo Isolation
- **Never use Google Drive (`drive.mount` or `/content/drive`)** anywhere in this repository.
- **Read-Only HF Sources (NEVER upload or overwrite):**
  - `Pokzy/vehicle-detection-obb-processed`
  - `Pokzy/vehicle-detection-phase3-weights`
- **Write Targets ONLY:**
  - `Pokzy/vehicle-detection-camo-data`
  - `Pokzy/vehicle-detection-camo-models`

## 2. Local-Only Files (Never Commit or Push)
- Never commit raw/processed datasets, `.tar`, `.zip`, `.pt`, `.mp4`, `.camo_work/`, or `phase_a_qc/` outputs.
- Keep `docs/handoff/` and `docs/notes/` local-only if created.

## 3. Colab MCP Safety Guardrails
- Never run long GPU jobs (>30s — SAM `hbb2obb`, YOLO training, full video tracking) via `colab-mcp` `run_code_cell`.
- Never call `colab-mcp` `get_cells(..., includeOutputs: true)` on cells with heavy logs or embedded images.
