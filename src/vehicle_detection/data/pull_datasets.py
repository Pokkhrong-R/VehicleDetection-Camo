"""Pull multi-source aerial & military datasets onto local VM storage and sync via Private HF Hub.

Supports:
- Ultralytics Platform (`ul://user/datasets/slug`) -> YOLO layout (`images/`, `labels/`, `data.yaml`)
- Kaggle (`kagglehub` with public HTTP zip fallback)
- Hugging Face Datasets (`snapshot_download` with optional Kaggle fallback)
- Roboflow (auto-latest version)
- VEDAI direct URLs

Zero Google Drive dependency: auto-detects Colab (`/content/camo_work`) vs Kaggle (`/tmp/work`)
and enforces a Read-Only guard preventing uploads to legacy HF repositories.
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import tarfile
from pathlib import Path
from typing import Any, Coroutine, Dict, List, Optional, TypeVar
from urllib.request import urlretrieve

import yaml

T = TypeVar("T")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Read-only legacy repositories that MUST NEVER be overwritten by upload helpers.
READ_ONLY_HF_REPOS = frozenset(
    {
        "pokzy/vehicle-detection-obb-processed",
        "pokzy/vehicle-detection-phase3-weights",
    }
)


def detect_runtime_platform() -> str:
    """Detect current compute platform: 'colab', 'kaggle', or 'local'."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").is_dir():
        return "kaggle"
    if (
        os.environ.get("COLAB_RELEASE_TAG")
        or os.environ.get("COLAB_GPU")
        or Path("/content").is_dir()
    ):
        return "colab"
    return "local"


def detect_workdir(override: Optional[Path] = None) -> Path:
    """Return local ephemeral scratch root (never Google Drive).

    - Colab:  `/content/camo_work`
    - Kaggle: `/tmp/work`
    - Local:  `./.camo_work` (or `$CAMO_WORKDIR` if set)
    """
    if override is not None:
        return Path(override)
    env_dir = os.environ.get("CAMO_WORKDIR")
    if env_dir:
        return Path(env_dir)
    platform = detect_runtime_platform()
    if platform == "kaggle":
        return Path("/tmp/work")
    if platform == "colab":
        return Path("/content/camo_work")
    return Path.cwd() / ".camo_work"


def _get_secret(env_name: str) -> Optional[str]:
    """Read an API token automatically from env var, Colab Secrets, or Kaggle Secrets."""
    val = os.environ.get(env_name)
    if val and val.strip():
        return val.strip()

    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        secret = userdata.get(env_name)
        if secret and str(secret).strip():
            return str(secret).strip()
    except Exception:
        pass

    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        secret = UserSecretsClient().get_secret(env_name)
        if secret and str(secret).strip():
            return str(secret).strip()
    except Exception:
        pass

    return None


def _assert_writable_hf_repo(repo_id: str) -> None:
    """Fail fast if code attempts to upload to a read-only legacy HF repository."""
    normalized = str(repo_id).strip().lower()
    if not normalized:
        raise ValueError("HF repo_id must be non-empty.")
    if normalized in READ_ONLY_HF_REPOS:
        raise ValueError(
            f"Refusing to upload to Read-Only HF repository '{repo_id}'. "
            "Use 'Pokzy/vehicle-detection-camo-data' or 'Pokzy/vehicle-detection-camo-models' instead."
        )


def _run_async_coro(coro: Coroutine[Any, Any, T]) -> T:
    """Run an async coroutine safely from both sync CLIs and running Jupyter/Colab/Kaggle event loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _has_existing_yolo_dataset(target_dir: Path) -> bool:
    if not (target_dir / "data.yaml").is_file():
        return False
    images_dir = target_dir / "images"
    if not images_dir.is_dir():
        return False
    return any(p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in images_dir.rglob("*"))


def _normalize_ul_dataset_dir(converted_dir: Path, target_dir: Path) -> Path:
    """Place converted Ultralytics YOLO files (`images/`, `labels/`, `data.yaml`) directly in target_dir."""
    if target_dir.is_symlink():
        target_dir.unlink()
    elif target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    for item in converted_dir.iterdir():
        if item.name.startswith(".") and item.suffix in {".cache", ".lock"}:
            continue
        dst = target_dir / item.name
        shutil.move(str(item), str(dst))

    # Ensure images/, labels/, and data.yaml exist at top level of target_dir
    (target_dir / "images").mkdir(parents=True, exist_ok=True)
    (target_dir / "labels").mkdir(parents=True, exist_ok=True)

    yaml_path = target_dir / "data.yaml"
    if not yaml_path.is_file():
        alt_yamls = sorted(
            p for p in target_dir.glob("*.yaml") if p.is_file()
        ) + sorted(p for p in target_dir.glob("*.yml") if p.is_file())
        if alt_yamls:
            shutil.copy2(alt_yamls[0], yaml_path)
        else:
            raise FileNotFoundError(
                f"Ultralytics conversion produced no data.yaml under {converted_dir}"
            )

    try:
        cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        if isinstance(cfg, dict):
            cfg["path"] = str(target_dir.resolve().as_posix())
            yaml_path.write_text(
                yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
    except (OSError, yaml.YAMLError):
        pass

    return target_dir


def _pull_ultralytics(src: Dict[str, Any], target_dir: Path) -> Path:
    """Pull an Ultralytics Platform dataset (`ul://user/datasets/slug`) into YOLO layout."""
    ul_uri = str(src.get("ul_uri") or src.get("uri") or "").strip()
    if not ul_uri.lower().startswith("ul://"):
        raise ValueError(
            f"Source '{src.get('name', '?')}' requires a valid 'ul_uri' starting with 'ul://', got: {ul_uri!r}"
        )

    if _has_existing_yolo_dataset(target_dir) and not src.get("force", False):
        print(f"[SKIP] {src['name']}: already present in {target_dir}")
        return target_dir

    api_key = _get_secret("ULTRALYTICS_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ULTRALYTICS_API_KEY not found in environment, Colab Secrets, or Kaggle Secrets. "
            "Set ULTRALYTICS_API_KEY before pulling Ultralytics Platform ('ul://') datasets."
        )
    os.environ["ULTRALYTICS_API_KEY"] = api_key

    try:
        from ultralytics.data.converter import convert_ndjson_to_yolo  # type: ignore[import-not-found]
    except Exception as exc:
        raise RuntimeError(
            "ultralytics>=8.4.0 with `convert_ndjson_to_yolo` is required for `ul://` datasets. "
            "Install/upgrade with: pip install -U ultralytics aiohttp httpx"
        ) from exc

    staging_dir = target_dir.parent / f".{target_dir.name}_ul_stage"
    if staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)
    staging_dir.mkdir(parents=True, exist_ok=True)

    print(f"[PULL] {src['name']}: downloading Ultralytics Platform dataset '{ul_uri}'...")
    try:
        result_path = Path(
            _run_async_coro(
                convert_ndjson_to_yolo(
                    ul_uri,
                    output_path=staging_dir,
                )
            )
        )
        converted_dir = result_path.parent if result_path.is_file() else result_path
        if not converted_dir.is_dir():
            raise FileNotFoundError(
                f"Ultralytics converter did not return an existing dataset directory: {result_path}"
            )
        return _normalize_ul_dataset_dir(converted_dir, target_dir)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def _pull_vedai(src: Dict[str, Any], target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    if list(target_dir.rglob("*_co.png")):
        print(f"[SKIP] {src['name']}: already present in {target_dir}")
        return target_dir

    urls = src["urls"]
    ann_tar = target_dir / "Annotations512.tar"
    print(f"[PULL] {src['name']}: downloading VEDAI annotations...")
    urlretrieve(urls["annotations"], ann_tar)
    with tarfile.open(ann_tar, "r") as tf:
        tf.extractall(target_dir)
    ann_tar.unlink(missing_ok=True)

    parts: List[Path] = []
    for idx, part_url in enumerate(urls["images_parts"], start=1):
        part_path = target_dir / f"Vehicules512.tar.{idx:03d}"
        print(f"[PULL] {src['name']}: downloading image part {idx}/{len(urls['images_parts'])}...")
        urlretrieve(part_url, part_path)
        parts.append(part_path)

    combined_tar = target_dir / "Vehicules512_combined.tar"
    with open(combined_tar, "wb") as out_f:
        for part_path in parts:
            with open(part_path, "rb") as in_f:
                shutil.copyfileobj(in_f, out_f)
            part_path.unlink(missing_ok=True)

    with tarfile.open(combined_tar, "r") as tf:
        tf.extractall(target_dir)
    combined_tar.unlink(missing_ok=True)
    return target_dir


def _download_kaggle_zip(slug: str, target_dir: Path) -> None:
    """Download a public Kaggle dataset via the unauthenticated HTTP API (zip)."""
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    archive = target_dir.parent / f".{target_dir.name}_kaggle.zip"
    url = f"https://www.kaggle.com/api/v1/datasets/download/{slug}"
    print(f"[PULL] {slug}: falling back to direct HTTP download ({url})...")
    try:
        urlretrieve(url, archive)
        shutil.unpack_archive(str(archive), str(target_dir))
    finally:
        archive.unlink(missing_ok=True)


def _pull_kaggle(slug: str, target_dir: Path, name: str) -> Path:
    print(f"[PULL] {name}: downloading Kaggle dataset '{slug}'...")
    cache_path: Optional[Path] = None
    try:
        import kagglehub  # type: ignore[import-not-found]

        cache_path = Path(kagglehub.dataset_download(slug))
    except Exception as exc:  # missing credentials / no network / kagglehub API change
        print(f"[WARN] kagglehub failed for '{slug}' ({exc}); retrying via direct HTTP API.")

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    if target_dir.is_symlink():
        target_dir.unlink()
    elif target_dir.exists():
        shutil.rmtree(target_dir)

    if cache_path is not None:
        try:
            os.symlink(cache_path.resolve(), target_dir)
        except OSError:
            shutil.copytree(cache_path, target_dir)
        return target_dir

    _download_kaggle_zip(slug, target_dir)
    return target_dir


def _pull_huggingface(src: Dict[str, Any], target_dir: Path) -> Path:
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    repo_id = src["repo_id"]
    token = _get_secret("HF_TOKEN")
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[PULL] {src['name']}: downloading Hugging Face dataset '{repo_id}'...")
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(target_dir),
            token=token,
        )
        # Extract any top-level zip archives inside the snapshot
        for archive in list(target_dir.rglob("*.zip")):
            shutil.unpack_archive(str(archive), str(archive.parent))
            archive.unlink(missing_ok=True)
        return target_dir
    except Exception as exc:
        fallback_slug = src.get("fallback_kaggle_slug")
        if fallback_slug:
            print(f"[WARN] HF pull failed ({exc}); falling back to Kaggle '{fallback_slug}'")
            return _pull_kaggle(fallback_slug, target_dir, src["name"])
        raise


def _pull_roboflow(src: Dict[str, Any], target_dir: Path) -> Path:
    from roboflow import Roboflow  # type: ignore[import-not-found]

    api_key = _get_secret("ROBOFLOW_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ROBOFLOW_API_KEY not found in environment, Colab Secrets, or Kaggle Secrets. "
            "Add ROBOFLOW_API_KEY before pulling Roboflow datasets."
        )

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(src["workspace"]).project(src["project"])

    req_version = src.get("version", "latest")
    if str(req_version).lower() == "latest":
        versions = project.versions()
        if not versions:
            raise RuntimeError(f"No exported versions found for {src['workspace']}/{src['project']}")
        version_num = max(int(v.version) for v in versions)
    else:
        version_num = int(req_version)

    fmt = str(src.get("export_format", "yolov8"))
    print(
        f"[PULL] {src['name']}: Roboflow {src['workspace']}/{src['project']} "
        f"v{version_num} (format={fmt})..."
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        project.version(version_num).download(fmt, location=str(target_dir), overwrite=True)
    except Exception as exc:
        if fmt != "yolov8":
            print(f"[WARN] Format '{fmt}' failed ({exc}); retrying with 'yolov8'")
            project.version(version_num).download("yolov8", location=str(target_dir), overwrite=True)
        else:
            raise
    return target_dir


def pull_all_datasets(
    config_path: Path,
    raw_root_override: Optional[Path] = None,
    only_sources: Optional[List[str]] = None,
    raise_on_error: bool = False,
) -> Dict[str, Path]:
    """Pull all enabled sources defined in configs/datasets_camo.yaml."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_root = raw_root_override or Path(cfg["workspace"]["raw_root"])
    raw_root.mkdir(parents=True, exist_ok=True)
    pulled: Dict[str, Path] = {}

    for src in cfg.get("sources", []):
        name = str(src["name"])
        if not src.get("enabled", True):
            continue
        if only_sources and name not in only_sources:
            continue

        target_dir = raw_root / name
        provider = str(src["provider"]).lower()
        try:
            if provider == "vedai_url":
                pulled[name] = _pull_vedai(src, target_dir)
            elif provider == "huggingface":
                pulled[name] = _pull_huggingface(src, target_dir)
            elif provider == "kaggle":
                pulled[name] = _pull_kaggle(src["kaggle_slug"], target_dir, name)
            elif provider == "roboflow":
                pulled[name] = _pull_roboflow(src, target_dir)
            elif provider in {"ultralytics", "ul", "ultralytics_platform"}:
                pulled[name] = _pull_ultralytics(src, target_dir)
            else:
                raise ValueError(f"Unsupported dataset provider: {provider}")
            print(f"[OK] {name} -> {pulled[name]}")
        except Exception as exc:
            print(f"[ERROR] Failed to pull '{name}': {exc}")
            if raise_on_error:
                raise

    return pulled


def upload_archive_to_hf(
    processed_root: Path,
    repo_id: str,
    archive_name: str = "processed_obb_camo.tar",
    private: bool = True,
    token_env: str = "HF_TOKEN",
) -> str:
    """Pack a processed dataset directory into a fast-extract .tar and upload to Private HF Dataset."""
    _assert_writable_hf_repo(repo_id)
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    token = _get_secret(token_env)
    if not token:
        raise RuntimeError(f"{token_env} not found in environment, Colab Secrets, or Kaggle Secrets.")

    archive_path = processed_root.parent / archive_name
    print(f"[PACK] Creating {archive_path} from {processed_root} (uncompressed tar for fast I/O)...")
    with tarfile.open(archive_path, "w") as tf:
        tf.add(processed_root, arcname=processed_root.name)

    size_mb = archive_path.stat().st_size / (1024 * 1024)
    print(f"[UPLOAD] Uploading {archive_name} ({size_mb:.1f} MB) to HF Dataset '{repo_id}' (private={private})...")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(archive_path),
        path_in_repo=archive_name,
        repo_id=repo_id,
        repo_type="dataset",
    )
    print(f"[DONE] Uploaded to https://huggingface.co/datasets/{repo_id}")
    return f"https://huggingface.co/datasets/{repo_id}"


def upload_file_to_hf(
    local_path: Path,
    repo_id: str,
    path_in_repo: str,
    repo_type: str = "dataset",
    private: bool = True,
    token_env: str = "HF_TOKEN",
    commit_message: Optional[str] = None,
) -> str:
    """Upload a single file to a writable Private HF Dataset or Model repository."""
    _assert_writable_hf_repo(repo_id)
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    local_path = Path(local_path)
    if not local_path.is_file():
        raise FileNotFoundError(f"File to upload not found: {local_path}")

    token = _get_secret(token_env)
    if not token:
        raise RuntimeError(f"{token_env} not found in environment, Colab Secrets, or Kaggle Secrets.")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=commit_message,
    )
    prefix = "datasets/" if repo_type == "dataset" else ""
    url = f"https://huggingface.co/{prefix}{repo_id}"
    print(f"[UPLOAD] {local_path.name} -> {repo_id}/{path_in_repo}")
    return url


def upload_folder_to_hf(
    folder_path: Path,
    repo_id: str,
    path_in_repo: str = "",
    repo_type: str = "dataset",
    private: bool = True,
    token_env: str = "HF_TOKEN",
    commit_message: Optional[str] = None,
) -> str:
    """Upload a local directory to a writable Private HF Dataset or Model repository."""
    _assert_writable_hf_repo(repo_id)
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    folder_path = Path(folder_path)
    if not folder_path.is_dir():
        raise FileNotFoundError(f"Folder to upload not found: {folder_path}")

    token = _get_secret(token_env)
    if not token:
        raise RuntimeError(f"{token_env} not found in environment, Colab Secrets, or Kaggle Secrets.")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(folder_path),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=commit_message,
    )
    prefix = "datasets/" if repo_type == "dataset" else ""
    url = f"https://huggingface.co/{prefix}{repo_id}"
    print(f"[UPLOAD] {folder_path} -> {repo_id}/{path_in_repo or '.'}")
    return url


def download_archive_from_hf(
    repo_id: str,
    dest_parent: Path,
    archive_name: str = "processed_obb.tar",
    token_env: str = "HF_TOKEN",
) -> Path:
    """Fast-pull a processed dataset .tar archive from Private HF Dataset into dest_parent."""
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    token = _get_secret(token_env)
    dest_parent = Path(dest_parent)
    dest_parent.mkdir(parents=True, exist_ok=True)
    print(f"[PULL-HF] Downloading {archive_name} from {repo_id}...")
    tar_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=archive_name,
            repo_type="dataset",
            token=token,
            local_dir=str(dest_parent),
        )
    )
    print(f"[EXTRACT] Unpacking {tar_path} into {dest_parent}...")
    top_dirs: set[str] = set()
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            parts = Path(member.name).parts
            if parts and parts[0] not in {".", ".."}:
                top_dirs.add(parts[0])
        tf.extractall(dest_parent)
    tar_path.unlink(missing_ok=True)

    if len(top_dirs) == 1:
        extracted = dest_parent / next(iter(top_dirs))
        if extracted.is_dir():
            return extracted
    fallback = dest_parent / Path(archive_name).stem
    if fallback.is_dir():
        return fallback
    return dest_parent / "processed_obb"


def download_file_from_hf(
    repo_id: str,
    filename: str,
    dest_dir: Path,
    repo_type: str = "model",
    fallback_filename: Optional[str] = None,
    token_env: str = "HF_TOKEN",
) -> Path:
    """Download a single artifact (e.g. Read-Only v2 base weights) from Private HF Hub."""
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    token = _get_secret(token_env)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        local = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type=repo_type,
            token=token,
            local_dir=str(dest_dir),
        )
        return Path(local)
    except Exception:
        if fallback_filename:
            print(
                f"[WARN] '{filename}' not found in {repo_id}; retrying with '{fallback_filename}'..."
            )
            local = hf_hub_download(
                repo_id=repo_id,
                filename=fallback_filename,
                repo_type=repo_type,
                token=token,
                local_dir=str(dest_dir),
            )
            return Path(local)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pull multi-source datasets into local VM storage (Colab/Kaggle)."
    )
    parser.add_argument("--config", default="configs/datasets_camo.yaml", type=Path)
    parser.add_argument("--raw-root", default=None, type=Path)
    parser.add_argument("--only", nargs="*", default=None, help="Pull only specific source names.")
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Abort immediately if any requested dataset fails to pull.",
    )
    args = parser.parse_args()

    pulled = pull_all_datasets(
        config_path=args.config,
        raw_root_override=args.raw_root,
        only_sources=args.only,
        raise_on_error=args.fail_fast,
    )
    print(f"\n[SUMMARY] Successfully pulled {len(pulled)} source(s): {list(pulled.keys())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
