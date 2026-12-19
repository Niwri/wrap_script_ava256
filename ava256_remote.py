"""On-demand download of Ava-256 capture files from the dataset's S3 bucket.

Captures start out with only what neutral-frame ear-top labeling needs
(ava-256/download_neutral.py: camera_calibration.json, frame_list.csv,
keypoints_3d). Everything else is fetched the first time something reads it:
  * decoder/image/cam<id>.zip  -- by render_overlay.load_image (so propagation,
    masking and the renders download exactly the cameras they use);
  * decoder/{kinematic_tracking,head_pose,keypoints_3d}/<zip> -- by
    mesh_utils.ensure_extracted.
run_pipeline_batch.py deletes a capture's camera zips again once its renders
are done (delete_camera_zips).

Downloads go to a sibling .part file and are renamed into place, under an
flock so concurrent workers on one capture fetch each file once.

Environment:
  AVA256_REMOTE_URL     dataset root URL (default: the 4TB release)
  AVA256_AUTO_DOWNLOAD  "0" turns on-demand downloading off
"""
from __future__ import annotations

import fcntl
import os
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError

DEFAULT_REMOTE_URL = "https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/ava-256/4TB/"
RETRIES = 5


def remote_url() -> str:
    url = os.environ.get("AVA256_REMOTE_URL", DEFAULT_REMOTE_URL)
    return url if url.endswith("/") else url + "/"


def auto_download_enabled() -> bool:
    return os.environ.get("AVA256_AUTO_DOWNLOAD", "1") != "0"


def _download(url: str, path: Path) -> None:
    tmp = path.with_name(path.name + ".part")
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as f:
                shutil.copyfileobj(response, f, length=1 << 22)
            tmp.replace(path)
            return
        except HTTPError as exc:
            if exc.code in (403, 404) or attempt == RETRIES - 1:
                tmp.unlink(missing_ok=True)
                raise FileNotFoundError(f"{url}: HTTP {exc.code}") from exc
        except (URLError, TimeoutError, ConnectionError, OSError):
            if attempt == RETRIES - 1:
                tmp.unlink(missing_ok=True)
                raise
        time.sleep(2 ** attempt)


def ensure_decoder_file(actor_dir: Path, relative_path: str) -> Path:
    """<actor_dir>/decoder/<relative_path>, downloaded first if it is missing.
    The capture id is actor_dir's own folder name."""
    path = Path(actor_dir) / "decoder" / relative_path
    if path.exists() or not auto_download_enabled():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f".{path.name}.download.lock")
    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            if not path.exists():
                url = f"{remote_url()}{Path(actor_dir).name}/decoder/{relative_path}"
                start = time.time()
                _download(url, path)
                print(f"Downloaded {url} ({path.stat().st_size / 1e6:.0f} MB, {time.time() - start:.0f} s)")
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)
    lock_path.unlink(missing_ok=True)
    return path


def camera_zip_path(actor_dir: Path, camera_id: str) -> Path:
    return Path(actor_dir) / "decoder" / "image" / f"cam{camera_id}.zip"


def ensure_camera_zip(actor_dir: Path, camera_id: str) -> Path:
    return ensure_decoder_file(actor_dir, f"image/cam{camera_id}.zip")


def prefetch_cameras(actor_dir: Path, camera_ids, workers: int = 8) -> list[str]:
    """Downloads the given cameras' image zips in parallel (no-op for ones on disk).
    Returns the camera ids that could not be fetched."""
    missing = [c for c in camera_ids if not camera_zip_path(actor_dir, c).exists()]
    if not missing or not auto_download_enabled():
        return []
    print(f"{Path(actor_dir).name}: downloading {len(missing)} camera zip(s) {missing}")
    failed = []

    def fetch(camera_id: str) -> None:
        try:
            ensure_camera_zip(actor_dir, camera_id)
        except Exception as exc:  # noqa: BLE001 -- report and keep going; readers fail on that camera later
            print(f"WARNING: could not download camera {camera_id}: {exc}")
            failed.append(camera_id)

    with ThreadPoolExecutor(max(1, workers)) as executor:
        list(executor.map(fetch, missing))
    return failed


def delete_camera_zips(actor_dir: Path) -> tuple[int, int]:
    """Removes every decoder/image/cam*.zip of the capture. Returns (files, bytes) freed."""
    image_dir = Path(actor_dir) / "decoder" / "image"
    count = freed = 0
    for path in sorted(image_dir.glob("cam*.zip")):
        try:
            size = path.stat().st_size
            path.unlink()
        except FileNotFoundError:
            continue
        count += 1
        freed += size
    return count, freed


EXTRACTED_SUBFOLDERS = ("kinematic_tracking", "head_pose", "keypoints_3d")


def delete_extracted_decoder(actor_dir: Path, keep_frame_ids=()) -> tuple[int, int]:
    """Removes the per-frame files extracted from (and the zips of) decoder/{kinematic_tracking,
    head_pose,keypoints_3d} -- ~5,000 small files each, which is what exhausts the file quota.
    mesh_utils.ensure_extracted fetches and extracts them again on demand. Files named
    <frame_id>.* for frame ids in keep_frame_ids (the neutral frame, which FaceView's ear-top
    labelling reads) stay. Returns (files, bytes) freed."""
    keep = {str(f) for f in keep_frame_ids}
    count = freed = 0
    for sub in EXTRACTED_SUBFOLDERS:
        folder = Path(actor_dir) / "decoder" / sub
        if not folder.is_dir():
            continue
        for path in folder.iterdir():
            if not path.is_file() or path.stem in keep:
                continue
            try:
                size = path.stat().st_size
                path.unlink()
            except FileNotFoundError:
                continue
            count += 1
            freed += size
    return count, freed
