"""CSC Allas media download for the Multimodal Social Semiotics module (#436).

Legacy EP24 rows reference media by a CSC scratch path, e.g.

    /scratch/project_2009497/MobileBackup/Finland/FI3/Synthetic/Tiktok/.../part_14.mp4

The archive copy lives in CSC Allas (S3 at ``a3s.fi``) under bucket
``EP2024_Mobile`` with the ``MobileBackup/`` prefix dropped:

    EP2024_Mobile/Finland/FI3/Synthetic/Tiktok/.../part_14.mp4

This module resolves such references to an Allas object key and downloads the
file, in this order:

1. an explicit ``allas://bucket/key`` or ``s3://bucket/key`` reference;
2. a legacy scratch path (mapped to the configured bucket);
3. a relative key (prefixed with the configured bucket);
4. a plain local path or HTTP(S) URL, for staged files and testing.

Transfers go through ``rclone copyto`` with the configured remote
(``LACLAUGPT_ALLAS_REMOTE``, default ``s3allas``). The rclone config file must
be readable by the rclone binary; on this host rclone is a snap and cannot read
hidden files, so ``RCLONE_CONFIG`` defaults to ``~/rclone-visible.conf`` when
that exists. A custom fetch command can still be supplied via
``LACLAUGPT_ALLAS_FETCH_COMMAND`` with ``{object}``/``{destination}`` placeholders.

Downloads are cached under ``LACLAUGPT_ALLAS_LOCAL_ROOT`` (default ``./Allas``,
already gitignored) by a deterministic hash of the object key, so re-runs do not
download twice. Failures are reported and never fabricated: the caller gets
``None``.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shlex
import subprocess
import urllib.request
from pathlib import Path

LOG = logging.getLogger("social_semiotics.allas")

DEFAULT_ROOT = Path("Allas")
DEFAULT_BUCKET = "EP2024_Mobile"
DEFAULT_REMOTE = "s3allas"
DEFAULT_TIMEOUT_S = int(os.getenv("LACLAUGPT_ALLAS_TIMEOUT_SECONDS", "600") or 600)

#: Legacy scratch prefixes that map onto the archive bucket.
SCRATCH_PREFIXES = (
    "/scratch/project_2009497/MobileBackup/",
    "project_2009497/MobileBackup/",
)


def local_root() -> Path:
    return Path(os.getenv("LACLAUGPT_ALLAS_LOCAL_ROOT") or DEFAULT_ROOT)


def bucket() -> str:
    return os.getenv("LACLAUGPT_ALLAS_BUCKET") or DEFAULT_BUCKET


def remote() -> str:
    return os.getenv("LACLAUGPT_ALLAS_REMOTE") or DEFAULT_REMOTE


def object_key(reference: str) -> str:
    """Map a media reference to an Allas object key (bucket-relative)."""
    ref = str(reference or "").strip()
    for prefix in ("allas://", "s3://", "swift://"):
        if ref.lower().startswith(prefix):
            ref = ref[len(prefix):]
            # Drop an explicit bucket component when present.
            head, _, tail = ref.partition("/")
            if head and tail:
                return tail
            return ref
    for prefix in SCRATCH_PREFIXES:
        if ref.startswith(prefix):
            return ref[len(prefix):].lstrip("/")
    return ref.lstrip("/")


def cached_path(object_path: str, root: Path | None = None) -> Path:
    """Deterministic local path for one Allas object."""
    base = Path(root or local_root())
    digest = hashlib.sha256(object_path.encode("utf-8")).hexdigest()[:16]
    name = Path(object_path).name or "media"
    return base / "_cache" / digest / name


def is_available(reference: str) -> bool:
    return cached_path(object_key(reference)).is_file()


def _rclone_config() -> str | None:
    """Rclone config path that the (possibly snap-confined) binary can read."""
    explicit = os.getenv("RCLONE_CONFIG")
    if explicit:
        return explicit
    visible = Path.home() / "rclone-visible.conf"
    if visible.is_file():
        return str(visible)
    return None


def _rclone_fetch(key: str, destination: Path) -> Path | None:
    config = _rclone_config()
    source = f"{remote()}:{bucket()}/{key}"
    command = ["rclone", "copyto", source, str(destination), "--stats-one-line", "--stats", "0"]
    if config:
        command[1:1] = ["--config", config]
    LOG.info("Allas fetch: %s -> %s", source, destination)
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=DEFAULT_TIMEOUT_S)
    except FileNotFoundError:
        LOG.error("Allas: rclone binary not found on PATH")
        return None
    except subprocess.TimeoutExpired:
        LOG.error("Allas fetch timed out after %ss: %s", DEFAULT_TIMEOUT_S, source)
        return None
    if result.returncode != 0:
        LOG.error("Allas rclone exited %s for %s: %s", result.returncode, source,
                  (result.stderr or "").strip()[:300])
        return None
    if not destination.is_file() or destination.stat().st_size == 0:
        LOG.error("Allas rclone reported success but produced no file: %s", destination)
        return None
    LOG.info("Allas fetch complete: %s (%d bytes)", destination, destination.stat().st_size)
    return destination


def fetch(reference: str, destination: Path | None = None) -> Path | None:
    """Download one media object to the local cache; return its path or None."""
    key = object_key(reference)
    if not key:
        LOG.error("Allas fetch: empty media reference")
        return None

    target = Path(destination) if destination else cached_path(key)
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.is_file() and target.stat().st_size > 0:
        LOG.info("Allas cache hit: %s", target)
        return target

    direct = Path(str(reference))
    if direct.is_file():
        LOG.info("Allas: using existing local file %s", direct)
        return direct

    if str(reference).startswith(("http://", "https://")):
        return _download_url(str(reference), target)

    template = os.getenv("LACLAUGPT_ALLAS_FETCH_COMMAND", "").strip()
    if template:
        command = template.format(object=shlex.quote(key), destination=shlex.quote(str(target)))
        LOG.info("Allas custom fetch: %s -> %s", key, target)
        try:
            result = subprocess.run(command, shell=True, capture_output=True, text=True,
                                    timeout=DEFAULT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            LOG.error("Allas custom fetch timed out after %ss: %s", DEFAULT_TIMEOUT_S, key)
            return None
        if result.returncode != 0:
            LOG.error("Allas custom fetch exited %s for %s: %s", result.returncode, key,
                      (result.stderr or "").strip()[:300])
            return None
        if not target.is_file() or target.stat().st_size == 0:
            LOG.error("Allas custom fetch reported success but produced no file: %s", target)
            return None
        return target

    return _rclone_fetch(key, target)


def _download_url(url: str, target: Path) -> Path | None:
    LOG.info("Allas: downloading URL %s", url)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "LaclauGPT-social-semiotics/1.0"})
        with urllib.request.urlopen(request, timeout=DEFAULT_TIMEOUT_S) as response:
            data = response.read()
    except Exception as exc:  # noqa: BLE001 - report, never crash
        LOG.error("Allas URL download failed %s: %s", url, exc)
        return None
    if not data:
        LOG.error("Allas URL download produced no bytes: %s", url)
        return None
    target.write_bytes(data)
    LOG.info("Allas download complete: %s (%d bytes)", target, len(data))
    return target