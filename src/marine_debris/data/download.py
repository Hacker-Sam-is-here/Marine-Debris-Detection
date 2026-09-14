"""Azure Blob Storage downloader for the NASA PlanetScope marine debris dataset."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from marine_debris.config import DatasetConfig


def list_blobs(
    azure_base: str = DatasetConfig.azure_base,
    prefix: str = DatasetConfig.prefix,
) -> list[str]:
    """List all blob paths under ``prefix`` in the Radiant MLHub Azure container."""
    names: list[str] = []
    marker = ""
    while True:
        url = (
            f"{azure_base}?restype=container&comp=list"
            f"&prefix={urllib.parse.quote(prefix)}&marker={urllib.parse.quote(marker)}"
        )
        with urllib.request.urlopen(url) as response:
            tree = ET.fromstring(response.read())
        names.extend(blob.text for blob in tree.findall(".//Blob/Name") if blob.text)
        marker = tree.findtext("NextMarker") or ""
        if not marker:
            break
    return names


def _fetch_blob(
    name: str,
    raw_dir: Path,
    azure_base: str,
    prefix: str,
    retries: int = 3,
) -> tuple[str, str] | None:
    rel = name.replace(f"{prefix}/", "", 1)
    local = raw_dir / rel
    if local.exists() and local.stat().st_size > 0:
        return None
    local.parent.mkdir(parents=True, exist_ok=True)
    last_err = ""
    for _ in range(retries):
        try:
            urllib.request.urlretrieve(f"{azure_base}/{name}", local)
            return None
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
    return (name, last_err)


def download_dataset(
    raw_dir: str | Path,
    config: DatasetConfig | None = None,
    max_workers: int = 16,
    retries: int = 3,
) -> list[tuple[str, str]]:
    """Download all files for the NASA PlanetScope marine debris dataset.

    Returns a list of ``(blob_name, error_message)`` tuples for any failed downloads.
    """
    cfg = config or DatasetConfig()
    out_dir = Path(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    blobs = list_blobs(azure_base=cfg.azure_base, prefix=cfg.prefix)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        failures = [
            res
            for res in executor.map(
                lambda b: _fetch_blob(b, out_dir, cfg.azure_base, cfg.prefix, retries),
                blobs,
            )
            if res is not None
        ]
    return failures
