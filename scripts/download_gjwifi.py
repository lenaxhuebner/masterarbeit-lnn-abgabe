"""Download and verify the public GJWiFi subject archives from Mendeley Data."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.error
import urllib.request
from pathlib import Path


DEFAULT_MANIFEST = Path("data/raw/gjwifi/download_manifest.json")


def sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, expected_size: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    downloaded = temporary.stat().st_size if temporary.exists() else 0
    headers = {"User-Agent": "lnn-har-gjwifi-downloader/1.0"}
    if downloaded:
        headers["Range"] = f"bytes={downloaded}-"
    request = urllib.request.Request(url, headers=headers)
    mode = "ab" if downloaded else "wb"
    try:
        with urllib.request.urlopen(request) as response, temporary.open(mode) as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
    except urllib.error.HTTPError as error:
        if error.code != 416 or temporary.stat().st_size != expected_size:
            raise
    if temporary.stat().st_size != expected_size:
        raise RuntimeError(
            f"Incomplete download for {destination}: "
            f"{temporary.stat().st_size} of {expected_size} bytes"
        )
    temporary.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    root = args.manifest.parent
    for index, item in enumerate(manifest["files"], 1):
        destination = root / item["relative_path"]
        if (
            destination.exists()
            and destination.stat().st_size == item["size"]
            and sha256(destination) == item["sha256"]
        ):
            print(f"[{index}/{len(manifest['files'])}] verified {destination}", flush=True)
            continue
        print(f"[{index}/{len(manifest['files'])}] downloading {destination}", flush=True)
        download_file(item["download_url"], destination, item["size"])
        actual_hash = sha256(destination)
        if actual_hash != item["sha256"]:
            destination.unlink()
            raise RuntimeError(
                f"SHA-256 mismatch for {destination}: "
                f"expected {item['sha256']}, got {actual_hash}"
            )
        print(f"[{index}/{len(manifest['files'])}] verified {destination}", flush=True)


if __name__ == "__main__":
    main()
