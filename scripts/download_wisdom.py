"""Download all 26 inventoried public WISDOM HAR logs and their metadata.

Files are streamed unchanged, checked against HTTP lengths when available,
and recorded with SHA256. Only verified manifest entries are reused.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "results/dataset_search/after_wimans/round3/WISDOM/assignment_20261021/data_assignment.json"


class ConfirmationForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.action = ""
        self.fields = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "form":
            self.action = attrs.get("action", "")
        if tag == "input" and attrs.get("type") == "hidden" and attrs.get("name"):
            self.fields[attrs["name"]] = attrs.get("value", "")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(item, destination, previous):
    path = destination / item["relative_path"]
    if previous and path.is_file():
        if path.stat().st_size == previous["bytes"] and digest(path) == previous["sha256"]:
            return previous
    path.parent.mkdir(parents=True, exist_ok=True)
    url = "https://drive.google.com/uc?" + urllib.parse.urlencode(
        {"export": "download", "id": item["drive_id"]})
    for attempt in range(4):
        try:
            response = urllib.request.urlopen(url, timeout=60)
            if "text/html" in response.headers.get("Content-Type", ""):
                parser = ConfirmationForm()
                with response:
                    parser.feed(response.read().decode())
                if parser.action != "https://drive.usercontent.google.com/download":
                    raise RuntimeError("Public download did not return a data file")
                confirmed = parser.action + "?" + urllib.parse.urlencode(parser.fields)
                response = urllib.request.urlopen(confirmed, timeout=60)
            with response:
                if response.status != 200 or response.headers.get("Content-Range"):
                    raise RuntimeError("Unexpected partial HTTP response")
                if "text/html" in response.headers.get("Content-Type", ""):
                    raise RuntimeError("HTML received instead of dataset")
                expected = response.headers.get("Content-Length")
                temp = path.with_suffix(path.suffix + ".part")
                h = hashlib.sha256()
                count = 0
                prefix = b""
                with temp.open("wb") as stream:
                    for block in iter(lambda: response.read(1024 * 1024), b""):
                        stream.write(block)
                        h.update(block)
                        count += len(block)
                        if len(prefix) < 65536:
                            prefix += block[:65536 - len(prefix)]
                if expected is not None and count != int(expected):
                    raise RuntimeError(f"Incomplete file: {count} != {expected}")
                if not count or prefix.lstrip().lower().startswith((b"<!doctype html", b"<html")):
                    raise RuntimeError("Empty or HTML file")
                if item["kind"] == "raw_csi" and b"CSI_DATA," not in prefix:
                    raise RuntimeError("No CSI records in file prefix")
                record = dict(item, bytes=count, sha256=h.hexdigest(),
                              download_url=url, final_url=response.url,
                              http_content_length=int(expected) if expected else None,
                              downloaded_at_utc=datetime.now(timezone.utc).isoformat())
            temp.replace(path)
            return record
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=ROOT / "data/raw/wisdom")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    inventory = json.loads(INVENTORY.read_text())
    jobs = []
    for row in inventory:
        area = "indoors" if row["location"] in ("lab", "corridor") else "outdoors"
        relative = Path("human_activity_recognition") / area / row["location"] / row["file_name"]
        jobs.append(dict(row, relative_path=str(relative), kind="raw_csi"))
    for name, fid in [("har_readme.md", "11a5uj25U6OhNbb_7V8I7IQDvAb2nKZbI"),
                      ("esp_col_desp.md", "1P7O3V9kHYGaTH72PYTKdxAHRtPeWu6uJ")]:
        jobs.append({"relative_path": "human_activity_recognition/" + name,
                     "drive_id": fid, "kind": "metadata"})
    manifest_path = destination / "download_manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    completed = {r["drive_id"]: r for r in previous.get("files", [])}
    errors = []

    def save():
        report = {"source_project": "https://sense.cse.iitm.ac.in/wisdom/",
                  "inventory": str(INVENTORY.relative_to(ROOT)),
                  "inventory_sha256": digest(INVENTORY),
                  "expected_raw_files": len(inventory), "expected_metadata_files": 2,
                  "complete": not errors and all(j["drive_id"] in completed for j in jobs),
                  "files": sorted(completed.values(), key=lambda r: r["relative_path"]),
                  "errors": errors}
        temp = manifest_path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(report, indent=2) + "\n")
        temp.replace(manifest_path)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        tasks = {executor.submit(download, j, destination, completed.get(j["drive_id"])): j for j in jobs}
        for future in as_completed(tasks):
            item = tasks[future]
            try:
                result = future.result()
                completed[item["drive_id"]] = result
                print(f"OK {result['bytes']:>10} {item['relative_path']}", flush=True)
            except Exception as exc:
                errors.append({"drive_id": item["drive_id"], "path": item["relative_path"], "error": str(exc)})
                print(f"ERROR {item['relative_path']}: {exc}", flush=True)
            save()
    print(f"Manifest: {manifest_path}", flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
