import hashlib
import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("name", ["nfs_fi", "wisdom", "wimans", "simwisense"])
def test_reference_code_matches_recorded_hashes(name):
    root = Path(__file__).resolve().parents[2]
    reference = root / "third_party" / name
    metadata = json.loads((root / "third_party/UPSTREAM.json").read_text())[name]
    if metadata.get("distribution") == "external":
        assert (reference / "SOURCE.md").is_file()
        if any(not (reference / path).is_file() for path in metadata["files_sha256"]):
            pytest.skip("Original sources are external; see docs/reference_sources.md")
    for path, digest in metadata["files_sha256"].items():
        assert hashlib.sha256((reference / path).read_bytes()).hexdigest() == digest, path
    for path, digest in metadata.get("optional_upstream_visual_assets_sha256", {}).items():
        asset = reference / path
        if asset.exists():
            assert hashlib.sha256(asset.read_bytes()).hexdigest() == digest, path


@pytest.mark.parametrize("name", ["nfs_fi", "simwisense"])
def test_legacy_locations_preserve_reference_content(name):
    root = Path(__file__).resolve().parents[2]
    reference = root / "third_party" / name
    metadata = json.loads((root / "third_party/UPSTREAM.json").read_text())[name]
    for alias in metadata["legacy_aliases"]:
        old, new = root / alias["old_path"], root / alias["new_path"]
        if old.is_symlink():
            assert old.resolve() == new.resolve()
        elif old.is_dir():
            # The portable USB archive contains ordinary copies of linked files.
            for path, digest in metadata["files_sha256"].items():
                original = reference / path
                if original.is_relative_to(new):
                    copied = old / original.relative_to(new)
                    assert hashlib.sha256(copied.read_bytes()).hexdigest() == digest
        elif new.is_file() and old.read_bytes() == new.read_bytes():
            continue
        else:
            # Git on Windows can store a symlink target as a small text file.
            assert old.is_file() and old.stat().st_size < 512
            target = old.read_text(encoding="utf-8").strip()
            assert (old.parent / target).resolve() == new.resolve()
