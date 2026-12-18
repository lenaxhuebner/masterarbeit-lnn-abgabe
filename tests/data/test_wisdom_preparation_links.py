import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize("module_name", ["prepare_wisdom_standardized", "prepare_wisdom_differences"])
def test_repreparing_variant_replaces_links_without_changing_shared_metadata(
    tmp_path, monkeypatch, module_name,
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    module = importlib.import_module(module_name)
    source, target, shared = (tmp_path / name for name in ["source", "variant", "shared"])
    for folder in [source, target, shared]:
        folder.mkdir()
    monkeypatch.setattr(module, "SOURCE", source)
    monkeypatch.setattr(module, "DATA", target)
    monkeypatch.setattr(module, "OUT", tmp_path / "results")
    shared_hashes = {}
    for split in ["train", "validation", "test"]:
        x = np.broadcast_to(np.linspace(0, 1, 50)[None, :, None], (2, 50, 50)).copy()
        np.save(source / f"{split}_x.npy", x.astype(np.float32))
        labels = np.eye(6, dtype=np.float32)[:2]
        np.save(shared / f"{split}_y.npy", labels)
        np.savez(shared / f"{split}_provenance.npz", window_id=np.arange(2),
                 local_timestamp_us=np.broadcast_to(np.arange(50), (2, 50)))
        for suffix in ["y.npy", "provenance.npz"]:
            name = f"{split}_{suffix}"
            shared_hashes[name] = hashlib.sha256((shared / name).read_bytes()).hexdigest()
            (source / name).symlink_to(shared / name)
            (target / name).symlink_to(shared / name)
    (source / "manifest.json").write_text(json.dumps({"artifacts": {}}))

    manifest = module.prepare()

    for name, digest in shared_hashes.items():
        assert hashlib.sha256((shared / name).read_bytes()).hexdigest() == digest
        assert (source / name).is_symlink()
        assert not (target / name).is_symlink()
        assert (target / name).read_bytes() == (shared / name).read_bytes()
        assert manifest["artifacts"][name]["sha256"] == digest
    assert not list(target.glob("*.tmp"))
    # A second call verifies existing artifacts and does not regenerate them.
    assert module.prepare() == manifest
