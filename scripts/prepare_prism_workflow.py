#!/usr/bin/env python3
"""Acquire the official PRISM paired spatial RNA/ADT quick-start inputs.

Only the two lymph-node S1 members are transferred from the public ZIP.
HTTP byte ranges avoid downloading the other 470 MB of experiments.
ZIP CRCs, per-file SHA256 hashes, repository commit, and license are recorded.
No molecular data or upstream package source is added to this repository.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import urllib.request
import zipfile


PRISM_COMMIT = "bb68591a58f455d0b8be49be6feb94a5633fa24b"
RECORD = "https://zenodo.org/api/records/12654113"
MEMBERS = {
    "Human_lymph_node/slice1/s1_adata_rna.h5ad": "adata_RNA.h5ad",
    "Human_lymph_node/slice1/s1_adata_adt.h5ad": "adata_ADT.h5ad",
}


class RangeReader(io.RawIOBase):
    def __init__(self, url: str, size: int):
        self.url, self.size, self.position = url, size, 0
        self.transferred = 0

    def seek(self, offset, whence=0):
        self.position = (offset if whence == 0 else self.position + offset
                         if whence == 1 else self.size + offset)
        if self.position < 0:
            raise ValueError("Negative remote seek")
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        size = self.size - self.position if size < 0 else min(size, self.size - self.position)
        if size <= 0:
            return b""
        end = self.position + size - 1
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.position}-{end}"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            expected = f"bytes {self.position}-{end}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise RuntimeError("Server did not honor the requested ZIP byte range")
            data = response.read()
        if len(data) != size:
            raise IOError("Incomplete remote ZIP read")
        self.position += size
        self.transferred += size
        return data


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(RECORD, timeout=60) as stream:
        record = json.load(stream)
    archive = next(item for item in record["files"] if item["key"] == "data_imputation.zip")
    remote = RangeReader(archive["links"]["self"], archive["size"])
    manifest = {
        "source_record": RECORD,
        "dataset_title": record["metadata"]["title"],
        "dataset_license": record["metadata"].get("license"),
        "archive": {key: archive.get(key) for key in ("key", "size", "checksum", "links")},
        "archive_checksum_verified": False,
        "integrity_note": "Partial ZIP transfer; each selected member's ZIP CRC is verified by zipfile; whole-archive MD5 is not asserted.",
        "files": [],
    }
    with zipfile.ZipFile(remote) as bundle:
        for member, filename in MEMBERS.items():
            info = bundle.getinfo(member)
            path = destination / filename
            # Always read through EOF so zipfile verifies its CRC.
            with bundle.open(info) as source:
                # One compressed-member request avoids one HTTP request per
                # decompressor block. The largest selected member is 57 MB.
                path.write_bytes(source.read())
            manifest["files"].append({
                "archive_member": member, "path": filename,
                "bytes": path.stat().st_size, "sha256": sha256(path),
                "zip_crc32": f"{info.CRC:08x}", "zip_crc_verified": True,
            })
            print(f"Downloaded {filename}: {path.stat().st_size:,} bytes", flush=True)
    manifest["http_bytes_transferred"] = remote.transferred
    # Clone independently to preserve the packaged prior and retain upstream license.
    upstream = destination / "PRISM_Tutorial"
    if not upstream.exists():
        subprocess.run(["git", "clone", "--no-checkout", "https://github.com/musg-create/PRISM_Tutorial.git", str(upstream)], check=True)
        subprocess.run(["git", "-C", str(upstream), "checkout", "--detach", PRISM_COMMIT], check=True)
    commit = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if commit != PRISM_COMMIT:
        raise RuntimeError(f"Expected pinned upstream {PRISM_COMMIT}, found {commit}")
    status = subprocess.check_output(["git", "-C", str(upstream), "status", "--porcelain"], text=True)
    if status:
        raise RuntimeError("Upstream checkout contains modifications")
    manifest["upstream"] = {
        "repository": "https://github.com/musg-create/PRISM_Tutorial",
        "commit": commit, "license": "MIT", "license_sha256": sha256(upstream / "LICENSE"),
        "source_sha256": {p.name: sha256(p) for p in sorted((upstream / "PRISM").glob("*.py"))},
    }
    (destination / "acquisition.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"destination": str(destination), "transferred_bytes": remote.transferred, "upstream_commit": commit}, indent=2))


if __name__ == "__main__":
    main()
