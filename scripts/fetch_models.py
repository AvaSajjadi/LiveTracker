"""Put the EthoLive model files into models/ and check them.

LiveTracker does not store model weights. They belong to EthoLive and are checked against EthoLive's
models/CHECKSUMS.sha256. Two sources:

    python scripts/fetch_models.py --from ../EthoLive/models             # a local EthoLive checkout with its files
    python scripts/fetch_models.py --release-url <EthoLive release download URL>

Copies (or downloads) etholive/mouse.pt, etholive/fly.pt, etholive/fly_courtship.pt and the pose networks, then
verifies every SHA-256. Exit code 1 if a file is missing or does not match.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WANTED = ("etholive/mouse.pt", "etholive/fly.pt", "etholive/fly_courtship.pt",
          "pose/mouse_pose_best.pt", "pose/fly_pose2_best.pt")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_checksums(text):
    return {name.strip(): digest for digest, name in (line.split(None, 1) for line in text.splitlines() if line.strip())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--from", dest="source", type=Path, help="an EthoLive models/ folder")
    src.add_argument("--release-url", help="base URL of an EthoLive release (files named as in CHECKSUMS.sha256, '/' as '__')")
    a = ap.parse_args(argv)
    out = ROOT / "models"
    if a.source:
        sums = read_checksums((a.source / "CHECKSUMS.sha256").read_text())
    else:
        with urllib.request.urlopen(f"{a.release_url.rstrip('/')}/CHECKSUMS.sha256") as r:
            sums = read_checksums(r.read().decode())
    bad = []
    for name in WANTED:
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if a.source:
            shutil.copyfile(a.source / name, dest)
        else:
            urllib.request.urlretrieve(f"{a.release_url.rstrip('/')}/{name.replace('/', '__')}", dest)
        ok = name in sums and sha256(dest) == sums[name]
        print(f"{'ok ' if ok else 'BAD'} {name}")
        if not ok:
            bad.append(name)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
