"""Download the Schroeder Lab DeepLabCut pupil model into ``data/models``.

The model is published by the Schroeder Lab (University of Sussex) under CC BY 4.0:
"Model to detect the pupil of a mouse in videos", https://doi.org/10.25377/sussex.24072354.v1
(figshare article 24072354, file MousePupil-SchroederLab-2023-08-02.zip, about 3 GB).

The platform needs only about 170 MB of it: the ResNet-101 shuffle1 ``test/pose_cfg.yaml`` and
the ``train/snapshot-440000.*`` files. When the server allows ranged requests (figshare does),
only those parts of the zip are fetched. Otherwise the whole zip is downloaded first.

    pupil-platform get-model                 # into $PUPIL_DATA/models
    pupil-platform get-model --list          # show what would be extracted, download nothing
"""

from __future__ import annotations

import io
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ARTICLE_API = "https://api.figshare.com/v2/articles/24072354"
FILE_URL = "https://ndownloader.figshare.com/files/42232794"
ZIP_MD5 = "dc1fd193389fa1ad62a81d0b8d224c32"
SHUFFLE = "MousePupilAug2-trainset95shuffle1"
SNAPSHOT = "snapshot-440000"
UA = {"User-Agent": "pupil-platform-get-model"}


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file using HTTP Range requests."""

    def __init__(self, url: str):
        req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            if r.status != 206:
                raise OSError("server does not support ranged requests")
            self.url = r.geturl()  # follow the redirect once
            self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0
        self.fetched = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        req = urllib.request.Request(self.url, headers={**UA, "Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        n = len(data)
        b[:n] = data
        self.pos += n
        self.fetched += n
        return n


def _wanted(name: str) -> str | None:
    """Return the path inside data/models for a zip member we need, else None."""
    parts = name.replace("\\", "/").split("/")
    if SHUFFLE not in parts:
        return None
    rel = parts[parts.index(SHUFFLE):]
    if rel[1:] == ["test", "pose_cfg.yaml"] or (len(rel) == 3 and rel[1] == "train" and rel[2].startswith(SNAPSHOT + ".")):
        return "/".join(rel)
    return None


def _extract(zf: zipfile.ZipFile, dest: Path, list_only: bool) -> list[tuple[str, int]]:
    found = []
    for info in zf.infolist():
        rel = _wanted(info.filename)
        if rel is None:
            continue
        found.append((rel, info.file_size))
        if list_only:
            continue
        out = dest / rel
        if out.exists() and out.stat().st_size == info.file_size:
            print(f"  have {rel}")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"  get  {rel} ({info.file_size / 1e6:.1f} MB)", flush=True)
        with zf.open(info) as src, open(out.with_suffix(out.suffix + ".part"), "wb") as dst:
            shutil.copyfileobj(src, dst, 4 << 20)
        out.with_suffix(out.suffix + ".part").replace(out)
    return found


def get_model(dest: Path, list_only: bool = False) -> Path:
    dest = Path(dest)
    print(f"Schroeder Lab pupil model (CC BY 4.0, doi:10.25377/sussex.24072354.v1) -> {dest / SHUFFLE}")
    try:
        raw = HttpRangeFile(FILE_URL)
        with zipfile.ZipFile(io.BufferedReader(raw, buffer_size=4 << 20)) as zf:
            found = _extract(zf, dest, list_only)
        print(f"  fetched {raw.fetched / 1e6:.1f} MB of the {raw.size / 1e9:.2f} GB zip")
    except OSError as e:
        if list_only:
            raise
        print(f"  ranged download not possible ({e}); downloading the whole zip (about 3 GB)")
        import hashlib
        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "model.zip"
            md5 = hashlib.md5()
            with urllib.request.urlopen(urllib.request.Request(FILE_URL, headers=UA), timeout=120) as r, open(zpath, "wb") as f:
                while chunk := r.read(8 << 20):
                    f.write(chunk)
                    md5.update(chunk)
            if md5.hexdigest() != ZIP_MD5:
                raise RuntimeError("downloaded zip failed its MD5 check; try again")
            with zipfile.ZipFile(zpath) as zf:
                found = _extract(zf, dest, list_only)
    if not any(r.endswith("pose_cfg.yaml") for r, _ in found) or not any(SNAPSHOT in r for r, _ in found):
        raise RuntimeError(f"expected files not found in the zip: {found}")
    for rel, size in found:
        print(f"  {'would extract' if list_only else 'ok'}  {rel}  {size / 1e6:.1f} MB")
    return dest / SHUFFLE


def main(argv=None):
    import argparse
    from .cli import paths
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=None, help="models folder (default: $PUPIL_DATA/models)")
    ap.add_argument("--list", action="store_true", help="only list the files, download nothing")
    a = ap.parse_args(argv)
    get_model(Path(a.dest) if a.dest else paths()["models"], a.list)


if __name__ == "__main__":
    sys.exit(main())
