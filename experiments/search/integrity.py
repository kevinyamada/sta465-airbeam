"""Stable release checksums across Git checkouts on Windows, Linux and macOS."""
import hashlib
from pathlib import Path


def fingerprint(path):
    path=Path(path)
    payload=path.read_bytes() if path.suffix==".joblib" else path.read_text(encoding="utf-8-sig").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
