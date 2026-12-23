"""Load the immutable environment snapshot into a fresh, run-local directory."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile
from .config import SOURCE, SOURCE_SHA, REFERENCE, REFERENCE_SHA


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Frozen input changed: {path}")


def unpack(directory):
    verify(SOURCE, SOURCE_SHA)
    base = Path(directory).resolve() / "snapshot"
    base.mkdir(parents=True, exist_ok=False)
    with ZipFile(SOURCE) as z:
        z.extractall(base)
    engine = base / "gazebo-occlusion-one-pillar"
    if not (engine / "one_pillar.sdf").is_file():
        raise ValueError("Missing Gazebo world")
    return engine


def reference():
    verify(REFERENCE, REFERENCE_SHA)
    return json.loads(REFERENCE.read_text(encoding="utf-8"))
