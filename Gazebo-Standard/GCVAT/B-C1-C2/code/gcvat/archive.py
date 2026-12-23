"""Read only frozen records and source, independent of development branches."""
from hashlib import sha256
from pathlib import Path
import json
import os
import zipfile

PROJECT = Path(__file__).resolve().parents[1]
FROZEN = PROJECT.parent / "3d-to-3d"
SOURCE = FROZEN / "source/gazebo-tracking-92cf323.zip"
REFERENCE = FROZEN / "closeout/evaluations/c2-round-173-evaluation.json"
SOURCE_SHA = "3119884796a9b69784a7784e86e57892c08274f779205d5b9e05c0d5639ed710"
REFERENCE_SHA = "1e3fa1b5f12fff8030318b64549fd91d3eed558d928268e064ad4b117fe9f32b"
CORE_SHA = "9b4dab65a43c91a5cbf5497da02aab541c11e5ad3e38891e4ec2ddea491d0604"
DAT_COMMIT = "40988112cf28c46e001b978c454b9ce4f08a8766"
FREEZE_COMMIT = "39fc91a08d71a2a3659e5706ab07b35744668dcb"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise RuntimeError(f"Unrecognized input: {path}")


def reference():
    verify(REFERENCE, REFERENCE_SHA)
    return json.loads(REFERENCE.read_bytes())["results"]


def unpack(out):
    verify(PROJECT / "gcvat/official.py", CORE_SHA)
    verify(SOURCE, SOURCE_SHA)
    target = Path(out).resolve() / "snapshot"
    target.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(SOURCE) as z:
        z.extractall(target)
    engine = target / "gazebo-occlusion-one-pillar"
    if not (engine / "one_pillar.sdf").is_file():
        raise RuntimeError("Missing world")
    return engine


def save_json(path, data):
    tmp = path.with_name(path.name + ".writing")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)
