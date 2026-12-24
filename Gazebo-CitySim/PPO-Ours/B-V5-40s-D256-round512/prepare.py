"""Restore this run to a NEW directory on the matching CitySim Linux image."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parent
IMAGE = Path("/opt/citysim-rl")


def sha(path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source(rel):
    local = ARCHIVE / "code" / rel
    if local.is_file():
        return local
    if rel.parts[:2] == ("v5", "scenes"):
        return IMAGE / "datasets/V5" / rel.relative_to("v5/scenes")
    if rel.parts[0] in ("gazebo", "assets"):
        return IMAGE / rel
    raise ValueError(f"Unknown file {rel}")


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "eval"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dest = args.output.expanduser().resolve()
    if dest.exists() or ARCHIVE in dest.parents:
        parser.error("Choose a new directory outside this archive.")
    if not (IMAGE / "setup.sh").is_file():
        parser.error("The original /opt/citysim-rl image is required.")
    files = {}
    for line in (ARCHIVE / "manifests/runtime.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(name)
        src = source(rel)
        if sha(src) != digest:
            raise ValueError(f"Source hash mismatch for {src}")
        files[rel] = src
    checkpoint = ARCHIVE / "models/round-0512.zip"
    metadata = checkpoint.with_suffix(".json")
    if args.mode == "eval" and sha(checkpoint) != json.loads(metadata.read_text())["sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    dest.mkdir(parents=True, exist_ok=False)
    for folder in ("logs", "results", "smoke"):
        (dest / folder).mkdir()
    for rel, src in files.items():
        (dest / rel).parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(src, dest / rel)
    plan = dest / "provenance/plan.json"
    expected = dest / "provenance/expected-config.json"
    job = json.loads(plan.read_text())
    config = json.loads(expected.read_text())
    for key in ("output", "route_bank", "source_world_template"):
        config[key] = str(dest / Path(config[key]).relative_to(job["root"]))
    job.update(root=str(dest), run_id=dest.name)
    save(plan, job)
    save(expected, config)
    (dest / "logs/code.sha256").write_text("".join(
        f"{sha(dest / rel)}  {rel.as_posix()}\n" for rel in files))
    if args.mode == "eval":
        for src in (checkpoint, metadata):
            shutil.copy2(src, dest / "results" / src.name)
    print(f"Prepared {args.mode} directory at {dest} ({len(files)} runtime files)")


if __name__ == "__main__":
    main()
