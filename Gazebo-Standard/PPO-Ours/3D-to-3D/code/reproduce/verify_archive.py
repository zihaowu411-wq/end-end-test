"""Verify the contents of the 3D-to-3D archive against the recorded hashes."""
from hashlib import sha256
from pathlib import Path


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    entries = (project / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    errors = []
    for line in entries:
        expected, relative = line.split("  ", 1)
        path = project / relative
        if not path.is_file():
            errors.append(f"Missing: {relative}")
        elif file_hash(path) != expected:
            errors.append(f"Checksum mismatch: {relative}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Verified {len(entries)} archived files.")


if __name__ == "__main__":
    main()
