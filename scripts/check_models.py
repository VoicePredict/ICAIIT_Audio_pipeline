#!/usr/bin/env python3
import hashlib
import json
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {Path(sys.argv[0]).name} /path/to/models")
        return 2
    root = Path(sys.argv[1]).expanduser().resolve()
    if not root.is_dir():
        print(f"missing dir: {root}")
        return 2

    manifest = Path(__file__).with_name("check_models_manifest.json")
    expected = json.loads(manifest.read_text(encoding="utf-8"))
    actual = {
        str(p.relative_to(root)): {"size": p.stat().st_size, "sha256": sha256(p)}
        for p in sorted(root.rglob("*"))
        if p.is_file() and ".cache" not in p.parts
    }

    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    mismatch = sorted(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])

    for label, items in (("missing", missing), ("extra", extra)):
        if items:
            print(label + ":")
            for item in items:
                print(" ", item)
    if mismatch:
        print("mismatch:")
        for item in mismatch:
            print(" ", item, expected[item], actual[item])

    if missing or extra or mismatch:
        return 1
    print(f"OK: {len(expected)} files match in {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
