"""Verify the preserved original release manifest; never deserialize artifacts."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main() -> int:
    manifest = json.loads((ROOT / "aegis_final_release_manifest.json").read_text())
    counts = {"verified": 0, "missing": 0, "mismatch": 0}
    for name, expected in manifest["files"].items():
        p = ROOT / name
        if not p.is_file():
            status = "missing"
        else:
            status = "verified" if digest(p) == expected else "mismatch"
        counts[status] += 1
        print(f"{status.upper():9} {name}")
    print(counts)
    if counts["missing"] or counts["mismatch"]:
        print("Restore required original files before starting the final runtime.")
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
