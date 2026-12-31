"""Local launcher for the original final runtime. Public sharing is disabled."""
import sys
from pathlib import Path
from verify_release import main as verify

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    if verify():
        raise SystemExit("Original release is incomplete; see docs/ARTIFACTS.md.")
    sys.path.insert(0, str(ROOT / "runtime"))
    from aegis_final_bootstrap import launch_final
    launch_final(str(ROOT), share=False)
