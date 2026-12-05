"""Compatibility entry point for the read-only confirmation evidence audit."""
import runpy
from pathlib import Path
if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().with_name("audit_confirmation_overlap.py")), run_name="__main__")
