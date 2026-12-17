#!/usr/bin/env python3
"""Check that PUBLIC_MANIFEST.json matches the files in this checkout."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "PUBLIC_MANIFEST.json"
CORE = ROOT / "src" / "nba_study"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def tracked():
    """Return the files Git tracks, or None outside a Git checkout."""
    try:
        listing = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return {name for name in listing.decode().split("\0") if name}


def problems():
    manifest = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))
    listed = manifest["sha256"]
    found = []
    for name, expected in sorted(listed.items()):
        path = ROOT / name
        if not path.is_file():
            found.append(f"listed but missing: {name}")
        elif digest(path) != expected:
            found.append(f"hash differs: {name}")
    files = tracked()
    if files is not None:
        found += [f"tracked but not listed: {name}" for name in sorted(files - set(listed) - {MANIFEST})]
        found += [f"listed but not tracked by Git: {name}" for name in sorted(set(listed) - files)]
    for name, expected in sorted(manifest["core_sha256"].items()):
        if digest(CORE / name) != expected:
            found.append(f"core module differs from the recorded pre-score hash: {name}")
    if digest(ROOT / "ANALYSIS_PLAN.md") != manifest["frozen_analysis_plan_sha256"]:
        found.append("ANALYSIS_PLAN.md differs from the recorded frozen plan")
    return found, len(listed)


def main():
    found, count = problems()
    for line in found:
        print(line)
    if found:
        return 1
    print(f"{count} listed files match {MANIFEST}; core modules and analysis plan match their recorded hashes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
