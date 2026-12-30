"""What the last run of a folder says about its memory, and the fingerprint of its numbers."""

import hashlib
import json
import sys
from pathlib import Path

folder = max(Path(sys.argv[1]).iterdir(), key=lambda one: one.stat().st_mtime)
manifest = json.loads((folder / "manifest.json").read_text())
spent = {key: manifest[key] for key in ("memory_mb", "largest_process_mb", "duration_s")}
digits = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()[:12] for name in ("indicators.csv", "week.csv")}
print(f"{sys.argv[2]:<28}", spent, digits, flush=True)
