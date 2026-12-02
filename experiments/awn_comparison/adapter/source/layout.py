import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference/T123_campaign"
REP = REF / "experiments/representational_complexity"
SEQ = REF / "experiments/priority_investigations/round6"
PLAN = ROOT / "manifests/campaign.json"
PROFILES = ("homogeneous", "heterogeneous", "localized", "boundary", "away")
QUALITY = ("representative", "redundant", "undercovered", "informative")
STEPS = (2000, 4000, 6000, 8000)
PIN = "c42ca65d3586e04faf03a45e808c56c40e09fa56"
AWN = "8f9b23648678990dda9c46d2845d06d14c8431e1"

def read(path):
    return json.loads(Path(path).read_text())

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
