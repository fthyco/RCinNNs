"""Archive a frozen Actions inventory; preserve ZIP bytes and unique missing evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT / "experiments" / "execution_archive"
INVENTORY = ARCH / "actions_inventory.json"
REPO = os.environ.get("GITHUB_REPOSITORY", "fthyco/RCinNNs")
PRIORITY = [47486680868,47486152531,47484410057,47391480130,47379292448,47326883919,47324911295,47322940999,47320302733,47316553137,47314367909]
LOCK = Lock()
MAX_PACK = 22 * 1024 * 1024
TAG = "experimental-evidence-20261211"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def gh(*args):
    return subprocess.check_output(["gh", *args])


def download(a, out):
    dest = out / (str(a["id"]) + ".zip")
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        for attempt in range(8):
            with tmp.open("wb") as f:
                proc = subprocess.run(
                    ["gh", "api", f"repos/{REPO}/actions/artifacts/{a['id']}/zip"],
                    stdout=f, stderr=subprocess.PIPE
                )
            if proc.returncode == 0:
                tmp.replace(dest)
                break
            err = proc.stderr.decode(errors="replace")
            tmp.unlink(missing_ok=True)
            if "rate limit" in err.lower() or "HTTP 429" in err:
                print("Rate limit; retrying after reset window", flush=True)
                time.sleep(3700)
            elif attempt < 7:
                time.sleep(min(60, 2 ** attempt))
            else:
                raise RuntimeError(f"{a['id']}: {err}")
        if not dest.exists():
            raise RuntimeError(f"Download not completed: {a['id']}")
    data = dest.read_bytes()
    actual = sha(data)
    if a["digest"] and a["digest"] != "sha256:" + actual:
        raise ValueError(f"Provider hash mismatch: {a['id']}")
    if len(data) != a["size"]:
        raise ValueError(f"Size mismatch: {a['id']}")
    with zipfile.ZipFile(dest) as z:
        if z.testzip() is not None:
            raise ValueError(f"CRC mismatch: {a['id']}")
    print("verified", a["id"], a["name"], flush=True)
    return {**a, "sha256": actual, "provider_verified": bool(a["digest"])}


def priority_evidence(rows, out):
    # Hash all existing tracked files, preserving path identity in the manifest.
    known = {}
    for path in subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).split(b"\0"):
        if not path:
            continue
        p = ROOT / os.fsdecode(path)
        if p.is_file() and not p.is_symlink():
            known.setdefault(sha(p.read_bytes()), str(p.relative_to(ROOT)))
    manifest = []
    for a in rows:
        group = "sic" if a["run_id"] in PRIORITY[:3] else "joint"
        with zipfile.ZipFile(out / (str(a["id"]) + ".zip")) as z:
            for i, member in enumerate(z.infolist()):
                if member.is_dir():
                    continue
                name = PurePosixPath(member.filename)
                if name.is_absolute() or ".." in name.parts:
                    raise ValueError(f"Unsafe archive path: {member.filename}")
                data = z.read(member)
                h = sha(data)
                record = {"artifact_id": a["id"], "run_id": a["run_id"],
                          "member": member.filename, "sha256": h, "bytes": len(data)}
                if name.suffix.lower() in {".json", ".jsonl", ".csv", ".tsv", ".txt", ".md", ".yaml", ".yml", ".npz", ".npy"} and len(data) <= 22 * 1024 * 1024:
                    if h not in known:
                        dest = ARCH / group / "evidence" / str(a["run_id"]) / str(a["id"]) / (str(i) + "_" + name.name)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(data)
                        known[h] = str(dest.relative_to(ROOT))
                    record["canonical_path"] = known[h]
                else:
                    record["canonical_path"] = None
                manifest.append(record)
    write_json(ARCH / "recovered_numeric_manifest.json", {"scope": "Successful SIC and joint-optimality runs; exact-byte deduplication only. All other members preserved in original ZIPs.", "members": manifest, "verified_artifacts": rows})
    print("Priority evidence members:", len(manifest), flush=True)


def publish(rows, out, packs):
    # Original ZIPs are nested without recompression, once per exact digest.
    packs.mkdir(parents=True, exist_ok=True)
    group = []
    size = 0
    canonical = {}
    package_index = []
    def flush():
        nonlocal group, size
        if not group:
            return
        path = packs / f"evidence-{len(package_index)+1:03d}.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as pack:
            for a in group:
                member = f"{a['id']}.zip"
                pack.write(out / member, member)
                canonical[a["sha256"]] = {"asset": path.name, "member": member}
        with zipfile.ZipFile(path) as pack:
            assert pack.testzip() is None
            for a in group:
                assert sha(pack.read(f"{a['id']}.zip")) == a["sha256"]
        package_index.append({"asset": path.name, "bytes": path.stat().st_size, "sha256": sha(path.read_bytes())})
        group, size = [], 0
    seen = set()
    for a in rows:
        if a["sha256"] in seen:
            continue
        if size + a["size"] + 1024 > MAX_PACK:
            flush()
        group.append(a)
        size += a["size"] + 1024
        seen.add(a["sha256"])
    flush()
    manifest = {"repository": REPO, "release_tag": TAG, "artifact_count": len(rows),
                "unique_zip_count": len(seen), "packages": package_index,
                "artifacts": [{**a, **canonical[a["sha256"]]} for a in rows]}
    write_json(packs / "manifest.json", manifest)
    # No publish until every frozen artifact is verified and packed.
    subprocess.run(["gh", "release", "create", TAG, "--repo", REPO, "--target", "experiment",
                    "--draft", "--title", "Experimental evidence archive (2026-12-11)",
                    "--notes", "Original Actions ZIP bytes, preserved with SHA-256 and CRC checks. Includes failed and partial runs as provenance, not new scientific confirmations."], check=True)
    for path in sorted(packs.iterdir()):
        subprocess.run(["gh", "release", "upload", TAG, str(path), "--repo", REPO], check=True)
    release = json.loads(gh("release", "view", TAG, "--repo", REPO, "--json", "assets"))
    assets = {a["name"]: a["size"] for a in release["assets"]}
    expected = {p.name: p.stat().st_size for p in packs.iterdir()}
    if assets != expected:
        raise ValueError("Release asset inventory mismatch")
    subprocess.run(["gh", "release", "edit", TAG, "--repo", REPO, "--draft=false"], check=True)
    write_json(ARCH / "durable_artifact_manifest.json", manifest)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["priority", "full"], required=True)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    inventory = json.loads(INVENTORY.read_text())["artifacts"]
    assert len(inventory) == len({a["id"] for a in inventory}) == 1195
    selected = [a for a in inventory if args.phase == "full" or a["run_id"] in PRIORITY]
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(lambda a: download(a, args.out), selected))
    if args.phase == "priority":
        priority_evidence(rows, args.out)
    else:
        publish(rows, args.out, args.out.parent / "packs")


if __name__ == "__main__":
    main()
