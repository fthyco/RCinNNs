"""Archive original Actions ZIP bytes outside the checkout using authenticated gh."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "fthyco/RCinNNs"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(repo, run_ids):
    endpoints = ([f"repos/{repo}/actions/runs/{i}/artifacts" for i in run_ids]
                 if run_ids else [f"repos/{repo}/actions/artifacts"])
    by_id = {}
    for endpoint in endpoints:
        raw = subprocess.check_output(["gh", "api", "--paginate", "--slurp",
                                       endpoint + "?per_page=100"])
        for page in json.loads(raw):
            for artifact in page["artifacts"]:
                by_id[artifact["id"]] = artifact
    return sorted(by_id.values(), key=lambda a: a["id"])


def check_zip(path, expected):
    actual = sha256(path)
    if expected and actual != expected:
        raise ValueError("SHA-256 mismatch")
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad is not None:
            raise ValueError(f"CRC mismatch: {bad}")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--run", type=int, action="append", default=[],
                        help="Optional run ID; repeat to filter. Default: all available artifacts.")
    args = parser.parse_args()
    out = args.out.expanduser().resolve()
    if out == ROOT or ROOT in out.parents:
        parser.error("Choose a backup directory outside this Git checkout.")
    out.mkdir(parents=True, exist_ok=True)
    records = []
    failures = 0
    for a in inventory(args.repo, args.run):
        aid = a["id"]
        digest = a.get("digest") or ""
        expected = digest.removeprefix("sha256:") if digest.startswith("sha256:") else None
        dest = out / f"{aid}.zip"
        tmp = out / f"{aid}.zip.part"
        row = {"id": aid, "name": a["name"], "expires_at": a.get("expires_at"),
               "provider_sha256": expected, "file": dest.name}
        try:
            if dest.exists():
                row["sha256"] = check_zip(dest, expected)
                row["status"] = "existing_verified" if expected else "existing_crc_only"
            elif a.get("expired"):
                row["status"] = "expired"
                failures += 1
            else:
                with tmp.open("wb") as stream:
                    subprocess.run(["gh", "api", f"repos/{args.repo}/actions/artifacts/{aid}/zip"],
                                   stdout=stream, check=True)
                row["sha256"] = check_zip(tmp, expected)
                tmp.replace(dest)
                row["status"] = "downloaded_verified" if expected else "downloaded_crc_only"
        except (OSError, ValueError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
            row["status"] = "failed"
            row["error"] = str(exc)
            failures += 1
        finally:
            tmp.unlink(missing_ok=True)
        records.append(row)
        print(aid, row["status"], a["name"], flush=True)
        # Save progress after each artifact, preserving original ZIPs.
        report = out / "manifest.json.tmp"
        report.write_text(json.dumps({"repository": args.repo, "artifacts": records},
                                     indent=2) + "\n")
        report.replace(out / "manifest.json")
    print(f"Listed {len(records)} artifacts; failures/expired: {failures}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
