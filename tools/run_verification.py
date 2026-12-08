"""Verify closed JSONL shards while preparation runs, then finalize the full check."""

import argparse
import json
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "prepared_folder")
    args = parser.parse_args()
    folder = args.folder.resolve()
    verifier = ROOT / "tools" / "verify_dataset.mjs"
    watching_preparation = not (folder / "preparation_summary.json").exists()
    while True:
        if (folder / "preparation_summary.json").exists():
            command = ["node", str(verifier), str(folder)]
            if watching_preparation:
                command.append("--resume")
            subprocess.run(command, check=True)
            return
        all_shards = sorted((folder / "jsonl").glob("*.jsonl"))
        latest = {item.name.split("-")[0]: item.name for item in all_shards}
        closed = {item.name for item in all_shards if latest[item.name.split("-")[0]] != item.name}
        progress = folder / "verification_progress.json"
        try:
            checked = {item["shard"] for item in json.loads(progress.read_text())["shards"]} if progress.exists() else set()
        except json.JSONDecodeError:
            time.sleep(1)
            continue
        if closed - checked:
            subprocess.run(["node", str(verifier), str(folder), "--closed-shards"], check=True)
        else:
            time.sleep(5)


if __name__ == "__main__":
    main()
