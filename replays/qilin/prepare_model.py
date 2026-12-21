#!/usr/bin/env python3
"""Apply the Qilin patch to the pinned NHP-OAM source and verify the resulting model files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path, help="NHP_OAM_OAMD directory from the pinned release")
    parser.add_argument("variant", type=Path, help="replays/qilin/neural/core or replays/qilin/neural/six_hour")
    args = parser.parse_args()
    variant = args.variant.resolve()
    hashes = json.loads((variant / "model_hashes.json").read_text())
    output = variant / "model"
    for name, expected in hashes.items():
        assert sha(args.upstream / name) == expected["upstream"], name
    output.mkdir(exist_ok=False)
    for name in hashes:
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.upstream / name, target)
    subprocess.run(["patch", "-s", "-p1", "-i", str(variant / "model.patch")], cwd=output, check=True)
    for name, expected in hashes.items():
        assert sha(output / name) == expected["corrected"], name
    print(f"MODEL_PATCH_PASS {variant.name}")


if __name__ == "__main__":
    main()
