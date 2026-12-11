#!/usr/bin/env python3
"""Restore the CW2 checkpoints from the public GitHub release.

The submission zip ships the four seed-42 checkpoints only (Learning Mall caps an
upload at 250 MB). The remaining eight, and a complete twelve-file set, are published
in a public release. This script downloads the ones that are missing, verifies each
against models/CHECKSUMS.sha256, and places it in models/.

Standard library only; no third-party packages and no git needed.
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

OWNER = "Bnanaer740726"
REPO = "AIP201TC-CW2-2470669-pthFiles"
TAG = "v1.0-cw2"
BASE_URL = f"https://github.com/{OWNER}/{REPO}/releases/download/{TAG}"

METHODS = ("scratch", "frozen_random", "frozen", "finetune")
SEEDS = (42, 43, 44)
CHUNK = 1 << 20


def all_names():
    return [f"{method}_seed{seed}.pth" for method in METHODS for seed in SEEDS]


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def read_checksums(models_dir):
    path = models_dir / "CHECKSUMS.sha256"
    if not path.is_file():
        return {}
    table = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            table[parts[-1].lstrip("*")] = parts[0].lower()
    return table


def download(name, models_dir, base_url, expected):
    url = f"{base_url}/{name}"
    target = models_dir / name
    partial = target.with_name(target.name + ".part")
    print(f"  {name}: downloading", flush=True)
    interactive = sys.stdout.isatty()
    next_mark = 0
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            with open(partial, "wb") as handle:
                while True:
                    block = response.read(CHUNK)
                    if not block:
                        break
                    handle.write(block)
                    done += len(block)
                    if not total:
                        continue
                    if interactive:
                        # single rewritable line when a human is watching
                        print(
                            f"\r    {done / total:6.1%}  {done / 1048576:6.1f} / "
                            f"{total / 1048576:6.1f} MB",
                            end="",
                            flush=True,
                        )
                    elif done * 100 // total >= next_mark:
                        # plain lines when stdout is captured, e.g. redirected to a log
                        print(
                            f"    {done * 100 // total:3d}%  {done / 1048576:6.1f} / "
                            f"{total / 1048576:6.1f} MB",
                            flush=True,
                        )
                        next_mark += 25
        if total and interactive:
            print()
    except Exception as error:  # noqa: BLE001 - report and continue with other files
        partial.unlink(missing_ok=True)
        try:
            print(f"    FAILED: {error}")
        except UnicodeEncodeError:
            print(f"    FAILED: {type(error).__name__} (message not printable in this console)")
        return False

    actual = sha256_of(partial)
    if expected and actual != expected:
        partial.unlink(missing_ok=True)
        print(f"    FAILED: checksum mismatch\n      expected {expected}\n      actual   {actual}")
        return False
    partial.replace(target)
    print(f"    ok  {actual}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Download CW2 checkpoints from the public GitHub release.",
        epilog=(
            "examples:\n"
            "  python tools/fetch_models.py            fetch every checkpoint that is missing\n"
            "  python tools/fetch_models.py --all      fetch all twelve\n"
            "  python tools/fetch_models.py --method frozen --seed 43 --seed 44\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--models-dir",
        default=str(Path(__file__).resolve().parent.parent / "models"),
        help="directory holding the checkpoints (default: ../models next to this script)",
    )
    parser.add_argument("--all", action="store_true", help="fetch all twelve checkpoints")
    parser.add_argument("--method", choices=METHODS, help="restrict to one method")
    parser.add_argument(
        "--seed",
        type=int,
        action="append",
        choices=SEEDS,
        help="seed to fetch; repeatable (default: 42 when --method is given)",
    )
    parser.add_argument("--force", action="store_true", help="re-download files that already exist")
    parser.add_argument("--base-url", default=BASE_URL, help="override the release URL")
    args = parser.parse_args()

    models_dir = Path(args.models_dir).resolve()
    if not models_dir.is_dir():
        sys.exit(f"error: {models_dir} does not exist")

    if args.all:
        wanted = all_names()
    elif args.method:
        seeds = args.seed or [42]
        wanted = [f"{args.method}_seed{seed}.pth" for seed in seeds]
    else:
        wanted = all_names()

    checksums = read_checksums(models_dir)
    print(f"models directory: {models_dir}")
    print(f"release: {args.base_url}\n")

    present = verified = fetched = failed = 0
    for name in wanted:
        target = models_dir / name
        expected = checksums.get(name)
        if target.is_file() and not args.force:
            if expected is None:
                print(f"  {name}: present, no checksum on record, skipped")
                present += 1
                continue
            if sha256_of(target) == expected:
                print(f"  {name}: present, checksum ok")
                present += 1
                verified += 1
                continue
            print(f"  {name}: present but checksum mismatch, re-downloading")
        if download(name, models_dir, args.base_url, expected):
            fetched += 1
            verified += 1
        else:
            failed += 1

    print(
        f"\nsummary: {verified}/{len(wanted)} verified "
        f"({present} already present, {fetched} downloaded, {failed} failed)"
    )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
