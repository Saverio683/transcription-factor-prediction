"""Fetch the pinned source and explicitly budgeted official Figshare archives."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import time_ns
from zipfile import ZipFile

from scripts.remote_zip import RemoteZipReader

REPOSITORY = "https://github.com/lieboldj/StrucTFactor.git"
COMMIT = "c1333b37c0d0c0864b3d3c0985c431edd0da98ef"
SOURCE = Path("vendor/StrucTFactor")
ARCHIVES = {"datasets": ("47121292", "datasets.zip"),
            "weights": ("47121310", "pre-trained_models.zip")}


def verify_checkout(source: Path) -> None:
    """Fail if the checkout is not the pinned upstream commit."""
    actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if actual != COMMIT:
        raise ValueError(f"Expected StrucTFactor commit {COMMIT}, found {actual}")
    if subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip():
        raise ValueError("StrucTFactor checkout has tracked modifications")


def acquire_source() -> None:
    """Fetch only the pinned commit and publish the completed checkout."""
    if SOURCE.exists():
        verify_checkout(SOURCE)
        return
    SOURCE.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=SOURCE.parent) as temp:
        checkout = Path(temp) / "checkout"
        subprocess.run(["git", "init", "-q", str(checkout)], check=True)
        git = ["git", "-C", str(checkout)]
        subprocess.run([*git, "fetch", "--depth=1", REPOSITORY, COMMIT], check=True)
        subprocess.run([*git, "checkout", "--detach", "FETCH_HEAD"], check=True)
        verify_checkout(checkout)
        checkout.rename(SOURCE)


def figshare_url(file_id: str) -> str:
    """Request a fresh Figshare redirect to its short-lived storage URL."""
    return f"https://ndownloader.figshare.com/files/{file_id}?request={time_ns()}"


def download(kind: str, max_bytes: int) -> None:
    """Stream an archive with a size cap and publish only a ZIP that opens."""
    file_id, name = ARCHIVES[kind]
    directory = Path("data/archives")
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / name
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=directory) as temp:
        partial = Path(temp) / name
        url = figshare_url(file_id)
        subprocess.run(["curl", "-fL", "--connect-timeout", "15", "--max-filesize",
                        str(max_bytes), "--output", str(partial), url], check=True)
        if partial.stat().st_size > max_bytes:
            raise ValueError("Archive exceeds the requested budget")
        with ZipFile(partial) as bundle:
            print(f"{name}: {partial.stat().st_size} bytes, {len(bundle.infolist())} entries")
        digest = hashlib.sha256()
        with partial.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        print(f"SHA256 {digest.hexdigest()}")
        partial.rename(destination)


def extract_member(bundle: ZipFile, member: str, output: Path, max_bytes: int) -> None:
    """Extract one named member without trusting ZIP paths."""
    if output.exists():
        raise FileExistsError(output)
    info = bundle.getinfo(member)
    if info.is_dir() or info.file_size > max_bytes:
        raise ValueError(f"Invalid member or size exceeds budget ({info.file_size} bytes)")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        partial = Path(temp) / "member"
        with bundle.open(info) as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
        partial.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("source")
    info = commands.add_parser("info")
    info.add_argument("kind", choices=ARCHIVES)
    fetch = commands.add_parser("download")
    fetch.add_argument("kind", choices=ARCHIVES)
    fetch.add_argument("--max-bytes", type=int, required=True)
    extract = commands.add_parser("extract")
    extract.add_argument("archive", type=Path)
    extract.add_argument("member")
    extract.add_argument("output", type=Path)
    extract.add_argument("--max-bytes", type=int, required=True)
    remote = commands.add_parser("fetch-member")
    remote.add_argument("kind", choices=ARCHIVES)
    remote.add_argument("member")
    remote.add_argument("output", type=Path)
    remote.add_argument("--max-bytes", type=int, required=True, help="Maximum uncompressed bytes")
    remote.add_argument("--max-transfer", type=int, required=True, help="Maximum HTTP bytes")
    args = parser.parse_args()
    if args.command == "source":
        acquire_source()
    elif args.command == "info":
        file_id, _ = ARCHIVES[args.kind]
        headers = subprocess.check_output(
            ["curl", "-fsSL", "--connect-timeout", "15", "--max-time", "60",
             "--range", "0-0", "--max-filesize", "1024", "--dump-header", "-", "--output",
             "/dev/null", figshare_url(file_id)], text=True,
        )
        ranges = [line.strip() for line in headers.splitlines() if line.lower().startswith("content-range:")]
        if not ranges:
            raise RuntimeError("Figshare did not report the archive size")
        print(ranges[-1])
    else:
        if args.max_bytes < 1:
            parser.error("--max-bytes must be positive")
        if args.command == "download":
            download(args.kind, args.max_bytes)
        elif args.command == "extract":
            with ZipFile(args.archive) as bundle:
                extract_member(bundle, args.member, args.output, args.max_bytes)
        else:
            if args.max_transfer < 1:
                parser.error("--max-transfer must be positive")
            file_id, _ = ARCHIVES[args.kind]
            reader = RemoteZipReader(lambda: figshare_url(file_id), args.max_transfer)
            with ZipFile(reader) as bundle:
                extract_member(bundle, args.member, args.output, args.max_bytes)
            print(f"Transferred {reader.transferred} of {reader.size} ZIP bytes")


if __name__ == "__main__":
    main()
