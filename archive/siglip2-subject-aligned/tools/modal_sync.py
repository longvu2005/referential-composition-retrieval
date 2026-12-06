"""Upload missing immutable files to a Modal Volume, verifying existing contents."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath


def local_files(source):
    root = Path(source).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("source must be a directory")
    if (root / ".building").exists():
        raise ValueError("finish the cache build before uploading")
    result = {}
    visited = set()
    for directory, folders, files in os.walk(root, followlinks=True):
        resolved = Path(directory).resolve()
        if resolved in visited:
            raise ValueError(f"directory is linked more than once: {directory}")
        visited.add(resolved)
        folders[:] = sorted(name for name in folders if not name.startswith("."))
        if ".building" in files:
            raise ValueError(f"unfinished cache: {directory}")
        for name in sorted(files):
            if name.startswith(".") or name.endswith((".tmp", ".part", ".pyc")):
                continue
            path = Path(directory) / name
            if not path.is_file():
                raise ValueError(f"not a readable file: {path}")
            result[path.relative_to(root).as_posix()] = path
    if not result:
        raise ValueError("source has no uploadable files")
    return result


def content_hash(chunks):
    value = hashlib.sha256()
    for chunk in chunks:
        value.update(chunk)
    return value.hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return content_hash(iter(lambda: stream.read(8 * 1024 * 1024), b""))


def sync(volume, files, destination, *, missing_error, batch_size=256):
    """Never replace data files; interrupted uploads can be adopted by SHA256."""
    destination = PurePosixPath("/") / destination.lstrip("/")
    if ".." in destination.parts or str(destination).startswith("/.rcr-sync"):
        raise ValueError("invalid remote destination")
    key = hashlib.sha256(str(destination).encode()).hexdigest()
    manifest_path = f"/.rcr-sync/{key}.json"
    try:
        manifest = json.loads(b"".join(volume.read_file(manifest_path)))
    except missing_error:
        manifest = {}
    try:
        existing = {
            "/" + item.path.lstrip("/"): item
            for item in volume.iterdir(str(destination))
        }
    except missing_error:
        existing = {}
    pending = []
    skipped = 0

    def publish():
        with volume.batch_upload(force=True) as batch:
            batch.put_file(
                io.BytesIO(json.dumps(manifest, sort_keys=True).encode()), manifest_path
            )

    def upload():
        if not pending:
            return
        with volume.batch_upload(force=False) as batch:
            for local, remote, _fingerprint, _modified in pending:
                batch.put_file(str(local), remote)
        for local, remote, fingerprint, modified in pending:
            if local.stat().st_mtime_ns != modified:
                raise ValueError(f"source changed during upload: {local}")
            manifest[remote] = fingerprint
        publish()
        print(f"Uploaded {len(pending)} files; {skipped} already present", flush=True)
        pending.clear()

    uploaded = 0
    for relative, local in files.items():
        remote = str(destination / relative)
        stat = local.stat()
        fingerprint = {"size": stat.st_size, "sha256": file_hash(local)}
        if remote in existing:
            if existing[remote].size != fingerprint["size"]:
                raise ValueError(
                    f"existing file has different size: {remote}; use a new destination"
                )
            known = manifest.get(remote)
            if known is None:
                known = {
                    "size": existing[remote].size,
                    "sha256": content_hash(volume.read_file(remote)),
                }
            if known != fingerprint:
                raise ValueError(
                    f"existing file has different content: {remote}; "
                    "use a new destination"
                )
            manifest[remote] = fingerprint
            skipped += 1
            continue
        if local.stat().st_mtime_ns != stat.st_mtime_ns:
            raise ValueError(f"source changed during hashing: {local}")
        pending.append((local, remote, fingerprint, stat.st_mtime_ns))
        uploaded += 1
        if len(pending) >= batch_size:
            upload()
    upload()
    publish()
    return {"uploaded": uploaded, "skipped": skipped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--volume", required=True)
    parser.add_argument("--destination", default="/")
    parser.add_argument(
        "--upload", action="store_true", help="Write to the named Volume"
    )
    args = parser.parse_args()
    files = local_files(args.source)
    print(
        json.dumps(
            {
                "files": len(files),
                "GiB": sum(p.stat().st_size for p in files.values()) / 1024**3,
                "volume": args.volume,
                "destination": args.destination,
            },
            indent=2,
        )
    )
    if not args.upload:
        print("Local plan only. Pass --upload to connect and transfer missing files.")
        return
    import modal

    volume = modal.Volume.from_name(args.volume)
    print(
        sync(
            volume,
            files,
            args.destination,
            missing_error=(FileNotFoundError, modal.exception.NotFoundError),
        )
    )


if __name__ == "__main__":
    main()
