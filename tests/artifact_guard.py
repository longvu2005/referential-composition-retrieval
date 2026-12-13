"""Fail writes before opening a real research artifact, including Python children."""

import os
import sys
from pathlib import Path

ACTIVE_ROOTS = ()


def audit_write(event, args):
    if not ACTIVE_ROOTS:
        return
    paths = ()
    descriptors = ()
    if event == "open":
        path, mode, flags = args
        if (mode and any(c in mode for c in "wax+")) or flags & (
            os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
        ):
            paths = (path,)
    elif event in {
        "os.remove",
        "os.rmdir",
        "os.mkdir",
        "os.truncate",
        "os.chmod",
        "os.utime",
    }:
        paths = args[:1]
        if event in {"os.remove", "os.rmdir"}:
            descriptors = args[1:2]
        elif event == "os.utime":
            descriptors = args[3:4]
        elif event in {"os.mkdir", "os.chmod"}:
            descriptors = args[2:3]
    elif event in {"os.rename", "os.link"}:
        paths, descriptors = args[:2], args[2:4]
    elif event == "os.symlink":
        paths, descriptors = args[1:2], args[2:3]
    for index, value in enumerate(paths):
        if isinstance(value, (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(value))
            descriptor = descriptors[index] if index < len(descriptors) else None
            if not path.is_absolute() and descriptor is not None and descriptor >= 0:
                path = descriptor_path(descriptor) / path
            path = path.resolve()
            if any(path == root or root in path.parents for root in ACTIVE_ROOTS):
                raise AssertionError(
                    f"test attempted {event} on protected research artifact: {path}"
                )


def descriptor_path(fd):
    """Resolve fd-relative mutations (e.g. shutil.rmtree) to the actual directory."""
    if sys.platform == "darwin":
        import fcntl

        return Path(os.fsdecode(fcntl.fcntl(fd, 50, bytes(1024)).split(b"\0", 1)[0]))
    return Path(os.readlink(f"/proc/self/fd/{fd}"))


sys.addaudithook(audit_write)
