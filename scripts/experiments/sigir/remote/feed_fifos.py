"""Replay uploaded reference-image tar shards into the bank's FIFOs, one tar stream each.

FIFO k receives the members of shards k, k + F, k + 2F, ... re-packed into a single tar
stream (a tar reader stops at the first archive's end marker, so shards cannot simply be
concatenated). Usage: python feed_fifos.py <shard dir> <fifo> [<fifo> ...]
"""

import sys
import tarfile
import threading
from pathlib import Path


def feed(fifo, shards):
    count = 0
    with open(fifo, "wb") as handle, tarfile.open(fileobj=handle, mode="w|") as out:
        for shard in shards:
            with tarfile.open(shard, mode="r") as tar:
                for member in tar:
                    out.addfile(member, tar.extractfile(member))
                    count += 1
    print(f"{fifo}: {count} images from {len(shards)} shards", flush=True)


def main():
    shards = sorted(Path(sys.argv[1]).glob("part*.tar"))
    fifos = sys.argv[2:]
    threads = [threading.Thread(target=feed, args=(f, shards[k :: len(fifos)])) for k, f in enumerate(fifos)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("all FIFOs fed", flush=True)


if __name__ == "__main__":
    main()
