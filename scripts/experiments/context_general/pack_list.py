"""Pack resized originals (long side <= 768, JPEG q85) of listed images as a tar.

Usage: python -m scripts.experiments.context_general.pack_list <paths.txt> <shard>
       <shards>
"""

import io
import sys
import tarfile

from scripts.experiments.context_optim.pack_images import encode


def main():
    paths = open(sys.argv[1]).read().split()
    shard, shards = int(sys.argv[2]), int(sys.argv[3])
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as tar:
        for k, path in enumerate(paths):
            if k % shards != shard:
                continue
            data, _, _ = encode(path)
            info = tarfile.TarInfo(path)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


if __name__ == "__main__":
    main()
