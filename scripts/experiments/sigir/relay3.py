"""Relay experiment caches GPU1 -> local -> GPU3 in parallel, md5-checked, resumable chunks.

Direct server-to-server copy is not available (key install not permitted), and one relayed
stream runs at ~1.1 MB/s, so files are cut into byte ranges sent over several ssh pipes at once.
Each chunk is verified by md5 on both ends and retried; chunks already correct are skipped, so the
script can simply be rerun after an interruption. When every chunk of a group matches, a `.ready`
marker is written on GPU3 for the job queue (queue3a.sh).

Usage: python3 relay3.py [workers]   (log: runs/rcr-sigir-20261208/e017/relay3.log)
"""

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

G1 = ["ssh", "-p", "10533", "-o", "ConnectTimeout=30", "-o", "ServerAliveInterval=30", "root@90.84.236.149"]
G3 = ["ssh", "-p", "17262", "-o", "ConnectTimeout=30", "-o", "ServerAliveInterval=30", "root@91.150.160.38"]
MINE = "/workspace/runs/rcr-sigir-20261208"
CHUNK_MB = 64
GROUPS = [  # (ready marker, files) in queue order
    (f"{MINE}/crops-train-val/.ready", [f"{MINE}/crops-train-val/index.pt"]),
    (f"{MINE}/e061/.ready", [f"{MINE}/e061/keys.pt"]),
    ("/dev/shm/e058/.ready", ["/dev/shm/e058/geometry.pt", "/dev/shm/e058/covered-train-0.npy",
                              "/dev/shm/e058/covered-train-21.npy", "/dev/shm/e058/maps-train-0.npy",
                              "/dev/shm/e058/maps-train-21.npy"]),
]
LOG = Path(__file__).resolve().parents[3] / "runs/rcr-sigir-20261208/e017/relay3.log"


def say(text):
    with LOG.open("a") as f:
        f.write(f"{time.strftime('%H:%M:%S', time.gmtime())} {text}\n")


def run(host, command, **kw):
    return subprocess.run(host + [command], capture_output=True, text=True, timeout=1800, **kw)


def md5(host, path, k):
    out = run(host, f"dd if={path} bs=1M skip={k * CHUNK_MB} count={CHUNK_MB} status=none 2>/dev/null | md5sum")
    return out.stdout.split()[0] if out.returncode == 0 and out.stdout else None


def chunk(path, k, want):
    for attempt in range(6):
        if md5(G3, path, k) == want:
            return True
        send = subprocess.Popen(G1 + [f"dd if={path} bs=1M skip={k * CHUNK_MB} count={CHUNK_MB} status=none"],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        recv = subprocess.run(G3 + [f"dd of={path} bs=1M seek={k * CHUNK_MB} conv=notrunc status=none"],
                              stdin=send.stdout, capture_output=True, timeout=1800)
        send.wait()
        say(f"{path.rsplit('/', 1)[1]} chunk {k} attempt {attempt + 1}: send rc {send.returncode}, recv rc {recv.returncode}")
        time.sleep(10)
    ok = md5(G3, path, k) == want
    if not ok:
        say(f"FAILED {path} chunk {k}")
    return ok


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    for marker, files in GROUPS:
        start = time.time()
        jobs = []
        for path in files:
            size = int(run(G1, f"stat -c %s {path}").stdout)
            parent = path.rsplit("/", 1)[0]
            # size the target to the source (truncate keeps chunks already written)
            run(G3, f"mkdir -p {parent} && touch {path} && truncate -s {size} {path}")
            count = -(-size // (CHUNK_MB << 20))
            sums = run(G1, f"for k in $(seq 0 {count - 1}); do dd if={path} bs=1M skip=$((k*{CHUNK_MB})) "
                           f"count={CHUNK_MB} status=none | md5sum | cut -c1-32; done").stdout.split()
            jobs += [(path, k, s) for k, s in enumerate(sums)]
        with ThreadPoolExecutor(workers) as pool:
            ok = all(pool.map(lambda j: chunk(*j), jobs))
        if not ok:
            say(f"group {marker} incomplete; rerun relay3.py")
            sys.exit(1)
        run(G3, f"touch {marker}")
        say(f"ready {marker} ({len(jobs)} chunks, {time.time() - start:.0f}s)")
    say("ALL DONE")


if __name__ == "__main__":
    main()
