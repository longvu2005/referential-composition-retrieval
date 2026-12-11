"""Append-only experiment ledger: runs/rcr-sigir-20261208/ledger.jsonl."""

import json
import subprocess
from datetime import UTC, datetime


def record(experiment, *, ledger_path=None, **fields):
    """Append one entry; ``experiment`` is the id, e.g. "E001"."""
    if ledger_path is None:
        from scripts.experiments.sigir.base import OUT

        ledger_path = OUT / "ledger.jsonl"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    row = {
        "id": experiment,
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "parent_commit": commit,
        **fields,
    }
    with open(ledger_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row
