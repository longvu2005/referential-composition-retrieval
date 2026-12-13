"""Recording-only tracking: durable local scalars, optional RNG-isolated W&B.

The journal owns event identities, including partial-epoch replay. SDK offline
sessions are segments of the same logical run; sync them in numeric order.
No model hooks, background system sampler, login, or credential persistence.
"""

from __future__ import annotations

import csv
import importlib
import json
import netrc
import os
import uuid
import warnings
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse

import torch

from rcr.common.io import atomic_write_text, sha256_file, write_json
from rcr.common.provenance import config_digest, source_digest
from rcr.common.runtime import restore_rng_state, rng_state
from rcr.common.torch_io import tensor_digest


@contextmanager
def isolated_tracking():
    """Restore Python/NumPy/CPU/initialized-CUDA RNGs even when the SDK fails."""
    state = rng_state()
    try:
        yield
    finally:
        restore_rng_state(state)


def authenticated() -> bool:
    """Credential presence only; never return, print, or persist a credential."""
    if os.environ.get("WANDB_API_KEY"):
        return True
    host = urlparse(os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai")).hostname
    try:
        entry = netrc.netrc(os.environ.get("NETRC")).authenticators(host)
        return bool(entry and entry[2])
    except (OSError, netrc.NetrcParseError):
        return False


def flatten(values, prefix=""):
    """Flatten numeric metrics, preserving evaluator names and units."""
    result = {}
    for key, value in values.items():
        name = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, dict):
            result.update(flatten(value, name))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            result[name] = value
    return result


def optimizer_metrics(optimizer, parameters):
    """Read gradients without clipping, mutating, or traversing model hooks."""
    gradients = [
        p.grad.detach().float().norm() for p in parameters if p.grad is not None
    ]
    return {
        **{f"lr/group-{i}": g["lr"] for i, g in enumerate(optimizer.param_groups)},
        "gradient_norm": float(torch.stack(gradients).norm()) if gradients else 0.0,
    }


def gpu_metrics(device):
    """Best-effort telemetry; absent CUDA/NVML/utilization never blocks a fit."""
    result = {}
    if torch.device(device).type != "cuda" or not torch.cuda.is_initialized():
        return result
    with isolated_tracking():
        for name, function in (
            ("allocated_bytes", "memory_allocated"),
            ("reserved_bytes", "memory_reserved"),
            ("peak_allocated_bytes", "max_memory_allocated"),
            ("peak_reserved_bytes", "max_memory_reserved"),
            ("utilization_percent", "utilization"),
        ):
            try:
                result[f"gpu/{name}"] = float(getattr(torch.cuda, function)(device))
            except Exception:
                pass
    return result


class Tracker:
    """One phase/seed run. Local JSONL/CSV remain active with W&B disabled.

    Journal keys deduplicate steps, epochs, tables and summaries on replay. A
    monotone SDK step also survives offline segments and checkpoint/journal gaps.
    Checkpoints carry state_dict(); the journal may safely be ahead of a saved
    optimizer boundary after an interruption.
    """

    def __init__(
        self, cfg, output, phase, *, provenance=None, split=None, backend=None
    ):
        self.output = Path(output) / "tracking"
        self.output.mkdir(parents=True, exist_ok=True)
        self.settings = cfg["wandb"]
        self.interval = self.settings["log_every_steps"]
        self.backend, self.run = None, None
        self.events, self.keys = [], set()
        self.path = self.output / "state.json"
        self.journal = self.output / "scalars.jsonl"
        root = Path(output)
        resume_files = [root / "last.pt", root / "full/last.pt"]
        if phase == "evidence":
            from rcr.whoweave.fitted import phase_path

            resume_files.append(
                phase_path(cfg, "ownership").with_name("ownership-progress.pt")
            )
        if not self.path.exists():
            for checkpoint in resume_files:
                if not checkpoint.is_file():
                    continue
                # Coarse publishes an empty progress checkpoint before starting
                # tracking. This boundary has no previous run to resume.
                try:
                    saved = torch.load(
                        checkpoint, map_location="cpu", weights_only=True
                    )
                except Exception:
                    raise ValueError(
                        "resume requires the original tracking journal/run ID"
                    ) from None
                progress = saved.get("training_state", {}).get("progress", {})
                fresh = (
                    phase == "coarse"
                    and progress.get("global_step") == 0
                    and not progress.get("tracking")
                )
                if not fresh:
                    raise ValueError(
                        "resume requires the original tracking journal/run ID"
                    )
        seed = None if phase == "evaluation" else cfg["pipeline"]["seed"]
        identity = {
            "phase": phase,
            "seed": seed,
            "split": split,
            "ablation": cfg["ablation"],
        }
        self.state = (
            json.loads(self.path.read_text())
            if self.path.exists()
            else {
                "id": uuid.uuid4().hex[:8],
                "identity": identity,
                "delivered": 0,
                "started": False,
                "last_epoch": {},
                "last_step": {},
            }
        )
        if self.state["identity"] != identity:
            raise ValueError("tracking phase/seed/split/ablation differs")
        if self.journal.exists():
            content = self.journal.read_text()
            lines = content.splitlines()
            for index, line in enumerate(lines):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    if index != len(lines) - 1:
                        raise ValueError("corrupt tracking journal") from None
                    break
                self.events.append(event)
                self.keys.add(event["key"])
                parts = event["key"].split("/")
                if parts[0] in ("epoch", "step"):
                    self.state[f"last_{parts[0]}"][parts[1]] = int(parts[2])
            if content and not content.endswith("\n"):
                atomic_write_text(
                    self.journal, "".join(json.dumps(e) + "\n" for e in self.events)
                )
        # CSV is a projection of the journal, repairable after a torn append.
        with (self.output / "scalars.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["event", "metric", "value"])
            for event in self.events:
                writer.writerows(self._csv_rows(event))
        self._persist()
        config_path = self.output / "config.json"
        previous = json.loads(config_path.read_text()) if config_path.exists() else {}
        self.config = {
            **identity,
            "scientific_config_digest": config_digest(cfg),
            "resolved_config_digest": tensor_digest(cfg),
            "source_digest": source_digest(),
            "resolved_config": cfg,
            "provenance": {**previous.get("provenance", {}), **(provenance or {})},
        }
        if (
            self.state.get("project", self.settings["project"])
            != self.settings["project"]
        ):
            raise ValueError("resume must retain the W&B project")
        write_json(self.output / "config.json", self.config)
        self._connect(backend)

    def _persist(self):
        write_json(self.path, self.state)

    def _connect(self, backend):
        mode = self.settings["mode"]
        if not self.settings["enabled"] or mode == "disabled":
            return
        with isolated_tracking():
            if mode == "auto":
                mode = "online" if authenticated() else "offline"
            try:
                self.backend = backend or importlib.import_module("wandb")
                identity = self.state["identity"]
                name = (
                    f"evaluation/{identity['split']}"
                    if identity["seed"] is None
                    else f"seed-{identity['seed']}/{identity['phase']}"
                )
                if identity["ablation"]:
                    name += f"/{identity['ablation']}"
                segment = self.output / "segments" / str(self.state.get("sessions", 0))
                segment.mkdir(parents=True, exist_ok=True)
                self.state["sessions"] = self.state.get("sessions", 0) + 1
                self._persist()
                self.run = self.backend.init(
                    project=self.settings["project"],
                    group=self.settings["group"],
                    job_type=identity["phase"],
                    name=name,
                    id=self.state["id"],
                    resume="must" if self.state["started"] else None,
                    mode=mode,
                    dir=str(segment),
                    config=self.config,
                    tags=[f"ablation={identity['ablation']}"]
                    if identity["ablation"]
                    else [],
                    settings={
                        "allow_val_change": True,
                        "x_disable_stats": True,
                        "x_disable_meta": True,
                        "disable_code": True,
                        "console": "off",
                    },
                )
                if self.run is None:
                    raise RuntimeError("W&B did not return a run")
                self.state.update(
                    started=True, mode=mode, project=self.settings["project"]
                )
                self._persist()
                self.run.define_metric("epoch")
                self.run.define_metric("*", step_metric="epoch")
                for series in (
                    "train/*",
                    "val/*",
                    "selection/*",
                    "apsi/*",
                    "gpu/*",
                    "time/*",
                ):
                    self.run.define_metric(series, step_metric="epoch")
                self.run.define_metric("step/update")
                self.run.define_metric("step/*", step_metric="step/update")
                self.run.define_metric("update")
                self.run.define_metric("ownership/*", step_metric="update")
                for namespace in ("full", *(f"fold-{k}" for k in range(5))):
                    self.run.define_metric(f"{namespace}/epoch")
                    self.run.define_metric(
                        f"{namespace}/*", step_metric=f"{namespace}/epoch"
                    )
                    self.run.define_metric(f"step/{namespace}/update")
                    self.run.define_metric(
                        f"step/{namespace}/*", step_metric=f"step/{namespace}/update"
                    )
                self._flush()
            except Exception:
                # SDK exceptions can include request headers. Never render them.
                self._close_failed()
                warnings.warn(
                    "W&B unavailable; local tracking retained",
                    RuntimeWarning,
                    stacklevel=2,
                )

    def _flush(self):
        if self.run is None:
            return
        with isolated_tracking():
            try:
                for index in range(self.state["delivered"], len(self.events)):
                    event = self.events[index]
                    if event["kind"] == "summary":
                        self.run.summary.update(event["values"])
                    elif event["kind"] == "table":
                        rows = event["values"]
                        columns = list(dict.fromkeys(k for row in rows for k in row))
                        table = self.backend.Table(
                            columns=columns,
                            data=[[row.get(k) for k in columns] for row in rows],
                        )
                        self.run.log({event["name"]: table}, step=index)
                    else:
                        self.run.log(event["values"], step=index)
                    self.state["delivered"] = index + 1
                    self._persist()
            except Exception:
                self._close_failed()
                warnings.warn(
                    "W&B delivery paused; local tracking retained",
                    RuntimeWarning,
                    stacklevel=2,
                )

    def _close_failed(self):
        failed, self.run = self.run, None
        if failed is not None:
            try:
                failed.finish()
            except Exception:
                pass

    def _record(self, key, values, kind="scalar", **extra):
        if key in self.keys:
            return False
        event = {"key": key, "kind": kind, "values": values, **extra}
        line = json.dumps(event, allow_nan=False)
        with self.journal.open("a") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        csv_path = self.output / "scalars.csv"
        header = not csv_path.exists()
        with csv_path.open("a", newline="") as handle:
            writer = csv.writer(handle)
            if header:
                writer.writerow(["event", "metric", "value"])
            writer.writerows(self._csv_rows(event))
        self.keys.add(key)
        self.events.append(event)
        self._persist()
        self._flush()
        return True

    @staticmethod
    def _csv_rows(event):
        values = event["values"]
        if isinstance(values, dict):
            return [(event["key"], k, v) for k, v in flatten(values).items()]
        return [
            (event["key"], f"row-{i}/{k}", v)
            for i, row in enumerate(values)
            for k, v in flatten(row).items()
        ]

    def epoch(self, epoch, values, *, namespace=""):
        prefix = f"{namespace}/" if namespace else ""
        recorded = self._record(
            f"epoch/{namespace}/{epoch}",
            {f"{prefix}epoch": epoch, **{f"{prefix}{k}": v for k, v in values.items()}},
        )
        if recorded:
            self.state["last_epoch"][namespace] = epoch
            self._persist()

    def step(self, step, values, *, namespace=""):
        if step % self.interval:
            return
        prefix = f"step/{namespace}/" if namespace else "step/"
        recorded = self._record(
            f"step/{namespace}/{step}",
            {f"{prefix}update": step, **{f"{prefix}{k}": v for k, v in values.items()}},
        )
        if recorded:
            self.state["last_step"][namespace] = step
            self._persist()

    def update(self, update, values):
        self._record(f"ownership/{update}", {"update": update, **values})

    def event(self, key, values):
        self._record(f"event/{key}", values)

    def summary(self, values):
        self._record(f"summary/{tensor_digest(values)}", values, "summary")

    def table(self, name, rows):
        self._record(f"table/{name}/{tensor_digest(rows)}", rows, "table", name=name)

    def selection(self, best, checkpoint, table):
        checkpoint = Path(checkpoint)
        directory = checkpoint.parent
        if self.state["identity"]["phase"] == "grounding":
            directory /= "full"
        enriched = []
        for row in table:
            snapshot = directory / f"epoch-{row['epoch']}.pt"
            enriched.append(
                {
                    **row,
                    **(
                        {
                            "checkpoint": str(snapshot),
                            "checkpoint_sha256": sha256_file(snapshot),
                        }
                        if snapshot.is_file()
                        else {}
                    ),
                }
            )
        self.table("selection_table", enriched)
        self.summary(
            {
                "best_epoch": best["epoch"],
                "best_checkpoint": str(checkpoint),
                "best_checkpoint_sha256": sha256_file(checkpoint),
                "selection": best,
            }
        )

    def state_dict(self):
        return json.loads(json.dumps(self.state))

    def check_resume(self, saved):
        if saved is not None and saved["id"] != self.state["id"]:
            raise ValueError("resume requires the original tracking journal/run ID")

    def provenance(self, values):
        self.config["provenance"].update(values)
        write_json(self.output / "config.json", self.config)
        self.summary({"provenance": self.config["provenance"]})
        if self.run is not None:
            with isolated_tracking():
                try:
                    self.run.config.update(
                        {"provenance": self.config["provenance"]}, allow_val_change=True
                    )
                except Exception:
                    pass

    def finish(self):
        if self.run is not None:
            with isolated_tracking():
                try:
                    self.run.finish()
                except Exception:
                    warnings.warn(
                        "W&B finish failed; local tracking retained",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            self.run = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.finish()


def fitted_metrics(values, prefix=""):
    """Small tensor/statistic summaries; never send fitted tensors or RNG states."""
    result = {}
    for key, value in values.items():
        if key in ("optimizer", "sampler_state", "rng_after_probe"):
            continue
        name = f"{prefix}/{key}" if prefix else key
        if isinstance(value, dict):
            result.update(fitted_metrics(value, name))
        elif isinstance(value, (tuple, list)) and all(
            isinstance(t, torch.Tensor) for t in value
        ):
            result.update(fitted_metrics(dict(enumerate(value)), name))
        elif (
            isinstance(value, (tuple, list))
            and value
            and all(type(v) in (int, float) for v in value)
        ):
            result.update(
                fitted_metrics(
                    {"values": torch.tensor(value, dtype=torch.float64)}, name
                )
            )
        elif isinstance(value, torch.Tensor) and value.numel():
            x = value.detach().cpu().double()
            result.update(
                {
                    f"{name}/numel": x.numel(),
                    f"{name}/mean": float(x.mean()),
                    f"{name}/std": float(x.std(unbiased=False)),
                    f"{name}/min": float(x.min()),
                    f"{name}/max": float(x.max()),
                }
            )
        elif isinstance(value, (int, float)):
            result[name] = value
    return result


def track_evaluation_summary(cfg, path):
    """Publish the aggregator's saved rows verbatim, with no metrics recomputation."""
    summary = json.loads(Path(path).read_text())
    for split in ("val", "test"):
        rows = [row for row in summary["rows"] if row["split"] == split]
        if not rows:
            continue
        # One run per split for the whole cohort (including ablation/base rows).
        from copy import deepcopy

        cohort_cfg = deepcopy(cfg)
        cohort_cfg["ablation"] = None
        folder = Path(cfg["pipeline"]["output_root"]) / "evaluation" / split
        with Tracker(cohort_cfg, folder, "evaluation", split=split) as tracker:
            tracker.table(
                "results",
                [
                    {
                        **{
                            k: v
                            for k, v in row.items()
                            if k not in ("metrics", "delta")
                        },
                        **_evaluation_scalars(row),
                    }
                    for row in rows
                ],
            )
            tracker.summary(
                {
                    "summary_file": str(path),
                    "summary_sha256": sha256_file(path),
                    "std_ddof": summary["std_ddof"],
                    "manifests": summary["manifests"],
                    "selection_records": summary["selection_records"],
                }
            )
            for row in rows:
                label = f"{row['configuration']}/{row['row_type']}"
                if "fit_seed" in row:
                    label += f"/seed-{row['fit_seed']}"
                tracker.event(
                    f"summary/{tensor_digest(row)}/{label}",
                    {
                        f"{split}/{label}/{k}": v
                        for k, v in _evaluation_scalars(row).items()
                    },
                )


def _evaluation_scalars(row):
    values = flatten(row.get("metrics", {}))
    for metric, interval in row.get("delta", {}).items():
        values.update(
            {
                f"delta/{metric}/{label}": value
                for label, value in zip(
                    ("estimate", "ci_low", "ci_high"), interval, strict=True
                )
            }
        )
    return values
