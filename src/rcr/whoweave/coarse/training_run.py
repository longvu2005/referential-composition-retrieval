"""Persist coarse fitting, optimizer/RNG resume state and selection logs."""

from __future__ import annotations

import fcntl
import json
import signal
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm

from rcr.common.io import atomic_write_text, sha256_file, write_json
from rcr.common.torch_io import save_torch, tensor_digest
from rcr.common.tracking import Tracker, flatten, gpu_metrics, optimizer_metrics
from rcr.whoweave.coarse.contracts import (
    COARSE_ARCHITECTURE_ID,
    COARSE_CHECKPOINT_FORMAT,
)

RESUME_VERSION = 2


class TrainingInterrupted(Exception):
    """The active stage stopped at a saved boundary."""


class TrainingRun:
    """Own the files and tracking session shared by the training stages."""

    def __init__(self, cfg, output, signature, device, *, resume):
        self.cfg = cfg
        self.output = output
        self.device = device
        self.signature = tensor_digest(signature)
        self.resuming = bool(resume)
        self.path = output / "last.pt"
        self.epochs = 1
        self.step_interval = cfg["coarse"]["checkpointing"]["interval_steps"]
        self.log_interval = cfg["wandb"]["log_every_steps"]
        self.tracker = None
        self.stopping = False
        self.handlers = {}
        self.finished_checkpoint = None
        self.progress = {
            "global_step": 0,
            "fit": None,
            "history": [],
            "performance": [],
            "stages": {},
            "best": None,
            "tracking": None,
        }
        if resume:
            path = self.path if resume in (True, "auto") else Path(resume)
            self._restore(path)

    def _restore(self, path):
        if path.resolve() != self.path.resolve():
            raise ValueError(
                "resume from last.pt in coarse.output_dir with its run files"
            )
        if not path.is_file():
            raise FileNotFoundError(f"resume requires {path}")
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        state = checkpoint.get("training_state", {})
        if (
            checkpoint.get("architecture_version") != COARSE_ARCHITECTURE_ID
            or checkpoint.get("checkpoint_format") != COARSE_CHECKPOINT_FORMAT
            or state.get("version") != RESUME_VERSION
        ):
            raise ValueError(
                "unsupported coarse resume checkpoint; rebuild with the current code"
            )
        if state.get("signature") != self.signature:
            raise ValueError(
                "cannot resume training: inputs, configuration, runtime "
                "or source differ"
            )
        self.progress = state["progress"]
        for name, digest in self.progress["stages"].items():
            path = stage_path(self.output, name)
            if not path.is_file() or sha256_file(path) != digest:
                raise ValueError(f"resume requires the original completed stage {name}")
        if state["reason"] == "completed":
            self.finished_checkpoint = checkpoint

    @property
    def epoch(self) -> int:
        """Next global logging epoch across the persisted fitting stages."""
        return len(self.progress["history"]) + 1

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGINT, signal.SIGTERM):
                self.handlers[signum] = signal.signal(signum, self._interrupt)
        return self

    def _interrupt(self, _signum, _frame):
        if self.stopping:
            raise KeyboardInterrupt
        self.stopping = True

    def __exit__(self, *_exc):
        for signum, handler in self.handlers.items():
            signal.signal(signum, handler)
        if self.tracker is not None:
            self.tracker.finish()

    def start_tracking(self, *, train_queries: int, val_queries: int) -> None:
        """Start or resume W&B using the persisted coarse run identity."""
        self.tracker = Tracker(
            self.cfg,
            self.output,
            "coarse",
            provenance={
                "signature": self.signature,
                "num_train_samples": train_queries,
                "num_val_samples": val_queries,
            },
        )
        self.tracker.check_resume(self.progress.get("tracking"))
        self.progress["tracking"] = self.tracker.state_dict()
        self.save()
        best = self.progress["best"]
        if best is not None:
            self.track_best(best)

    def track_best(self, best: dict) -> None:
        """Record the selected checkpoint and the complete milestone table."""
        if self.tracker is not None:
            values = {key: value for key, value in best.items() if key != "checkpoint"}
            self.tracker.selection(
                values,
                self.output / "best.pt",
                self.progress.get("selection_table", []),
            )

    def restore_logs(self) -> None:
        """Regenerate coarse logs from the persisted optimizer progress."""
        atomic_write_text(
            self.output / "history.jsonl",
            "".join(json.dumps(row) + "\n" for row in self.progress["history"]),
        )
        write_json(self.output / "performance.json", self.progress["performance"])

    def save(self, *, reason: str = "running", checkpoint: dict | None = None) -> None:
        """Atomically serialize a frozen artifact."""
        if self.tracker is not None:
            self.progress["tracking"] = self.tracker.state_dict()
        state = {
            "version": RESUME_VERSION,
            "signature": self.signature,
            "progress": self.progress,
            "reason": reason,
        }
        save_torch(
            {
                "architecture_version": COARSE_ARCHITECTURE_ID,
                "checkpoint_format": COARSE_CHECKPOINT_FORMAT,
                **(checkpoint or {}),
                "training_state": state,
            },
            self.path,
        )
        fit = self.progress["fit"]
        next_batch = fit["next_batch"] if fit else 0
        if fit is None or fit["batches"] is None:
            phase = "epoch_end"
        else:
            phase = "validation" if next_batch == len(fit["batches"]) else "train"
        write_json(
            self.output / "training_status.json",
            {
                "epoch": len(self.progress["history"])
                if phase == "epoch_end"
                else self.epoch,
                "stage": fit["stage"] if fit else None,
                "phase": phase,
                "next_batch": next_batch,
                "global_step": self.progress["global_step"],
                "reason": reason,
                "complete": reason == "completed",
            },
        )

    def finish_stage(self, name: str) -> None:
        """Bind a completed stage file to its SHA and clear its optimizer state."""
        fit = self.progress["fit"]
        if name not in self.progress["stages"]:
            self.progress["stages"][name] = sha256_file(stage_path(self.output, name))
            if fit is not None and fit["stage"] == name:
                self.progress["fit"] = None
            self.save()
        self.check_interrupt()

    def stage(self, name: str, signature: dict, fit: Callable) -> Any:
        """Reuse a matching completed stage or fit and persist it once."""
        value = load_stage(self.output, name, signature, resume=self.resuming)
        if value is None:
            value = fit()
            save_stage(self.output, name, signature, value)
        self.finish_stage(name)
        return value

    def check_interrupt(self) -> None:
        """Save at a requested stop boundary before interrupting training."""
        if self.stopping:
            self.save(reason="interrupted")
            raise TrainingInterrupted


class FitLoop:
    """Run optimizer batches with epoch reporting and exact stage-local resume."""

    def __init__(self, stage, model, optimizer, device, *, run, generator=None):
        self.stage = stage
        self.model = model
        self.optimizer = optimizer
        self.device = torch.device(device)
        self.run = run
        self.generator = generator
        self.first_epoch = 1
        self.extra = {}
        self.loss_terms = {}
        self.term_history = []
        self.resumed = run.progress["fit"]
        if self.resumed is not None:
            if self.resumed["stage"] != stage:
                raise ValueError(
                    f"resume expects {self.resumed['stage']} before {stage}"
                )
            self._restore()

    def _restore(self):
        state = self.resumed
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.first_epoch = state["epoch"]
        self.extra = state["extra"]
        from rcr.common.runtime import restore_rng_state

        restore_rng_state(state["all_rng"])
        torch.set_rng_state(state["torch_rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], self.device)
        if isinstance(self.generator, torch.Generator):
            self.generator.set_state(state["generator"])
        elif isinstance(self.generator, np.random.Generator):
            self.generator.bit_generator.state = state["generator"]

    def _snapshot(self, epoch, batches, losses):
        generator = None
        if isinstance(self.generator, torch.Generator):
            generator = self.generator.get_state()
        elif isinstance(self.generator, np.random.Generator):
            generator = self.generator.bit_generator.state
        from rcr.common.runtime import rng_state

        self.run.progress["fit"] = {
            "all_rng": rng_state(),
            "scheduler": None,
            "amp_scaler": None,
            "stage": self.stage,
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(self.device)
            if self.device.type == "cuda"
            else None,
            "generator": generator,
            "batches": batches,
            "next_batch": len(losses),
            "losses": losses,
            "loss_terms": self.term_history,
            "extra": self.extra,
        }

    def optimize_epoch(
        self, epoch: int, make_batches: Callable, compute_loss: Callable
    ) -> Tensor:
        """Run the remaining batches using the saved shuffle and RNG when resuming."""
        self.started = perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        if self.resumed is not None and self.resumed["batches"] is not None:
            batches = self.resumed["batches"]
            losses = list(self.resumed["losses"])
            self.term_history = list(self.resumed.get("loss_terms", []))
        else:
            batches = make_batches()
            losses = []
            self.term_history = []
        self.resumed = None
        indices = range(len(losses), len(batches))
        indices = tqdm(
            indices,
            initial=len(losses),
            total=len(batches),
            desc=f"epoch {self.run.epoch}/{self.run.epochs} ({self.stage})",
        )
        for index in indices:
            self.optimizer.zero_grad(set_to_none=True)
            loss = compute_loss(batches[index])
            value = float(loss.detach())
            if not np.isfinite(value):
                raise FloatingPointError(
                    f"{self.stage} training loss became non-finite"
                )
            loss.backward()
            self.optimizer.step()
            losses.append(value)
            self.term_history.append(dict(self.loss_terms))
            indices.set_postfix(loss=f"{value:.4f}")
            self._step(epoch, batches, losses)
        self.train_seconds = perf_counter() - self.started
        return torch.tensor(losses, dtype=torch.float32)

    def _step(self, epoch, batches, losses):
        run = self.run
        run.progress["global_step"] += 1
        step = run.progress["global_step"]
        if run.tracker is not None:
            run.tracker.step(
                step,
                {
                    "train/loss": losses[-1],
                    **{f"train/{k}": v for k, v in self.loss_terms.items()},
                    **optimizer_metrics(self.optimizer, self.model.parameters()),
                    **gpu_metrics(self.device),
                },
            )
        if (
            len(losses) % run.step_interval == 0
            or len(losses) == len(batches)
            or run.stopping
        ):
            self._snapshot(epoch, batches, losses)
            if run.stopping:
                run.check_interrupt()
            run.save()

    def finish_epoch(
        self, epoch: int, loss: float, *, extra: dict, validation: dict | None = None
    ) -> None:
        """Persist optimizer progress, training loss and optional VAL diagnostics."""
        self.extra = extra
        run = self.run
        epoch_log = {
            "epoch": run.epoch,
            "phase": self.stage,
            "stage_epoch": epoch,
            "train_loss": loss,
            "model_lr": self.optimizer.param_groups[0]["lr"],
            **{f"val_{key}": value for key, value in (validation or {}).items()},
        }
        cuda = self.device.type == "cuda"
        run.progress["history"].append(epoch_log)
        run.progress["performance"].append(
            {
                "epoch": epoch_log["epoch"],
                "stage": self.stage,
                "elapsed_seconds": perf_counter() - self.started,
                "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(
                    self.device
                )
                if cuda
                else None,
                "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device)
                if cuda
                else None,
            }
        )
        if run.tracker is not None:
            run.tracker.epoch(
                epoch,
                {
                    "train/loss": loss,
                    **(
                        {
                            f"train/{k}": sum(row[k] for row in self.term_history)
                            / len(self.term_history)
                            for k in self.term_history[0]
                        }
                        if self.term_history
                        else {}
                    ),
                    **optimizer_metrics(self.optimizer, self.model.parameters()),
                    **gpu_metrics(self.device),
                    "time/train_seconds": self.train_seconds,
                    "time/validation_seconds": perf_counter()
                    - self.started
                    - self.train_seconds,
                    **flatten(validation or {}, "val"),
                    **{
                        f"selection/{k}": v
                        for k, v in (validation or {}).items()
                        if k in ("candidate_recall", "shortlist_size")
                    },
                },
            )
        self._snapshot(epoch + 1, None, [])
        run.save()
        run.restore_logs()
        print(json.dumps(epoch_log, sort_keys=True), flush=True)
        run.check_interrupt()


def require_new_run(output: Path) -> None:
    """Refuse to replace existing coarse checkpoints or completed stages."""
    checkpoints = (output / "last.pt", output / "best.pt", output / "selected.yaml")
    stages = sorted((output / "stages").glob("*.pt"))
    for path in (*checkpoints, *stages):
        if path.exists():
            raise FileExistsError(
                f"{path} exists; use a new coarse.output_dir or train-coarse --resume"
            )


@contextmanager
def training_lock(output: Path) -> Iterator[None]:
    """Hold an exclusive process lock for the coarse output directory."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".train.lock").open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another training process uses {output}") from error
        yield


def stage_path(output: Path, name: str) -> Path:
    """Canonical file path for a completed coarse fitting stage."""
    return output / "stages" / f"{name}.pt"


def load_stage(output: Path, name: str, signature: dict, *, resume: bool) -> Any:
    """Return a completed stage only when resuming with the same signature."""
    path = stage_path(output, name)
    if not path.is_file():
        return None
    if not resume:
        raise FileExistsError(
            f"{path} exists; use train-coarse --resume or a new coarse.output_dir"
        )
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("signature") != tensor_digest(signature):
        raise ValueError(
            f"cannot resume stage {name}: its inputs, configuration or source differ"
        )
    return state["value"]


def save_stage(output: Path, name: str, signature: dict, value: Any) -> None:
    """Persist a completed fitting stage with its input signature."""
    path = stage_path(output, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_torch({"signature": tensor_digest(signature), "value": value}, path)
