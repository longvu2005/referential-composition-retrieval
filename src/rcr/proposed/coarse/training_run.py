"""Persist optimizer progress, resume coarse training and record logs for each fit
stage."""

import fcntl
import hashlib
import json
import signal
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm

from rcr.common.io import atomic_write_text, sha256_file, write_json
from rcr.common.torch_io import save_torch, tensor_digest
from rcr.proposed.coarse.contracts import ARCHITECTURE_VERSION

RESUME_VERSION = 1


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
        self.epochs = (
            cfg["train"]["grounding"]["epochs"] + 1 + cfg["train"]["selector"]["epochs"]
        )
        self.step_interval = cfg["checkpointing"]["every_steps"]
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
            "last_validation": None,
            "wandb": None,
        }
        if resume:
            path = self.path if resume in (True, "auto") else Path(resume)
            self._restore(path)

    def _restore(self, path):
        if path.resolve() != self.path.resolve():
            raise ValueError("resume from last.pt in output.dir with its run files")
        if not path.is_file():
            raise FileNotFoundError(f"resume requires {path}")
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        state = checkpoint.get("training_state", {})
        if (
            checkpoint.get("architecture_version") != ARCHITECTURE_VERSION
            or state.get("version") != RESUME_VERSION
        ):
            raise ValueError(
                "resume requires a D + A4 training checkpoint from this workflow"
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
    def epoch(self):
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

    def start_tracking(self, *, train_queries, val_queries):
        settings = self.cfg["wandb"]
        if not settings["enabled"] or settings["mode"] == "disabled":
            return
        try:
            import wandb
        except ImportError as error:
            raise RuntimeError(
                "W&B is enabled. Install the proposed dependencies "
                "or set wandb.enabled=false."
            ) from error
        registration = self.progress["wandb"]
        resuming = registration is not None
        if registration is not None and registration["project"] != settings["project"]:
            raise ValueError("resume must retain the W&B project or disable tracking")
        if registration is None:
            registration = {"id": uuid.uuid4().hex[:8], "project": settings["project"]}
            self.progress["wandb"] = registration
            self.save()
        self.tracker = wandb.init(
            **registration,
            name=settings["name"],
            mode=settings["mode"],
            dir=str(self.output),
            **(
                {"resume": "allow"} if resuming and settings["mode"] == "online" else {}
            ),
            config={
                **{
                    key: self.cfg[key]
                    for key in ("model", "train", "recipe", "retrieval", "evaluation")
                },
                "num_train_samples": train_queries,
                "num_val_samples": val_queries,
            },
        )
        if self.tracker is None:
            raise RuntimeError("wandb.init() did not return a run")
        for axis, series in (
            ("global_step", ("train/*",)),
            ("epoch", ("epoch/*", "val/*")),
        ):
            self.tracker.define_metric(axis)
            for name in series:
                self.tracker.define_metric(name, step_metric=axis)
        best = self.progress["best"]
        if best is not None:
            self.track_best(best)

    def track_best(self, best):
        if self.tracker is not None:
            self.tracker.summary["best_epoch"] = best["epoch"]
            for key in ("full_map", "macro_full_map", "checkpoint_score"):
                self.tracker.summary[f"best_val_{key}"] = best[key]

    def restore_logs(self):
        atomic_write_text(
            self.output / "history.jsonl",
            "".join(json.dumps(row) + "\n" for row in self.progress["history"]),
        )
        write_json(self.output / "performance.json", self.progress["performance"])

    def save(self, *, reason="running", checkpoint=None):
        state = {
            "version": RESUME_VERSION,
            "signature": self.signature,
            "progress": self.progress,
            "reason": reason,
        }
        save_torch(
            {
                "architecture_version": ARCHITECTURE_VERSION,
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

    def finish_stage(self, name):
        fit = self.progress["fit"]
        if name not in self.progress["stages"]:
            self.progress["stages"][name] = sha256_file(stage_path(self.output, name))
            if fit is not None and fit["stage"] == name:
                self.progress["fit"] = None
            self.save()
        self.check_interrupt()

    def stage(self, name, signature, fit):
        value = load_stage(self.output, name, signature, resume=self.resuming)
        if value is None:
            value = fit()
            save_stage(self.output, name, signature, value)
        self.finish_stage(name)
        return value

    def check_interrupt(self):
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
        self.run.progress["fit"] = {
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
            "extra": self.extra,
        }

    def optimize_epoch(self, epoch, make_batches, compute_loss):
        """Run the remaining batches using the saved shuffle and RNG when resuming."""
        self.started = perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        if self.resumed is not None and self.resumed["batches"] is not None:
            batches = self.resumed["batches"]
            losses = list(self.resumed["losses"])
        else:
            batches = make_batches()
            losses = []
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
            indices.set_postfix(loss=f"{value:.4f}")
            self._step(epoch, batches, losses)
        return torch.tensor(losses, dtype=torch.float32)

    def _step(self, epoch, batches, losses):
        run = self.run
        run.progress["global_step"] += 1
        step = run.progress["global_step"]
        if run.tracker is not None and step % run.log_interval == 0:
            gradients = [
                parameter.grad.detach().float().norm()
                for parameter in self.model.parameters()
                if parameter.grad is not None
            ]
            run.tracker.log(
                {
                    "global_step": step,
                    "train/loss": losses[-1],
                    f"train/{self.stage}": losses[-1],
                    "train/model_lr": self.optimizer.param_groups[0]["lr"],
                    "train/gradient_norm": float(torch.stack(gradients).norm()),
                }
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

    def finish_epoch(self, epoch, loss, *, extra, validation=None):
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
        self._snapshot(epoch + 1, None, [])
        run.save()
        run.restore_logs()
        print(json.dumps(epoch_log, sort_keys=True), flush=True)
        if run.tracker is not None:
            run.tracker.log(
                {
                    "epoch": epoch_log["epoch"],
                    "epoch/loss": loss,
                    f"epoch/{self.stage}": loss,
                    "epoch/model_lr": epoch_log["model_lr"],
                    **{
                        f"val/{key}": value for key, value in (validation or {}).items()
                    },
                }
            )
        run.check_interrupt()


SOURCE_ROOT = Path(__file__).resolve().parents[2]


def source_digest():
    """Digest of the production package that defines the training recipe."""
    digest = hashlib.sha256()
    for path in sorted(SOURCE_ROOT.rglob("*.py")):
        if path.name.startswith("._") or "__pycache__" in path.parts:
            continue
        digest.update(str(path.relative_to(SOURCE_ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def require_new_run(output: Path) -> None:
    checkpoints = (output / "last.pt", output / "best.pt", output / "selected.yaml")
    stages = sorted((output / "stages").glob("*.pt"))
    for path in (*checkpoints, *stages):
        if path.exists():
            raise FileExistsError(
                f"{path} exists; use a new output.dir or train --resume"
            )


@contextmanager
def training_lock(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".train.lock").open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another training process uses {output}") from error
        yield


def stage_path(output: Path, name: str) -> Path:
    return output / "stages" / f"{name}.pt"


def load_stage(output: Path, name: str, signature: dict, *, resume: bool):
    """Return a completed stage only when resuming with the same signature."""
    path = stage_path(output, name)
    if not path.is_file():
        return None
    if not resume:
        raise FileExistsError(f"{path} exists; use train --resume or a new output.dir")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("signature") != tensor_digest(signature):
        raise ValueError(
            f"cannot resume stage {name}: its inputs, configuration or source differ"
        )
    return state["value"]


def save_stage(output: Path, name: str, signature: dict, value) -> None:
    path = stage_path(output, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_torch({"signature": tensor_digest(signature), "value": value}, path)
