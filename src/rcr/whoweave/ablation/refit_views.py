"""F1 control: one ablation-local full-TRAIN role-reader refit, shared with A4."""

import torch

from rcr.common.protocol import pipeline_seed, require_training
from rcr.common.runtime import isolated_evaluation, resolve_device
from rcr.common.torch_io import tensor_digest
from rcr.whoweave.evidence.fitted import load_phase, phase_path, publish_phase
from rcr.whoweave.reader.data import load_targets
from rcr.whoweave.reader.stage import stage
from rcr.whoweave.reader.views import FrozenReader, read_views
from rcr.whoweave.rerank.evidence import RerankerEvidence
from rcr.whoweave.rerank.model import IdentityBoundReranker


class RefitRouting:
    def __init__(self, crossfit, full, in_sample=False):
        self.crossfit, self.full, self.in_sample = crossfit, full, in_sample

    @property
    def resources(self):
        return self.crossfit.resources

    def __call__(self, samples, cached):
        out = cached.new_empty(len(samples), 2, cached.shape[-1])
        for use_full in (False, True):
            indices = [
                i
                for i, s in enumerate(samples)
                if (self.in_sample or s["sample_id"] not in self.crossfit.assignment)
                == use_full
            ]
            if indices:
                reader = self.full if use_full else self.crossfit
                out[indices] = reader([samples[i] for i in indices], cached[indices])
        return out


class RefitEvidence(RerankerEvidence):
    def __init__(self, cfg, splits, device):
        super().__init__(cfg, splits, device)
        table = self.condition_views
        record = load_phase(cfg, "role-reader-refit")["values"]
        full = FrozenReader(
            cfg, device, record["state"], resources=table.reader.readers[0]
        )
        reader = RefitRouting(
            table.reader, full, cfg["ablation"] == "without-cross-fitting"
        )
        self.condition_views = table.replace(
            reader, read_views(reader, self, table.samples)
        )


class RefitViews(IdentityBoundReranker):
    reranker_evidence_class = RefitEvidence


def train_refit(cfg):
    require_training(cfg)
    path = phase_path(cfg, "role-reader-refit")
    if path.exists():
        return load_phase(cfg, "role-reader-refit")
    upstream = load_phase(cfg, "role-reader")["values"]
    ev = RerankerEvidence(cfg, ("train",), resolve_device(cfg))
    ids = ev.banks["train"][0]["sample_ids"]
    examples, counts = load_targets(cfg, ev, ids)
    epoch = upstream["selection"]["selected_epochs"]
    from rcr.common.provenance import extension_digest

    signature = tensor_digest(
        {
            "extension": extension_digest(),
            "role_reader": upstream,
            "epochs": epoch,
            "ids": ids,
            "policy": "ablation-full-TRAIN-refit",
        }
    )
    output = path.parent / "role-reader-refit"
    with isolated_evaluation(), torch.enable_grad():
        model, history = stage(
            cfg,
            ev,
            examples,
            list(range(len(examples))),
            [],
            epoch,
            pipeline_seed(cfg),
            output,
            signature,
        )
    inputs = [
        phase_path(cfg, "role-reader"),
        output / "last.pt",
        output / "history.json",
    ]
    return publish_phase(
        cfg,
        "role-reader-refit",
        {
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "selected_epochs": epoch,
            "history": history,
            "counts": counts,
            "train_ids": ids,
            "signature": signature,
        },
        inputs,
    )
