"""Frozen per-query Subject views, including changed-text re-encoding."""

import torch

from rcr.common.runtime import isolated_evaluation, seed_everything


class ViewTable:
    def __init__(self, reader, samples, vectors):
        self.reader, self.samples, self.vectors = reader, samples, vectors.detach()
        self.by_id = {s["sample_id"]: q for q, s in enumerate(samples)}

    def batch(self, run, pick):
        vectors = self.vectors[
            [self.by_id[run["sample_ids"][q]] for q in pick.tolist()]
        ]
        vectors = vectors * (run["condition_sentence_rows"][pick] >= 0)[:, None, None]
        slots = torch.empty_strided(
            vectors.shape, (3 * 768, 768, 1), device=vectors.device, dtype=vectors.dtype
        )
        return slots.copy_(vectors)

    @torch.no_grad()
    def reencode(self, samples, cached):
        return ViewTable(self.reader, samples, self.reader(samples, cached))


@torch.no_grad()
def read_views(reader, ev, samples):
    from rcr.whoweave.reader.stage import cached_vectors

    return torch.cat(
        [
            reader(
                samples[start : start + 32],
                cached_vectors(ev, samples[start : start + 32]),
            )
            for start in range(0, len(samples), 32)
        ]
    )


class FrozenReader:
    """Load the TRAIN-only fitted tower inputs lazily, without advancing RNG."""

    def __init__(self, cfg, device, state):
        self.cfg, self.device, self.state, self.model = cfg, device, state, None

    def load(self):
        if self.model is None:
            from rcr.common.protocol import pipeline_seed
            from rcr.whoweave.reader.model import RoleReader, SubjectConditionReader

            with isolated_evaluation():
                seed_everything(pipeline_seed(self.cfg))
                reader = RoleReader(self.cfg, self.device)
                reader.load_state_dict(self.state)
                self.model = SubjectConditionReader(reader).eval()
        return self.model

    @property
    def resources(self):
        return self.load().resources

    def __call__(self, samples, cached):
        return self.load()(samples, cached)


@torch.no_grad()
def attach_views(cfg, ev):
    from rcr.whoweave.evidence.fitted import load_phase
    from rcr.whoweave.reader.public import public_samples

    record = load_phase(cfg, "role-reader")["values"]
    outer = FrozenReader(cfg, ev.device, record["outer_state"])
    trained = dict(
        zip(record["sample_ids"], record["train_views"].to(ev.device), strict=True)
    )
    validation = dict(
        zip(
            record["validation_ids"],
            record["validation_views"].to(ev.device),
            strict=True,
        )
    )
    public = {s["sample_id"]: s for s in record["samples"]}
    samples, vectors = [], []
    for split, banks in ev.banks.items():
        if split in ("train", "val"):
            saved = trained if split == "train" else validation
            if set(banks[0]["sample_ids"]) != set(saved):
                raise ValueError("reader TRAIN view cohort differs")
            rows = [public[sid] for sid in banks[0]["sample_ids"]]
            value = torch.stack([saved[s["sample_id"]] for s in rows])
        else:
            rows = public_samples(cfg, banks[0])
            value = read_views(outer, ev, rows)
        samples.extend(rows)
        vectors.append(value)
    ev.condition_views = ViewTable(outer, samples, torch.cat(vectors))
