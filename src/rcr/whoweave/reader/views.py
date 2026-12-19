"""Frozen per-query Subject views, including changed-text re-encoding."""

import torch

from rcr.common.runtime import isolated_evaluation, seed_everything


class ViewTable:
    def __init__(self, reader, samples, vectors):
        self.reader, self.samples, self.vectors = reader, samples, vectors.detach()
        self.by_id = {s["sample_id"]: q for q, s in enumerate(samples)}

    def replace(self, reader, vectors):
        """Change condition values while retaining frozen public position inputs."""
        table = ViewTable(reader, self.samples, vectors)
        for name in ("role_tokens", "fitted_relation", "position_reader_class"):
            if hasattr(self, name):
                setattr(table, name, getattr(self, name))
        return table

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
        table = ViewTable(self.reader, samples, self.reader(samples, cached))
        if hasattr(self, "position_reader_class"):
            table.position_reader_class = self.position_reader_class
        return table


@torch.no_grad()
def read_views(reader, ev, samples):
    from rcr.whoweave.reader.stage import cached_vectors

    if isinstance(reader, CrossfitReader):
        out = ev.condition_sentences.new_empty(len(samples), 2, 768)
        for fold in [*range(5), None]:
            indices = [
                i
                for i, s in enumerate(samples)
                if reader.assignment.get(s["sample_id"]) == fold
            ]
            if indices:
                rows = [samples[i] for i in indices]
                out[indices] = (
                    sum(
                        read_views(r, ev, rows).float() for r in reader.readers.values()
                    )
                    / 5
                    if fold is None
                    else read_views(reader.readers[fold], ev, rows)
                )
        return out
    return torch.cat(
        [
            reader(
                samples[start : start + 32],
                cached_vectors(ev, samples[start : start + 32]),
            )
            for start in range(0, len(samples), 32)
        ]
    )


class CrossfitReader:
    """Own held-out reader for TRAIN IDs; arithmetic fold mean for all other IDs."""

    def __init__(self, readers, assignment):
        if set(readers) != set(range(5)):
            raise ValueError("five selected fold readers required")
        self.readers, self.assignment = readers, assignment

    @property
    def resources(self):
        return self.readers[0].resources

    def __call__(self, samples, cached):
        out = cached.new_empty(len(samples), 2, cached.shape[-1])
        for fold in [*range(5), None]:
            indices = [
                i
                for i, s in enumerate(samples)
                if self.assignment.get(s["sample_id"]) == fold
            ]
            if not indices:
                continue
            rows = [samples[i] for i in indices]
            if fold is None:
                value = (
                    sum(r(rows, cached[indices]).float() for r in self.readers.values())
                    / 5
                )
            else:
                value = self.readers[fold](rows, cached[indices])
            out[indices] = value
        return out


class FrozenReader:
    """Load selected fold weights lazily while preserving RNG."""

    def __init__(self, cfg, device, state, *, resources=None, anchored=True):
        self.cfg, self.device, self.state, self.model = cfg, device, state, None
        self.shared_resources, self.anchored = resources, anchored

    def load(self):
        if self.model is None:
            from rcr.common.protocol import pipeline_seed
            from rcr.whoweave.reader.model import RoleReader, SubjectConditionReader

            with isolated_evaluation():
                seed_everything(pipeline_seed(self.cfg))
                resources = self.shared_resources
                if isinstance(resources, FrozenReader):
                    resources = resources.resources
                reader = RoleReader(self.cfg, self.device, resources)
                reader.load_state_dict(self.state)
                self.model = (
                    SubjectConditionReader(reader) if self.anchored else reader
                ).eval()
        return self.model

    @property
    def resources(self):
        return self.load().resources

    def __call__(self, samples, cached):
        return self.load()(samples, cached)


def fitted_reader(cfg, ev, record, *, anchored=True):
    first = FrozenReader(cfg, ev.device, record["fold_states"][0], anchored=anchored)
    readers = {0: first}
    # One shared tower, no full-TRAIN refit.
    for f in range(1, 5):
        readers[f] = FrozenReader(
            cfg,
            ev.device,
            record["fold_states"][f],
            resources=first,
            anchored=anchored,
        )
    return CrossfitReader(readers, record["assignment"])


@torch.no_grad()
def attach_views(cfg, ev):
    from rcr.whoweave.evidence.fitted import load_phase
    from rcr.whoweave.reader.model import POLICY
    from rcr.whoweave.reader.public import public_samples

    record = load_phase(cfg, "role-reader")["values"]
    if record["view_policy"] != POLICY["views"]:
        raise ValueError("incompatible role-reader view policy")
    reader = fitted_reader(cfg, ev, record)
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
            value = read_views(reader, ev, rows)
        samples.extend(rows)
        vectors.append(value)
    ev.condition_views = ViewTable(reader, samples, torch.cat(vectors))
