"""Condition-only controls. The scorer consumes the ordinary ViewTable interface."""

import torch

from rcr.common.io import sha256_file
from rcr.common.runtime import isolated_evaluation
from rcr.whoweave.evidence.fitted import load_phase, phase_path
from rcr.whoweave.reader.fit import snapshot_reader
from rcr.whoweave.reader.stage import cached_vectors
from rcr.whoweave.reader.views import ViewTable, read_views
from rcr.whoweave.rerank.evidence import RerankerEvidence

RECONSTRUCTION_ATOL = 1e-5


def check_reconstruction(sentence, roles, stored):
    delta = (roles[:, 0] - roles[:, 1]) / 2
    rebuilt = torch.stack((sentence + delta, sentence - delta), 1)
    torch.testing.assert_close(rebuilt, stored, atol=RECONSTRUCTION_ATOL, rtol=0)


class RoleViews:
    """Dispatch original and changed texts by query ID, including OOF TRAIN."""

    def __init__(self, outer, folds):
        self.outer, self.folds = outer, folds

    @property
    def resources(self):
        return self.outer.resources

    def __call__(self, samples, cached):
        groups = {}
        for i, sample in enumerate(samples):
            reader = self.folds.get(sample["sample_id"], self.outer)
            groups.setdefault(reader, []).append(i)
        out = cached.new_empty(len(samples), 2, cached.shape[-1])
        for reader, indices in groups.items():
            out[indices] = reader([samples[i] for i in indices], cached[indices])
        return out


class SharedViews:
    def __init__(self, outer):
        self.outer = outer

    @property
    def resources(self):
        return self.outer.resources

    def __call__(self, samples, cached):
        return cached[:, None].expand(-1, 2, -1)


def role_views(cfg, ev, table):
    outer = table.reader
    folds = {}
    groups = []
    if "train" in ev.banks:
        record = load_phase(cfg, "role-reader")["values"]
        selection = record["selection"]
        epoch = selection["selected_epochs"]
        root = phase_path(cfg, "role-reader").parent.parent / "role-reader"
        ev.reader_resources = outer.resources
        for entry in selection["inner"]:
            path = root / f"inner-{entry['fold']}/epoch-{epoch}.pt"
            if sha256_file(path) != entry["epoch_sha256"][str(epoch)]:
                raise ValueError("selected OOF reader SHA differs")
            with isolated_evaluation():
                reader = snapshot_reader(cfg, ev, path, entry["signature"], epoch)
            ids = entry["held_out_ids"]
            groups.append(ids)
            folds.update(dict.fromkeys(ids, reader.reader))
        if set(folds) != set(record["sample_ids"]) or sum(map(len, groups)) != len(
            folds
        ):
            raise ValueError("OOF reader partition differs")
    if "val" in ev.banks:
        # Reproduce the original reader batch shapes and order before the ID join.
        groups.append(load_phase(cfg, "role-reader")["values"]["validation_ids"])
    if "test" in ev.banks:
        groups.append(ev.banks["test"][0]["sample_ids"])
    roles = RoleViews(outer.load().reader, folds)
    vectors = torch.empty_like(table.vectors)
    for group in groups:
        positions = [table.by_id[sid] for sid in group]
        samples = [table.samples[i] for i in positions]
        vectors[positions] = read_views(roles, ev, samples)
    check_reconstruction(cached_vectors(ev, table.samples), vectors, table.vectors)
    return ViewTable(roles, table.samples, vectors)


@torch.no_grad()
def condition_table(cfg, ev):
    table = ev.condition_views
    if cfg["ablation"] == "unanchored-roles":
        return role_views(cfg, ev, table)
    if cfg["ablation"] == "without-cross-fitting":
        if "train" not in ev.banks:
            return table
        indices = [table.by_id[sid] for sid in ev.banks["train"][0]["sample_ids"]]
        values = table.vectors.clone()
        values[indices] = read_views(
            table.reader, ev, [table.samples[i] for i in indices]
        )
        return ViewTable(table.reader, table.samples, values)
    shared = SharedViews(table.reader)
    return ViewTable(
        shared, table.samples, shared(table.samples, cached_vectors(ev, table.samples))
    )


class ConditionEvidence(RerankerEvidence):
    def __init__(self, cfg, splits, device):
        super().__init__(cfg, splits, device)
        self.condition_views = condition_table(cfg, self)
