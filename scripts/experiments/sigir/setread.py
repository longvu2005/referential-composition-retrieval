"""Subject-view set readings on a frozen shortlist, one reader for every case.

For a query with Subjects s = 1..M, each Subject has a view t_s of the anonymized
sentence (the whole sentence when M = 1) and the frozen assignment gives the set
P_s of people of the candidate image. With c_s(j) = cos(t_s, body_j):

  bound[s]   mean of c_s over P_s                  (0 and has[s] = False if empty)
  rest[s]    Single-style unbound reading: mean over {the set P_s as one reading}
             and every person outside P_s
  every[s]   mean of c_s over all people of the image (unknown binding)
  cross[s]   mean of c_r over P_s for the other Subject r (role-swapped reading)
  scene      cos(t_full, global scene vector)

The same four person readings are also taken on the head crop (suffix ``_head``;
a person without a head crop is read on the body), with ``scene_view[s]`` =
cos(t_s, scene) for each Subject view.

Readings are stored per cohort run in runs/rcr-sigir-20261208/readings/.

Usage: python -m scripts.experiments.sigir.setread <val|train|dev>
"""

import json
import sys

import torch
import torch.nn.functional as F

from rcr.common.data import inference_sample
from scripts.experiments.context_general.build_plan import anonymize
from scripts.experiments.research_base.single import query_prompt, target_membership
from scripts.experiments.sigir.base import (
    OUT,
    canonical_detections,
    pilot_runs,
    scene_global,
    val_runs,
)


class Texts:
    def __init__(self):
        rows = json.loads((OUT / "plan/texts.json").read_text())
        self.index = {row["text"]: k for k, row in enumerate(rows)}
        saved = torch.load(OUT / "plan/views.pt", weights_only=False)
        self.views = F.normalize(saved["vectors"].float(), dim=-1)

    def query(self, public, members):
        """Views [M,768] and the full-sentence vector, or None if not planned."""
        subjects = len(public["subjects"])
        if subjects == 2:
            plan = anonymize(public)
            text = plan and plan["text"]
        else:
            text = query_prompt(public, members) if subjects == 1 else None
        if not text or text not in self.index:
            return None
        row = self.views[self.index[text]]
        return row[:subjects], row[2]


class Bank:
    """Body vectors of a cohort gallery: offsets and rows per gallery position."""

    def __init__(self, run):
        det = canonical_detections()
        ids = run.output["gallery_ids"]
        index = torch.tensor([det.by_id[g] for g in ids])
        scene, available = scene_global()
        if not bool(available[index].all()):
            raise ValueError("global scene vector missing")
        self.scene = F.normalize(scene[index].float(), dim=-1)
        if run.name in ("val", "trainfull"):
            bank = "val-production" if run.name == "val" else "train-bank"
            saved = torch.load(OUT / f"crops/{bank}.pt", weights_only=True)
            lookup = torch.full((int(det.offsets[-1]),), -1)
            lookup[saved["rows"]] = torch.arange(len(saved["rows"]))
            self.body = F.normalize(saved["body"].float(), dim=-1)
            head = F.normalize(saved["head"].float(), dim=-1)
            self.head = torch.where(
                saved["head_valid"][:, None].bool(), head, self.body
            )
            self.start, self.count = (
                det.offsets[index],
                det.offsets[index + 1] - det.offsets[index],
            )
            self.remap = lookup
        else:
            from scripts.experiments.context_optim.common import crops, detections

            cache, pilot = crops(), detections()
            index = torch.tensor([pilot.by_id[g] for g in ids])
            self.body = F.normalize(cache.body.float(), dim=-1)
            head = F.normalize(cache.head.float(), dim=-1)
            self.head = torch.where(cache.head_valid[:, None].bool(), head, self.body)
            self.start, self.count = (
                cache.offsets[index],
                cache.offsets[index + 1] - cache.offsets[index],
            )
            self.remap = None

    def rows(self, positions):
        """Body rows [n,P] and validity of the people of each gallery position."""
        count = self.count[positions]
        slot = torch.arange(max(1, int(count.max())))
        valid = slot[None] < count[:, None]
        rows = (self.start[positions, None] + slot).masked_fill(~valid, 0)
        if self.remap is not None:
            rows = self.remap[rows]
            if bool((rows[valid] < 0).any()):
                raise ValueError("crop vector missing for a gallery detection")
            rows = rows.clamp_min(0)
        return rows, valid


PERSON = ("bound", "rest", "every", "cross")


def person_readings(cos, valid, members, subjects):
    """bound, rest, every and cross [500,M] from cos [500,P,M] and sets [500,M,P]."""
    cos = cos.masked_fill(~valid[..., None], 0.0)
    count = valid.sum(-1).float()
    size = members.sum(-1)
    own = torch.einsum("csp,cps->cs", members, cos)
    bound = own / size.clamp_min(1)
    total = cos.sum(1)
    rest = (bound + total - own) / (1 + count[:, None] - size)
    every = total / count.clamp_min(1)[:, None]
    cross = torch.zeros_like(bound)
    if subjects == 2:
        cross = torch.einsum("csp,cps->cs", members, cos.flip(-1)) / size.clamp_min(1)
    return bound, rest, every, cross


@torch.inference_mode()
def read(run, texts, bank):
    out = run.output
    top = out["coarse_topm"].long()
    shape = top.shape
    result = {
        f"{k}{suffix}": torch.zeros(*shape, 2)
        for k in PERSON
        for suffix in ("", "_head")
    }
    result["has"] = torch.zeros(*shape, 2, dtype=torch.bool)
    result["scene"] = torch.zeros(shape)
    result["scene_view"] = torch.zeros(*shape, 2)
    result["people"] = torch.zeros(shape, dtype=torch.long)
    result["known"] = torch.zeros(shape[0], dtype=torch.bool)
    for i, sample in enumerate(run.samples):
        public = inference_sample(sample)
        subjects = len(public["subjects"])
        if subjects not in (1, 2):
            continue
        owner = out["membership"][i, :subjects]
        views = texts.query(public, int(owner[0].gt(0).sum()))
        if views is None:
            continue
        subject_views, full = views
        rows, valid = bank.rows(top[i])
        allocation = target_membership(owner, out["matched_indices"][i], valid)
        members = allocation.float()
        # One product per query over the whole bank, then a gather per candidate.
        for suffix, vectors in (("", bank.body), ("_head", bank.head)):
            cos = (vectors @ subject_views.T)[rows]
            values = person_readings(cos, valid, members, subjects)
            for name, value in zip(PERSON, values, strict=True):
                result[f"{name}{suffix}"][i, :, :subjects] = value
        result["has"][i, :, :subjects] = members.sum(-1).gt(0)
        result["scene"][i] = bank.scene[top[i]] @ full
        result["scene_view"][i, :, :subjects] = bank.scene[top[i]] @ subject_views.T
        result["people"][i] = valid.sum(-1)
        result["known"][i] = True
    return result


def load(name, verify=False):
    """Runs of a cohort with their stored set readings attached as ``run.sets``."""
    runs = val_runs(verify) if name == "val" else pilot_runs(name, verify)
    for run in runs:
        run.sets = torch.load(OUT / f"readings/{name}-{run.seed}.pt", weights_only=True)
    return runs


def main():
    name = sys.argv[1]
    runs = val_runs(False) if name == "val" else pilot_runs(name, False)
    texts = Texts()
    (OUT / "readings").mkdir(exist_ok=True)
    for run in runs:
        sets = read(run, texts, Bank(run))
        path = OUT / f"readings/{name}-{run.seed}.pt"
        torch.save(sets, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        single = torch.tensor([len(s["subjects"]) == 1 for s in run.samples])
        ref = run.readings
        use = single & sets["known"]
        support = sets["has"][..., 0]
        gaps = {
            "bound": float((sets["bound"][..., 0] - ref.bound)[use].abs().max()),
            "unbound": float((sets["rest"][..., 0] - ref.unbound)[use].abs().max()),
            "mean_body": float(
                (sets["every"][..., 0] - ref.mean_body)[use].abs().max()
            ),
            "scene": float((sets["scene"] - ref.scene)[use].abs().max()),
            "support_mismatch": int((support != ref.support)[use].sum()),
        }
        print(
            name,
            run.seed,
            "known queries",
            int(sets["known"].sum()),
            "of",
            len(run.samples),
            "| Single parity:",
            json.dumps(gaps),
            flush=True,
        )


if __name__ == "__main__":
    main()
