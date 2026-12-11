"""Person evidence from the frozen crop cache for every Top-500 candidate.

The integrated pipeline already stores one SigLIP 2 body-crop vector for every
detected person of every gallery image. For each single-Subject query the
anonymized sentence is compared with all of them, so a candidate without a
matched person still has person-level evidence: its binding is unknown and all
its people are possible bindings.

Writes runs/rcr-context-general-20261207/plan/cache-people-{cohort}-{seed}.pt with
one row per (planned query, shortlist position):
  ints      query, m, supported, people, members
  cosines   bound (mean over matched members, 0 when unsupported), best and mean
            over all people, mean over the people that are not members

Usage: python -m scripts.experiments.context_general.cache_people
"""

import torch
import torch.nn.functional as F

from scripts.experiments.context_general.build_plan import PLAN
from scripts.experiments.context_optim.common import Cohort, crops, detections

COHORTS = ("train", "dev", "confirm", "extra")
COLUMNS = ("bound", "best", "mean", "others")


def build(cohort, plan, texts, body, offsets):
    out = cohort.output
    top = out["coarse_topm"].shape[1]
    every = torch.arange(top)
    queries, text_ids = plan["ints"][:, 0].tolist(), plan["ints"][:, 2].tolist()
    text_of = dict(zip(queries, text_ids, strict=True))
    ints, cosines = [], []
    for i, text in sorted(text_of.items()):
        images = cohort.images(i, every)
        start, stop = offsets[images], offsets[images + 1]
        count = stop - start
        width = max(1, int(count.max()))
        slot = torch.arange(width)[None]
        valid = slot < count[:, None]
        rows = (start[:, None] + slot).clamp_max(len(body) - 1)
        cos = (body[rows] @ texts[text]).masked_fill(~valid, 0.0)  # [500,P]
        refs = out["membership"][i][0].gt(0).nonzero().flatten()
        matched = out["matched_indices"][i][:, refs].long()  # [500,R]
        member = torch.zeros(top, width + 1, dtype=torch.bool)
        # Unmatched reference people go to the spare last column.
        index = torch.where(matched.ge(0), matched, torch.full_like(matched, width))
        member.scatter_(1, index, torch.ones_like(index, dtype=torch.bool))
        member = member[:, :width] & valid
        members = member.sum(1)
        rest = valid & ~member
        bound = (cos * member).sum(1) / members.clamp_min(1)
        best = cos.masked_fill(~valid, -1.0).amax(1)
        mean = cos.sum(1) / count.clamp_min(1)
        others = (cos * rest).sum(1) / rest.sum(1).clamp_min(1)
        ints.append(
            torch.stack(
                (torch.full((top,), i), every, members.gt(0).long(), count, members), -1
            )
        )
        cosines.append(torch.stack((bound, best, mean, others), -1))
    return {
        "ints": torch.cat(ints),
        "cosines": torch.cat(cosines).float(),
        "columns": list(COLUMNS),
    }


def main():
    cache, det = crops(), detections()
    body = F.normalize(cache.body.float(), dim=-1)
    texts = torch.load(PLAN / "single-text-vectors.pt", weights_only=False)["vectors"]
    texts = F.normalize(texts.float(), dim=-1)
    for name in COHORTS:
        for seed in (0, 21):
            cohort = Cohort(name, seed)
            plan = torch.load(PLAN / f"single-{cohort.key}.pt", weights_only=False)
            saved = build(cohort, plan, texts, body, det.offsets.long())
            torch.save(saved, PLAN / f"cache-people-{cohort.key}.pt")
            ints = saved["ints"]
            supported = ints[:, 2].bool()
            agree = len(plan["ints"]) == int(supported.sum())
            print(
                f"{cohort.key}: {len(ints)} rows, supported {int(supported.sum())}"
                f" (plan {len(plan['ints'])}, match {agree}),"
                f" people per image {float(ints[:, 3].float().mean()):.2f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
