"""Posture veto from the TRAIN-fit pose reader of the repair campaign (frozen)."""

import torch
import torch.nn.functional as F

from scripts.experiments.context_optim.common import REPAIR, crops, detections, load_torch
from scripts.experiments.context_repair.pose_pairs import subject_poses
from scripts.experiments.context_repair.pose_reader import native_scores, veto


def pose_columns(cohort):
    det, crop = detections(), crops()
    pose = load_torch(REPAIR / "pose-reader-gpu.pt")
    body = F.normalize(crop.body.float(), dim=-1)
    head = F.normalize(crop.head.float(), dim=-1)
    native = native_scores(body, head, crop.head_valid, pose["vectors"])
    seed = cohort.output["provenance"]["checkpoint_seed"]
    logits = native + torch.cat((body, head), -1) @ pose["weights"][seed]["reviewed_pose"].T
    out = torch.zeros((*cohort.output["base_scores"].shape, 2))
    active = torch.zeros(len(cohort.samples), dtype=torch.bool)
    for i, sample in enumerate(cohort.samples):
        ids = cohort.context[i].nonzero().flatten()
        claims = subject_poses(cohort.public[i])
        if not len(ids) or not claims:
            continue
        active[i] = True
        images = cohort.images(i, ids)
        slots = cohort.output["target_slots"][i][ids].long()
        scores = logits[det.offsets[images, None] + slots]
        out[i, ids, 0] = veto(scores, claims)
        out[i, ids, 1] = veto(scores.flip(1), claims)
    return out, active
