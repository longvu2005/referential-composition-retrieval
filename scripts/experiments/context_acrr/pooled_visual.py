"""Compare raw ROI vectors with the same vectors read by SigLIP's frozen head."""

import argparse
from pathlib import Path

import torch

from rcr.common.io import sha256_file
from rcr.common.runtime import numerical_runtime
from rcr.common.torch_io import save_torch
from rcr.evaluation.provenance import digest_json
from rcr.proposed.nn.encoders import SIGLIP_MODEL, SIGLIP_REVISION


@torch.inference_mode()
def project(path, output, device):
    from transformers import SiglipVisionModel

    bank = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    pretrained = SiglipVisionModel.from_pretrained(
        SIGLIP_MODEL, revision=SIGLIP_REVISION
    )
    pool = pretrained.vision_model.head.eval().requires_grad_(False).to(device)
    del pretrained
    person = torch.zeros_like(bank["person"])
    for rows in bank["region_valid"].nonzero().flatten().split(512):
        # A single token makes pooling independent of the original ROI size.
        tokens = bank["person"][rows, None, :].float().to(device)
        person[rows] = pool(tokens).cpu().to(person.dtype)
    if not torch.isfinite(person).all():
        raise ValueError("SigLIP pooler produced non-finite person vectors")
    provenance = {
        "parent_visual_cache_id": bank["cache_id"],
        "parent_visual_sha256": sha256_file(path),
        "person_stream": "frozen SigLIP vision pooler on each mean ROI token",
        "siglip_model": SIGLIP_MODEL,
        "siglip_revision": SIGLIP_REVISION,
        "runtime": numerical_runtime(device),
        "source_sha256": sha256_file(Path(__file__)),
    }
    cache_id = digest_json(provenance)[:32]
    save_torch(
        {**bank, "cache_id": cache_id, "provenance": provenance, "person": person},
        output,
    )
    print(
        f"{int(bank['region_valid'].sum())} reprojected person vectors, {cache_id}",
        flush=True,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--visual", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    torch.set_num_threads(3)
    project(args.visual, args.output, torch.device(args.device))


if __name__ == "__main__":
    main()
