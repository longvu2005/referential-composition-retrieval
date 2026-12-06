"""Read explicitly mentioned people around an assigned Subject pair."""

import argparse
import json
import re
import sys
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from rcr.common.data import load_rcr_data
from rcr.common.detection import DetectionCache
from rcr.common.io import sha256_file, write_json
from rcr.common.runtime import numerical_runtime
from rcr.proposed.cache.crops import CropCache
from rcr.proposed.conditions import MENTION, POLARITY, SCENE
from rcr.proposed.nn.encoders import encode_native_text
from rcr.proposed.nn.selector import image_positions
from rcr.proposed.scores import context_readout
from scripts.experiments.context_reasoner.diagnose import (
    album_components,
    label_sets,
    load_artifact,
    measure,
    re_rank,
    subsets,
    summarize,
)
from scripts.experiments.context_reasoner.evaluate import paired

PERSON = r"woman|man|girl|boy|person|child|officer|soldier|player|lady|guest"
DESCRIPTION = rf"(?:a|an|the|another|one) (?:\w+ ){{0,3}}?(?P<noun>{PERSON})\b"
BETWEEN = re.compile(
    rf"(?P<desc>{DESCRIPTION}[^,;]{{0,88}}?)\s+"
    r"(?:(?:standing|seated|sitting|positioned) )?between "
    r"(?:them|the two(?: people| subjects)?)\b"
)
EXTERNAL = re.compile(
    rf"\b(?P<verb>left of|right of|next to|beside|shaking hands with|"
    rf"holding hands with|talking to|speaking to|looking at|facing) "
    rf"(?P<desc>{DESCRIPTION}[^,;]{{0,88}})"
)
BOTH = re.compile(
    rf"\bboth(?: are)? (?:standing (?:beside|next to)|talking to|speaking to) "
    rf"(?P<desc>{DESCRIPTION}[^,;]{{0,104}})"
)
TAIL = re.compile(
    rf"\s+(?:while|and) (?=(?:subject|both|(?:a|an|another|the) (?:{PERSON}))\b)"
)
SECOND = re.compile(rf"\s+and (?=(?:a|an|another|the) (?:{PERSON})\b)")
STRIP_BETWEEN = re.compile(r"\s+(?:standing|seated|sitting|positioned)$")
OPPOSITE_PERSON = {"man": "woman", "woman": "man", "girl": "boy", "boy": "girl"}
COLORS = re.compile(
    r"\b(?:navy blue|bright blue|dark blue|light blue|dark green|light pink|black|"
    r"white|tan|beige|brown|red|blue|green|purple|pink|orange|yellow|grey|gray|"
    r"dark|striped|checkered|patterned|floral)\b\s*"
)
GARMENT = re.compile(
    r"\b(?:wearing|dressed in|in|with)\s+((?:an?\s+)?(?:\w+\s+){0,4}"
    r"(?:jacket|suit|blazer|shirt|sweater|cardigan|uniform|jeans|top|dress|glasses))\b"
)


def attributes(claim):
    """Use same-garment or neutral text anchors for concrete visual attributes."""
    output = []
    noun = claim.neutral.rsplit(" ", 1)[-1]
    if noun in OPPOSITE_PERSON:
        output.append(("head", claim.neutral, "a photo of a " + OPPOSITE_PERSON[noun]))
    for match in GARMENT.finditer(claim.prompt):
        outfit = match[1]
        neutral = COLORS.sub("", outfit)
        if outfit == neutral:
            neutral = {"jeans": "pants", "glasses": "clothes"}.get(outfit, "")
        if neutral:
            template = "a photo of a person wearing "
            output.append(("body", template + outfit, template + neutral))
    return tuple(output)


def attribute_compatibility(claim, body, head, valid, vectors, original):
    values = [original]
    for kind, description, neutral in attributes(claim):
        diff = vectors[description] - vectors[neutral]
        read = body @ diff
        if kind == "head":
            # Clothing can be an unreliable proxy for a described person.
            read = 0.35 * read + 0.65 * torch.where(valid, head @ diff, read)
        values.append((40 * read).sigmoid())
    return torch.stack(values).clamp_min(1e-5).log().mean(0).exp()


@dataclass(frozen=True)
class Witness:
    relation: str
    roles: tuple
    prompt: str
    neutral: str
    signs: tuple = ()
    distinct_group: bool = False


def appearance(text, noun):
    text = STRIP_BETWEEN.sub("", text).strip(" ,;.")
    text = re.sub(r"^(?:the|another|one) ", "a ", text)
    return "a photo of " + text, "a photo of a " + noun


def witnesses(sample):
    """Resolve each witness from public text, keeping Subject slot references."""
    ids = {str(s["subject_id"]): i for i, s in enumerate(sample["subjects"])}
    if len(ids) != 2:
        return ()
    text = " ".join(SCENE.sub("", sample["final_change"]).casefold().split())
    mentions = list(MENTION.finditer(text))
    if {m[1] for m in mentions} != set(ids) or POLARITY.search(text):
        return ()
    result = []
    for match in BETWEEN.finditer(text):
        phrase, noun = match.group("desc", "noun")
        if not MENTION.search(phrase):
            result.append(Witness("between", (0, 1), *appearance(phrase, noun)))
    if match := BOTH.search(text):
        for phrase in SECOND.split(match["desc"].strip(" ,;.")):
            if (person := re.match(DESCRIPTION, phrase)) and not MENTION.search(phrase):
                result.append(
                    Witness(
                        "near",
                        (0, 1),
                        *appearance(phrase, person["noun"]),
                        distinct_group=True,
                    )
                )
    for i, mention in enumerate(mentions):
        end = mentions[i + 1].start() if i + 1 < len(mentions) else len(text)
        clause = re.split(
            r"\b(?:and|while) both\b", text[mention.end() : end], maxsplit=1
        )[0].strip(" ,;.")
        if "between them" in clause:
            continue
        if not (match := EXTERNAL.search(clause)):
            continue
        phrase = TAIL.split(match["desc"], maxsplit=1)[0]
        if MENTION.search(phrase) or re.search(r"\b(?:both|them|between)\b", phrase):
            continue
        sign = {"left of": -1, "right of": 1}.get(match["verb"], 0)
        prompt, neutral = appearance(phrase, match["noun"])
        role = ids[mention[1]]
        if sign and (
            re.match(r"^(?:the )?same\b", phrase) or phrase.startswith("the ")
        ):
            linked = [
                j
                for j, w in enumerate(result)
                if w.relation == "side"
                and w.neutral == neutral
                and (re.match(r"^(?:the )?same\b", phrase) or w.prompt == prompt)
            ]
            if len(linked) == 1:
                j = linked[0]
                result[j] = replace(
                    result[j],
                    roles=(*result[j].roles, role),
                    signs=(*result[j].signs, sign),
                )
                continue
        if re.match(r"^(?:the )?same\b", phrase):
            continue
        result.append(
            Witness(
                "side" if sign else "near",
                (role,),
                prompt,
                neutral,
                (sign,) if sign else (),
            )
        )
    return tuple(dict.fromkeys(result))


class Gallery:
    def __init__(self, detections, crops):
        self.det = detections
        self.crop = crops
        self.body = F.normalize(crops.body.float(), dim=-1)
        self.head = F.normalize(crops.head.float(), dim=-1)
        self.geometry = torch.cat(
            [
                image_positions(self.det.load_geometry(i))[0]
                for i in range(len(self.det.image_ids))
            ]
        )

    def score(self, images, assigned, claims, vectors, *, contrast=False):
        # The Subject assignment stays fixed. Only unassigned people can
        # supply evidence for an explicitly stated third person.
        counts = self.det.offsets.diff()[images]
        columns = torch.arange(int(counts.max()))
        slots = (self.det.offsets[images, None] + columns).clamp_max(len(self.body) - 1)
        valid = (columns < counts[:, None]) & ~(
            columns[None, :, None] == assigned[:, None]
        ).any(-1)
        geometry = self.geometry[slots]
        selected = self.geometry[self.det.offsets[images, None] + assigned]
        head_ok = geometry[..., 8].bool()
        score = []
        for claim in claims:
            if claim.relation == "between":
                lo, hi = selected[..., 6].amin(1), selected[..., 6].amax(1)
                left = (geometry[..., 6] - lo[:, None] - 0.012) / 0.023
                right = (hi[:, None] - geometry[..., 6] - 0.012) / 0.023
                match = left.sigmoid() * right.sigmoid()
            elif claim.relation == "side":
                offset = selected[:, claim.roles, 6, None] - geometry[:, None, :, 6]
                sign = offset.new_tensor(claim.signs)[None, :, None]
                match = ((sign * offset - 0.018) / 0.035).sigmoid().amin(1)
            else:
                actor = selected[:, claim.roles]
                dx = (actor[..., 6, None] - geometry[:, None, :, 6]).abs()
                dy = (actor[..., 1, None] - geometry[:, None, :, 1]).abs()
                size = (actor[..., 2, None] + geometry[:, None, :, 2]).clamp_min(0.08)
                height = (actor[..., 3, None] + geometry[:, None, :, 3]).clamp_min(0.15)
                match = (
                    (-(dx / size).square() - 0.5 * (dy / height).square()).exp().amin(1)
                )
            native = torch.stack((vectors[claim.prompt], vectors[claim.neutral]), -1)
            body_views, head_views = self.body[slots], self.head[slots]
            body = body_views @ native
            head = head_views @ native
            pooled = 0.85 * body + 0.15 * torch.where(head_ok[..., None], head, body)
            specific, neutral = pooled.unbind(-1)
            semantic = (
                (0.75 * specific + 0.25 * (specific - neutral) - 0.10) / 0.040
            ).sigmoid()
            if contrast:
                semantic = attribute_compatibility(
                    claim,
                    body_views,
                    head_views,
                    head_ok,
                    vectors,
                    semantic,
                )
            score.append(
                torch.stack((match * semantic, match, semantic), -1).masked_fill(
                    ~valid[..., None], 0
                )
            )
        if len(score) == 1:
            return score[0].amax(1)
        if (
            len(score) == 2
            and len(columns) > 1
            and all(w.distinct_group for w in claims)
        ):
            # Conjunction with distinct contextual people. A single proposal
            # cannot simultaneously be both separate described witnesses.
            joint = (score[0][:, :, None, :] * score[1][:, None, :, :]).sqrt()
            diag = torch.eye(len(columns), dtype=torch.bool)[None, :, :, None]
            return joint.masked_fill(diag, 0).amax((1, 2))
        return torch.stack([s.amax(1) for s in score]).amin(0)


def text_request(args):
    texts = set()
    counts = {}
    for name, file, final in args.baseline:
        data = load_rcr_data(final)
        _, _, rows = load_artifact(file, data)
        specs = [w for row in rows for w in witnesses(row)]
        counts[name] = dict(Counter(w.relation for w in specs))
        texts.update(p for w in specs for p in (w.prompt, w.neutral))
        if args.contrast:
            texts.update(
                p for w in specs for _, pos, neg in attributes(w) for p in (pos, neg)
            )
    write_json(args.output, {"texts": sorted(texts), "predicates": counts})
    print(counts, len(texts), flush=True)


def experiments(args):
    detector = DetectionCache(args.detections)
    crops = CropCache(args.crops)
    crops.validate_detections(detector)
    bank = torch.load(args.text, map_location="cpu", weights_only=True)
    vectors = dict(zip(bank["texts"], bank["vectors"], strict=True))
    gallery = Gallery(detector, crops)
    metric, mechanism, saved, features = {}, {}, {}, {}
    for name, file, final in args.baseline:
        data = load_rcr_data(final)
        output, _, samples = load_artifact(file, data)
        if output["provenance"]["caches"]["detection_cache_id"] != detector.cache_id:
            raise ValueError("the frozen candidate assignments use different slots")
        mask = output["context_support"]
        frozen = output["complete_support"] & output["confidence"].gt(0)
        supported = mask.clone()
        read = torch.zeros((*mask.shape, 2, 3))
        row_sizes = Counter()
        for i, row in enumerate(samples):
            claims = witnesses(row)
            if not claims or not frozen[i].any():
                continue
            ids = frozen[i].nonzero().flatten()
            images = torch.tensor(
                [
                    detector.by_id[output["gallery_ids"][j]]
                    for j in output["coarse_topm"][i, ids].tolist()
                ]
            )
            slots = output["target_slots"][i][ids].long()
            read[i, ids, 0] = gallery.score(
                images, slots, claims, vectors, contrast=args.contrast
            )
            read[i, ids, 1] = gallery.score(
                images, slots.flip(-1), claims, vectors, contrast=args.contrast
            )
            supported[i, ids] = True
            row_sizes[row["case_type"]] += 1
        base = torch.stack(
            (output["h_bound"], 2 * output["h_unbound"] - output["h_bound"]), -1
        )
        labels = label_sets(data, output, samples)
        settings = output["score_config"]
        scale = settings["calibration"]["context_scale"]
        candidates = {"A4": output}
        for index, arm in enumerate(
            ("semantic_witness", "witness_geometry", "witness_unlocalized")
        ):
            has_witness = torch.tensor([bool(witnesses(row)) for row in samples])
            use = frozen & has_witness[:, None]
            correction = (1.2 * ((read[..., index] + 0.08) / 0.58).log()).clamp(
                -2.25, 0.75
            )
            h = base + correction.masked_fill(~use[..., None], 0)
            value = context_readout(h[..., 0], h.mean(-1), supported, scale)[0]
            candidates[arm] = re_rank(output, value)
            if arm == "semantic_witness":
                common = context_readout(h[..., 0], h.mean(-1), mask, scale)[0]
                candidates[f"{arm}_common"] = re_rank(output, common)
        metric[name] = {
            arm: measure(data, samples, ranked, labels)
            for arm, ranked in candidates.items()
        }
        mechanism[name] = {
            "supported_queries": dict(row_sizes),
            "baseline_sha256": sha256_file(file),
        }
        features[name] = {
            "support": supported,
            "frozen": frozen,
            "raw": read,
            "active": torch.tensor([bool(witnesses(r)) for r in samples]),
        }
        saved[name] = {arm: z["rankings"] for arm, z in candidates.items()}
        print(
            name,
            {
                arm: round(100 * z["overall"]["full_map"], 4)
                for arm, z in metric[name].items()
            },
            flush=True,
        )
    parts = subsets(samples)
    result = paired(metric, parts, album_components(samples))
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save(saved, args.output / "rankings.pt")
    torch.save(features, args.output / "features.pt")
    write_json(
        args.output / "report.json",
        {
            "text_sha256": sha256_file(args.text),
            "mechanism": mechanism,
            "paired": result,
            "metrics": metric,
            "summaries": {
                k: {a: summarize(s) for a, s in arms.items()}
                for k, arms in metric.items()
            },
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    for stage in ("request", "evaluate"):
        child = sub.add_parser(stage)
        child.add_argument("--baseline", nargs=3, action="append", required=True)
        child.add_argument("--output", type=Path, required=True)
        child.add_argument("--contrast", action="store_true")
        if stage == "evaluate":
            for key in ("text", "detections", "crops"):
                child.add_argument(f"--{key}", type=Path, required=True)
    encode = sub.add_parser("encode")
    encode.add_argument("--device", default="cpu")
    args = cli.parse_args()
    torch.set_num_threads(3)
    if args.stage == "request":
        text_request(args)
    elif args.stage == "evaluate":
        experiments(args)
    else:
        texts = json.load(sys.stdin)["texts"]
        device = torch.device(args.device)
        with redirect_stdout(sys.stderr):
            encoded = encode_native_text(texts, device)
        torch.save(
            {
                "texts": texts,
                "vectors": encoded,
                "runtime": numerical_runtime(device),
            },
            sys.stdout.buffer,
        )


if __name__ == "__main__":
    main()
