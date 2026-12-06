"""Public unary predicate parsing and shared native/learned matrix reductions."""

import re
from dataclasses import dataclass

import torch
from torch import nn

from rcr.proposed.nn.binding import EvidenceBinding, box_center_size


PARSER_VERSION = "public-unary-v2"
MARKER = re.compile(r"\b(subject\s+)(\d+|[a-z])\b", re.I)
PREFIX = re.compile(r"^\s*then retrieve target images where\s+", re.I)
SEPARATOR = re.compile(r"(?:\s*[,;])?\s+(?:and|while|whereas)\s*$|\s*[,;]\s*$")
SINGULAR = re.compile(
    r"^(?:is|was|has|does|wears|holds|sits|stands|walks|runs|smiles|looks|carries|"
    r"rides|plays|eats|drinks|reads|works|speaks|uses|kneels|crouches|leans|drives)\b"
)
PEOPLE_OR_RELATION = re.compile(
    r"\b(?:man|woman|people|person|girl|boy|adult|child|children|baby|infant|"
    r"teammate|opponent|player|partner|friend|companion|group|crowd|audience)\b"
    r"|\beach other\b|\bone another\b|\b(?:together|nearby|side by side)\b"
    r"|\b(?:them|they|their|him|hers|someone)\b"
    r"|\b(?:shaking|clasping|holding)\s+(?:[^,.]{0,30}\s+)?(?:someone's|an adult's|hands with)\b"
    r"|\b(?:interacting|hugging|kissing|supporting|following|pushing|pulling)\s+(?:with\s+)?(?:him|her|someone)\b"
    r"|\b(?:being held|is carried|being carried)\b"
)
COMPLEX = re.compile(r"\b(?:either|neither|nor|unless|or|although|except)\b|\bnot\b.*\bbut\b")
SELF_POSSESSIVE = re.compile(
    r"\b(?:his|her|their)\s+(?!(?:own|left|right|both|back|head|hair|face|mouth|eyes?|ears?|"
    r"arms?|hands?|legs?|foot|feet|shoulders?|chest|knees?|lap|waist|body|neck)\b)"
)
SELECTOR_MARKER = re.compile(r"\bsubject\s+(\d+|[a-z])\s+as\s+", re.I)
PLURAL_SELECTOR = re.compile(
    r"^(?:(?:the|a|an)\s+)?(?:two|three|four|five|six|several|both|pair|couple|group|"
    r"family|crowd|men|women|boys|girls|children|people)\b"
    r"|\b(?:and|with)\s+(?:the\s+|a\s+|an\s+|another\s+)?(?:\w+\s+){0,2}"
    r"(?:man|woman|boy|girl|adult|child|baby|person)\b"
)


@dataclass(frozen=True)
class UnaryQuery:
    captions: tuple[str, ...]
    full: str


def extract(sample):
    """Read only the public condition and declared Subject slots."""
    ids = [str(row["subject_id"]).casefold() for row in sample["subjects"]]
    if len(ids) not in (1, 2) or len(set(ids)) != len(ids):
        return None, "subject_count"
    selector = " ".join(sample.get("final_desc", "").casefold().split())
    selected = list(SELECTOR_MARKER.finditer(selector))
    if len(selected) != len(ids) or {match[1] for match in selected} != set(ids):
        return None, "unsupported_selector_syntax"
    for i, mark in enumerate(selected):
        end = selected[i + 1].start() if i + 1 < len(selected) else len(selector)
        if PLURAL_SELECTOR.search(selector[mark.end():end]):
            return None, "plural_or_ambiguous_selector"
    text = " ".join(PREFIX.sub("", sample["final_change"]).casefold().split())
    text = text.rstrip(" .!?;")
    mentions = list(MARKER.finditer(text))
    if (
        len(mentions) != len(ids) or mentions[0].start() != 0
        or {match[2].casefold() for match in mentions} != set(ids)
    ):
        return None, "ambiguous_subject_reference"
    by_id = {}
    for i, marker in enumerate(mentions):
        end = mentions[i + 1].start() if i + 1 < len(mentions) else len(text)
        clause = text[marker.end():end]
        if i + 1 < len(mentions):
            delimiter = SEPARATOR.search(clause)
            if delimiter is None:
                return None, "missing_clause_separator"
            clause = clause[:delimiter.start()]
        clause = clause.strip(" ,;.")
        if not SINGULAR.match(clause):
            return None, "unsupported_clause_syntax"
        if PEOPLE_OR_RELATION.search(clause) or SELF_POSSESSIVE.search(clause):
            return None, "interpersonal_or_coreference"
        if COMPLEX.search(clause):
            return None, "complex_logic"
        by_id[marker[2].casefold()] = "a person " + clause
    full = MARKER.sub("the person", sample["final_change"].casefold())
    return UnaryQuery(tuple(by_id[sid] for sid in ids), full), "supported"


def normalized_condition(text):
    """Dictionary key for the same explicit condition, preserving slot labels."""
    return " ".join(PREFIX.sub("", text).casefold().split()).rstrip(" .!?;")


def joint_rename(sample):
    """Rename IDs and store slots in the new label order, returning that permutation."""
    subjects = sample["subjects"]
    width = len(subjects)
    remap = {str(subject["subject_id"]).casefold(): width - i
             for i, subject in enumerate(subjects)}
    perm = list(reversed(range(width)))
    renamed = dict(sample)
    for key in ("final_change", "final_desc", "final_instruction"):
        if key in renamed:
            renamed[key] = MARKER.sub(
                lambda match: match[1] + str(remap[match[2].casefold()])
                if match[2].casefold() in remap else match[0], renamed[key],
            )
    renamed["subjects"] = [{"subject_id": remap[str(subjects[i]["subject_id"]).casefold()]} for i in perm]
    return renamed, perm


def single_slots(membership, assignments):
    """Preserve the entire matched set when it has at most one crop per Subject."""
    belongs = membership.gt(0)[None] & assignments.ge(0)[:, None]
    counts = belongs.sum(-1)
    selected = torch.where(belongs, assignments[:, None].long(), -1)
    slots = selected.amax(-1) if selected.shape[-1] else torch.full_like(counts, -1)
    eligible = (counts <= 1).all(-1)
    return slots.masked_fill(~eligible[:, None], -1), eligible


def matrix(text, people, valid):
    """Use native normalized 768-dimensional embeddings and mask missing columns."""
    return (text.float()[:, :, None] * people.float()[:, None]).sum(-1).masked_fill(~valid[:, None], 0)


def reduce_scores(values, k, *, bound):
    diagonal = values.diagonal(dim1=-2, dim2=-1).sum(-1) / k
    if bound or k == 1:
        return diagonal
    reverse = (values[:, 0, 1] + values[:, 1, 0]) / 2
    return torch.maximum(diagonal, reverse)


def native_controls(predicates, full, people, global_image, valid):
    compatibility = matrix(predicates, people, valid)
    count = predicates.shape[1]
    scene = (predicates.float() * global_image.float()[:, None]).sum(-1)
    local = (full.float()[:, None] * people.float()).sum(-1)
    return {
        "N1": (scene.sum(-1) / count).masked_fill(~valid.any(-1), 0),
        "N2": local.masked_fill(~valid, 0).sum(-1) / count,
        "N3": reduce_scores(compatibility, count, bound=True),
        "N4": reduce_scores(compatibility, count, bound=False),
    }, compatibility


class NativeReader(nn.Module):
    """Shared, crop-anchored compatibility with a zero-initialized output."""

    def __init__(self, *, scene, epsilon, dim=256, heads=4, dropout=.1):
        super().__init__()
        self.scene = scene
        self.epsilon = epsilon
        self.text = nn.Linear(768, dim)
        self.reader = EvidenceBinding(768, dim, heads, dropout)
        self.output = nn.Linear(dim, 768)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, text, people, evidence, valid):
        projected = self.reader.project(evidence)
        person = box_center_size(evidence.boxes.float())
        head = box_center_size(evidence.heads.float())
        size = person[..., 2:].clamp_min(.02)
        head_relative = ((head[..., :2] - person[..., :2]) / size).clamp(-2., 2.)
        head_size = (head[..., 2:] / size).clamp(0., 2.)
        head_valid = evidence.head_valid & valid
        relative = torch.cat((head_relative, head_size), -1).masked_fill(~head_valid[..., None], 0)
        geometry = torch.cat((torch.zeros_like(person), relative, head_valid[..., None].float()), -1)
        projected.geometry = self.reader.geometry_proj(geometry)
        if not self.scene:
            projected.scene_mask = torch.zeros_like(projected.scene_mask)
        predicates = self.text(text.float())
        reads = self.reader(predicates[:, None].expand(-1, people.shape[1], -1, -1), projected)
        delta = self.output(reads).float().transpose(1, 2)
        norm = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
        step = delta / norm.clamp_min(1.)
        updated = people.float()[:, None] + self.epsilon * step
        raw_norm = updated.norm(dim=-1, keepdim=True)
        # At zero residual this uses exactly the same anchor as the native
        # comparison, with the derivative of normalization still available.
        denom = raw_norm + (1. - raw_norm.detach()).masked_fill(norm > 0, 0)
        unit = updated / denom.clamp_min(1e-12)
        scores = (text.float()[:, :, None] * unit).sum(-1)
        return scores.masked_fill(~valid[:, None], 0), norm.squeeze(-1)


def paired_readout(compatibility, rows, *, bound):
    """Select both ordered readings from a shared matrix of unique predicate text."""
    inputs = compatibility[:, None].expand(-1, rows.shape[1], -1, -1)
    matrices = inputs.gather(2, rows[..., None].expand(-1, -1, -1, inputs.shape[-1]))
    values = reduce_scores(matrices.flatten(0, 1), rows.shape[-1], bound=bound)
    return values.unflatten(0, rows.shape[:2])
