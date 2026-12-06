"""Create reviewer-ready thumbnails and prioritize pending labels by frozen support."""

import argparse
import copy
import csv
import hashlib
import html
import json
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from cohorts import load_cohort
from inputs import load, read
from rcr.common.io import iter_jsonl, write_json

from unary import MARKER, extract, single_slots


SEEDS = (0, 21)
PALETTE = {1: "#17a4f8", 2: "#fb9a34"}


def support(row, gallery, image):
    position = (row["local_indices"] == gallery[image]).nonzero().flatten()
    if not len(position):
        return {"evidence": "outside_saved_candidates", "top500": False}
    index, = position.tolist()
    valid = row["coverage"][index] > 0
    slots, eligible = single_slots(row["membership"], row["assignment"][index:index + 1])
    if not eligible[0]:
        status = "multiple"
    elif not valid or not slots[0].ge(0).any():
        status = "null"
    else:
        status = "complete" if slots[0].ge(0).all() else "partial"
    return {"evidence": status, "top500": index < 500, "coverage": float(row["coverage"][index])}


def image_info(data, image, subjects):
    tags = {str(i): s["subject_id"] for s in subjects for i in s["identity_ids"]}
    return {"image_id": image, "path": data.images_by_id[image]["path"],
            "boxes": [{**{key: b[key] for key in ("x", "y", "width", "height")},
                       "subject": tags[str(b["identity_id"])]}
                      for b in data.gt_head_boxes_by_image.get(image, []) if str(b["identity_id"]) in tags]}


def conditions(task):
    return [task["positive_condition"]] + ([task["opposite_condition"]] if "opposite_condition" in task else [])


def annotate_support(task, fixed, gallery):
    for view in task["targets"]:
        view["D_eligibility"] = {seed: support(fixed[seed]["rows"][task["sample_id"]],
                                                gallery[seed], view["image_id"]) for seed in SEEDS}
    return task


def candidates_for_swap(data, rows, name, specs, fixed, gallery):
    """Propose a sentence for review. Its label is always pending."""
    candidates = []
    for row in rows:
        qid = row["sample_id"]
        public = specs[qid]["positive"]
        existing = specs[qid]["paired"]
        query, _ = extract(public)
        if (row["case_type"] != "DUAL" or query is None or len(query.captions) != 2
            or query.captions[0] == query.captions[1]
            or any(len(s["identity_ids"]) != 1 for s in row["subjects"])):
            continue
        eligible = [image for image in sorted(set(row["positive_image_ids"]))
                    if not (existing and existing["kind"] == "pure" and image == existing["target"])
                    and all(support(fixed[s]["rows"][qid], gallery[s], image)["evidence"] == "complete" for s in SEEDS)]
        if not eligible:
            continue
        image = eligible[0]
        a, b = map(lambda s: str(s["subject_id"]).casefold(), public["subjects"])
        swap = {a: b, b: a}
        flipped = MARKER.sub(lambda m: m[1] + swap[m[2].casefold()], public["final_change"])
        wrong, _ = extract({**public, "final_change": flipped})
        if wrong is None or wrong.captions != query.captions[::-1]:
            continue
        task = {
            "kind": "proposed_pure_swap", "cohort": name, "sample_id": qid, "case": "DUAL", "status": "pending",
            "component": specs[qid]["component"], "selector": row["final_desc"],
            "reference": image_info(data, row["query_image_id"], row["subjects"]),
            "targets": [image_info(data, image, row["subjects"])],
            "positive_condition": public["final_change"], "opposite_condition": flipped,
            "possible_positive_targets": len(eligible),
            "outcomes": [[{"value": True, "source": f"reviewed_positive:{qid}"}], [None]],
            "reason": "Fill the same-image binding endpoint with complete frozen evidence in both D seeds.",
            "questions": ["Verify whether each subject is correctly identified and the boxes mark the right person.",
                          "Assess the swapped condition independently. It can be true, false, or uncertain."],
        }
        candidates.append(annotate_support(task, fixed, gallery))
    candidates.sort(key=lambda t: hashlib.sha256(t["sample_id"].encode()).digest())
    # First spread annotation across components. Additional requests in a
    # component follow only if there are fewer distinct components than slots.
    first, rest = [], []
    used = set()
    for t in candidates:
        (rest if t["component"] in used else first).append(t)
        used.add(t["component"])
    return (first + rest)[:16], len(candidates)


def thumbnail(root, target, view):
    path = root / view["path"]
    if not path.is_file():
        raise FileNotFoundError(path)
    colors = {str(k): v for k, v in PALETTE.items()}
    with Image.open(path) as source:
        image = source.convert("RGB")
    width, height = image.size
    image.thumbnail((520, 390))
    sx, sy = image.width / width, image.height / height
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for box in view.get("detection_overlays", []):
        x1, y1, x2, y2 = box["body"]
        x, y = max(0, x1 * sx), max(0, y1 * sy)
        draw.rectangle((x, y, min(image.width - 1, x2 * sx), min(image.height - 1, y2 * sy)),
                       outline=box["color"], width=2)
        draw.text((x + 2, y + 2), box["label"], fill=box["color"], font=font,
                  stroke_width=2, stroke_fill="#161616")
    for b in view["boxes"]:
        x, y, w, h = b["x"] * sx, b["y"] * sy, b["width"] * sx, b["height"] * sy
        sid = str(b["subject"])
        color = colors.get(sid, "#d6d966")
        draw.rectangle((x, y, x + w, y + h), outline=color, width=3)
        name = f"Subject {sid}"
        baseline = max(0, y - 14)
        draw.rectangle((x, baseline, x + draw.textlength(name, font=font) + 6, baseline + 13), fill=color)
        draw.text((x + 3, baseline + 1), name, fill="#17232f", font=font)
    image.save(target, "JPEG", quality=82, optimize=True)


def output_queue(args, tasks):
    directory = args.output / "annotations"
    thumbs = directory / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    index = []
    reviews = []
    for i, task in enumerate(tasks, 1):
        sample = task["sample_id"]
        task["review_id"] = f"B{i:03d}"
        parts = []
        for label, view in zip(("Tham chiếu", "Ảnh A", "Ảnh B"), [task["reference"], *task["targets"]]):
            stem = hashlib.sha256((sample + view["image_id"]).encode()).hexdigest()[:16]
            name = f"{stem}.jpg"
            if not (thumbs / name).exists():
                thumbnail(args.images, thumbs / name, view)
            view["preview"] = f"thumbs/{name}"
            parts.append(f'<figure><img src="{view["preview"]}" loading="lazy" alt="{label}"><figcaption>'
                         f'{label}<br>{html.escape(view["image_id"])}</figcaption></figure>')
        badges = {"verified_image_contrast": "Cặp ảnh cùng danh tính", "two_image_two_text": "Hai ảnh × hai câu",
                  "proposed_pure_swap": "Cặp đảo vai cần duyệt"}
        captions = []
        for k, (condition, labels) in enumerate(zip(conditions(task), task["outcomes"], strict=True), 1):
            captions.append(f"<li>{html.escape(condition)}<ul>")
            for j, label in enumerate(labels):
                name = "A" if j == 0 else "B"
                state = ("Đúng đã xác minh" if label["value"] else "Sai đã xác minh") if label else "Chờ duyệt"
                captions.append(f"<li>Ảnh {name} · {state}</li>")
                if label is None:
                    reviews.append({"review_id": task["review_id"], "cohort": task["cohort"],
                                    "sample_id": sample, "reference": task["reference"]["image_id"],
                                    "image": task["targets"][j]["image_id"], "condition": condition,
                                    "condition_index": k, "label": "", "reviewer": "", "notes": ""})
            captions.append("</ul></li>")
        index.append(f'<section><h2>{task["review_id"]} · {badges[task["kind"]]} · {task["cohort"]}</h2>'
                     f'<p>{html.escape(task["selector"])}</p><div class="images">{"".join(parts)}</div>'
                     f'<ol>{"".join(captions)}</ol><p>{html.escape(task["reason"])}</p>'
                     f'<small>{html.escape(sample)}</small></section>')
    (directory / "queue.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks))
    with (directory / "review-template.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=reviews[0].keys())
        writer.writeheader()
        writer.writerows(reviews)
    (directory / "review.html").write_text(
        '<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<title>Duyệt nhãn Subject · RCR</title><style>body{max-width:1230px;margin:28px auto;padding:0 18px;'
        'font:16px/1.5 system-ui;background:#f5f7fb;color:#17232f}section{background:white;padding:18px;'
        'border:1px solid #dbe3ee;border-radius:8px;margin:18px 0}h2{font-size:1.2em;margin:0}figure{margin:0}'
        '.images{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}'
        'img{max-width:100%;width:auto;height:260px;object-fit:contain;object-position:left bottom}small,figcaption{'
        'overflow-wrap:anywhere;color:#425468}a{color:#075bb3}</style><body>'
        '<h1>Duyệt nhãn Subject · RCR</h1><p>Đối chiếu danh tính trong các khung màu với ảnh tham chiếu. '
        'Chấm từng câu trên từng ảnh và điền true, false hoặc uncertain vào '
        '<a href="review-template.csv">phiếu CSV</a>. Nếu không nhìn rõ hành động hoặc người được nhắc, chọn uncertain.</p>'
        + "".join(index) + "</body></html>",
        encoding="utf-8",
    )
    return len(reviews)


def run(args):
    torch.set_num_threads(2)
    meta = read(args.output / "p0-inputs.json")
    original = list(iter_jsonl(args.output / "annotation-queue.jsonl"))
    all_tasks, feasibility = [], {}
    for name, cohort in meta.items():
        data, rows, _ = load_cohort(args.pilot, args.extra, name)
        fixed = {seed: load(args.prior / "remote" / f"D-{seed}-{name}" / "frozen_candidates.pt") for seed in SEEDS}
        gallery = {seed: {img: i for i, img in enumerate(fixed[seed]["gallery_ids"])} for seed in SEEDS}
        existing = [annotate_support(copy.deepcopy(t), fixed, gallery) for t in original if t["cohort"] == name]
        groups = cohort["rows"]
        for task in existing:
            task["component"] = groups[task["sample_id"]]["component"]
        extras, all_extras = candidates_for_swap(data, rows, name, groups, fixed, gallery)

        def eligibility(task):
            return sum(v["evidence"] in {"partial", "complete"} for view in task["targets"]
                       for v in view["D_eligibility"].values())

        for kind in ("verified_image_contrast", "two_image_two_text"):
            batch = [t for t in existing if t["kind"] == kind]
            all_tasks.extend(sorted(batch, key=eligibility, reverse=True))
        all_tasks.extend(extras)
        feasibility[name] = {"proposed_pure_swaps": len(extras), "available_proposed_pure_swaps": all_extras,
                             "image_tasks": len(existing),
                             "image_tasks_both_images_eligible_both_seeds": sum(eligibility(t) == 4 for t in existing)}
    reviewed_cells = output_queue(args, all_tasks)
    write_json(args.output / "annotations" / "manifest.json", {
        "tasks": len(all_tasks), "pending_cells": reviewed_cells,
        "cases": dict(Counter(t["kind"] for t in all_tasks)), "cohorts": feasibility,
        "policy": "Reviewer-facing tasks only. Pending, uncertain and unreviewed changes never become labels automatically."
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "pilot", "extra", "output", "images"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
