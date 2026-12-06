"""Build and validate a small, local review queue for missing image labels."""

# The embedded HTML and JS keep the review form usable offline.
# ruff: noqa: E501

import argparse
import csv
import html
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch
from audit_ladder import Archive, arguments
from cohorts import load_cohort
from diagnose import groups_from_truth
from review_queue import conditions, thumbnail

from rcr.common.io import iter_jsonl, sha256_file, write_json, write_jsonl
from rcr.dataset.context_pairs import digest
from rcr.proposed.supervision import align_identities

LABELS = (
    "Positive",
    "Negative",
    "Ambiguous",
    "Invalid condition",
    "Insufficient visual evidence",
)
SEED_COLORS = {"0": "#5ee784", "21": "#ff83d9", "oracle": "#ffe179"}


def selected_tasks(archive, previous, rows):
    def both(task):
        return len(task["targets"]) == 2 and all(
            seed["evidence"] in ("partial", "complete")
            for t in task["targets"]
            for seed in t["D_eligibility"].values()
        )

    seven = [t for t in previous if t["cohort"] == "train" and both(t)]
    assert len(seven) == 7
    for task in seven:
        task["priority"] = "Semantic Image Loss"
    chosen, seen = list(seven), {t["component"] for t in seven}
    prov = {"first_pass": len(seven), "2x2": {}}

    @lru_cache(None)
    def labels(cohort, image):
        data, _ = rows[cohort]
        det = archive.det
        return align_identities(
            det.load_geometry(det.by_id[image]),
            data.gt_head_boxes_by_image.get(image, []),
        )

    for name, quota in (("train", 3), ("dev", 2)):
        _, table = rows[name]
        candidates = []
        for task in previous:
            if (
                task["cohort"] != name
                or task["kind"] != "two_image_two_text"
                or task in chosen
            ):
                continue
            if sum(cell is None for line in task["outcomes"] for cell in line) != 2:
                continue
            q = task["reference"]["image_id"]
            sample = table[task["sample_id"]]
            targets = [t["image_id"] for t in task["targets"]]
            if any(
                groups_from_truth(sample, labels(name, q), labels(name, target)) is None
                for target in targets
            ):
                continue
            parser_support = sum(
                s["evidence"] in ("partial", "complete")
                for t in task["targets"]
                for s in t["D_eligibility"].values()
            )
            complete_support = sum(
                s["evidence"] == "complete"
                for t in task["targets"]
                for s in t["D_eligibility"].values()
            )
            both_topk = sum(
                s.get("top500", False)
                for t in task["targets"]
                for s in t["D_eligibility"].values()
            )
            candidates.append(
                (
                    (-complete_support, -parser_support, -both_topk, task["review_id"]),
                    task,
                )
            )
        accepted = 0
        for _, task in sorted(candidates, key=lambda item: item[0]):
            if accepted == quota:
                break
            if task["component"] in seen:
                continue
            task["priority"] = "2×2 với assignment oracle"
            chosen.append(task)
            accepted += 1
            seen.add(task["component"])
        prov["2x2"][name] = {
            "oracle_observable_candidates": len(candidates),
            "selected": accepted,
        }
    return chosen, prov


def boxes(det, image):
    layout = det.load_geometry(det.by_id[image])
    return [
        {
            "slot": j,
            "body": p.tolist(),
            "head": layout["head_boxes_pixel"][j].tolist()
            if layout["head_valid"][j]
            else None,
        }
        for j, p in enumerate(layout["boxes_pixel"])
    ]


def geometry(task, archive, fixed, table):
    sample = table[task["sample_id"]]
    view = task["reference"]
    image = view["image_id"]
    view["detections"] = boxes(archive.det, image)
    data = task["cohort"]
    subjects = [s["subject_id"] for s in sample["subjects"]]
    truth_map = {
        str(pid): subject["subject_id"]
        for subject in sample["subjects"]
        for pid in subject["identity_ids"]
    }
    view["oracle_membership"] = [
        {"slot": j, "subject": truth_map[label]}
        for j, label in enumerate(view["identities"])
        if label in truth_map
    ]
    view["predicted_membership"] = {}
    view["detection_overlays"] = []
    for t in task["targets"]:
        t["detections"] = boxes(archive.det, t["image_id"])
        t["assignments"] = {}
        t["detection_overlays"] = []
        t["oracle_assignment"] = []
        for item in view["oracle_membership"]:
            pid = view["identities"][item["slot"]]
            if t["identities"].count(pid) == 1:
                target = t["identities"].index(pid)
                t["oracle_assignment"].append(
                    {"subject": item["subject"], "ref": item["slot"], "target": target}
                )
                t["detection_overlays"].append(
                    {
                        "body": t["detections"][target]["body"],
                        "label": f"O S{item['subject']}/#{target}",
                        "color": SEED_COLORS["oracle"],
                    }
                )
    for seed in ("0", "21"):
        base = fixed[data, seed]
        row = base["rows"][task["sample_id"]]
        local = {
            base["gallery_ids"][value]: j
            for j, value in enumerate(row["local_indices"].tolist())
        }
        owned = [
            {"slot": int(j), "subject": subjects[i]}
            for i, j in row["membership"].gt(0).nonzero().tolist()
        ]
        view["predicted_membership"][seed] = owned
        for m in owned:
            view["detection_overlays"].append(
                {
                    "body": view["detections"][m["slot"]]["body"],
                    "label": f"{seed} S{m['subject']}/#{m['slot']}",
                    "color": SEED_COLORS[seed],
                }
            )
        for t in task["targets"]:
            position = local.get(t["image_id"])
            links = []
            if position is not None:
                for member in owned:
                    slot = int(row["assignment"][position, member["slot"]])
                    links.append(
                        {
                            "ref": member["slot"],
                            "subject": member["subject"],
                            "target": slot if slot >= 0 else None,
                        }
                    )
                    if slot >= 0:
                        t["detection_overlays"].append(
                            {
                                "body": t["detections"][slot]["body"],
                                "label": f"{seed} S{member['subject']}/#{slot}",
                                "color": SEED_COLORS[seed],
                            }
                        )
            t["assignments"][seed] = {"available": position is not None, "links": links}
    for x in (view, *task["targets"]):
        del x["identities"]


def cells(tasks):
    for task in tasks:
        for ci, (text, known) in enumerate(
            zip(conditions(task), task["outcomes"], strict=True), 1
        ):
            for target, old in zip(task["targets"], known, strict=True):
                if old is not None:
                    continue
                identity = {
                    "review_id": task["review_id"],
                    "split": task["cohort"],
                    "sample_id": task["sample_id"],
                    "reference": task["reference"]["image_id"],
                    "image": target["image_id"],
                    "selector": task["selector"],
                    "condition": text,
                    "condition_index": ci,
                }
                yield {"cell_id": digest(identity), **identity}


def write_csv(path, rows, keys):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def format_links(links):
    return (
        ", ".join(
            f"S{x['subject']} #{x['ref']} → {('#' + str(x['target'])) if x['target'] is not None else 'NULL'}"
            for x in links
        )
        or "—"
    )


def render(directory, tasks, pending):
    index = {
        (r["review_id"], r["condition_index"], r["image"]): r["cell_id"]
        for r in pending
    }
    sections = []
    esc = html.escape
    for task in tasks:
        figs = []
        for label, view in zip(
            ("Tham chiếu", "Ảnh A", "Ảnh B"),
            (task["reference"], *task["targets"]),
            strict=True,
        ):
            if "assignments" in view:
                notes = [
                    f"Seed {s} · {view['D_eligibility'][s]['evidence']} · {format_links(a['links'])}"
                    for s, a in view["assignments"].items()
                ]
                notes.append(f"Oracle · {format_links(view['oracle_assignment'])}")
            else:
                members = {
                    **view["predicted_membership"],
                    "oracle": view["oracle_membership"],
                }
                notes = [
                    f"{s} · "
                    + (", ".join(f"S{x['subject']} #{x['slot']}" for x in v) or "—")
                    for s, v in members.items()
                ]
            figs.append(
                f'<figure><img src="{esc(view["preview"])}" loading="lazy" alt="{label}"><figcaption>{label} · '
                f"{esc(view['image_id'])}<br>{'<br>'.join(map(esc, notes))}</figcaption></figure>"
            )
        rows = []
        for i, (text, known) in enumerate(
            zip(conditions(task), task["outcomes"], strict=True), 1
        ):
            cols = []
            for target, outcome in zip(task["targets"], known, strict=True):
                if outcome is not None:
                    cols.append(
                        f"<td>{'Positive' if outcome['value'] else 'Negative'} · đã xác minh"
                        f"<details><summary>Nguồn</summary>{esc(outcome['source'])}</details></td>"
                    )
                else:
                    key = index[task["review_id"], i, target["image_id"]]
                    options = '<option value="">Chờ duyệt</option>' + "".join(
                        f"<option>{option}</option>" for option in LABELS
                    )
                    cols.append(
                        f'<td><select aria-label="{esc(task["review_id"])} câu {i} ảnh {esc(target["image_id"])}" data-cell="{key}">{options}</select></td>'
                    )
            rows.append(f'<tr><th scope="row">{esc(text)}</th>{"".join(cols)}</tr>')
        sections.append(
            f"<section><h2>{task['review_id']} · {task['cohort'].upper()} · {esc(task['priority'])}</h2>"
            f'<p>{esc(task["selector"])}</p><div class="images">{"".join(figs)}</div>'
            f"<table><thead><tr><th>Câu điều kiện</th><th>Ảnh A</th><th>Ảnh B</th></tr></thead><tbody>{''.join(rows)}</tbody></table></section>"
        )
    script_data = json.dumps(pending, ensure_ascii=False).replace("<", "\\u003c")
    (directory / "review.html").write_text(
        """<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Duyệt điều kiện Subject</title><style>
body{max-width:1260px;margin:2rem auto;padding:0 1rem;background:#eef2f6;color:#162739;font:16px/1.5 system-ui}
section{background:#fff;padding:1.2rem;border:1px solid #c8d3df;border-radius:.5rem;margin:1rem 0}
h1{line-height:1.08}h2{font-size:1.15rem}.images{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:.8rem}
figure{margin:0}img{width:100%;height:230px;object-fit:contain;object-position:left}figcaption,details{font-size:.83rem;overflow-wrap:anywhere}
table{width:100%;border-collapse:collapse;margin-top:.8rem}th,td{text-align:left;vertical-align:top;border-top:1px solid #dae2e9;padding:.5rem}
input,select,button{font:inherit}button{padding:.35rem .7rem;cursor:pointer}
</style><body><h1>Duyệt điều kiện Subject</h1>
<p>Kiểm tra danh tính và hành động của từng Subject trên từng ảnh. Khung head đến từ annotation và khung body đến từ BPJDet. Xanh lá chỉ seed 0, hồng chỉ seed 21 và vàng chỉ assignment oracle.</p>
<p>Với mục hai ảnh × hai câu, chấm hai ô còn mở độc lập. Chọn Ambiguous hoặc Insufficient visual evidence khi ảnh thiếu thông tin. Chọn Invalid condition khi câu không thể chấm hợp lệ.</p>
<label>Người duyệt <input id="reviewer" autocomplete="name"></label> <button type="button" id="export">Tải CSV quyết định</button>
<a href="review-template.csv">Tải mẫu trống</a> <output id="status"></output>
"""
        + "".join(sections)
        + f'<script id="cells" type="application/json">{script_data}</script>'
        + """
<script>
const cells = JSON.parse(document.getElementById('cells').textContent);
const fields = ['cell_id','review_id','split','sample_id','reference','image','selector','condition','condition_index','label','reviewer','notes'];
const quote = value => '"' + String(value ?? '').replaceAll('"','""') + '"';
document.getElementById('export').onclick = () => {
  const reviewer = document.getElementById('reviewer').value.trim();
  const status = document.getElementById('status');
  if (!reviewer) { status.textContent = 'Điền tên người duyệt.'; return; }
  const answers = new Map([...document.querySelectorAll('select[data-cell]')].map(el => [el.dataset.cell, el.value]));
  const submitted = cells.filter(cell => answers.get(cell.cell_id));
  if (!submitted.length) { status.textContent = 'Chọn ít nhất một ô.'; return; }
  const lines = [fields.join(',')];
  for (const cell of submitted) {
    const row = {...cell, label:answers.get(cell.cell_id), reviewer, notes:''};
    lines.push(fields.map(key => quote(row[key])).join(','));
  }
  const url = URL.createObjectURL(new Blob([lines.join('\\r\\n') + '\\r\\n'], {type:'text/csv;charset=utf-8'}));
  const a = document.createElement('a'); a.href = url; a.download = 'review-decisions.csv'; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  status.textContent = `Đã xuất ${submitted.length} quyết định.`;
};
</script></body></html>""",
        encoding="utf-8",
    )


def validate_submission(directory, submission, destination):
    queued = {
        c["cell_id"]: c for c in cells(list(iter_jsonl(directory / "queue.jsonl")))
    }
    queue_sha = sha256_file(directory / "queue.jsonl")
    source_sha = sha256_file(submission)
    rows, seen = [], set()
    with submission.open(encoding="utf-8-sig", newline="") as handle:
        for record in csv.DictReader(handle):
            key = record["cell_id"]
            allowed = queued.get(key)
            if (
                allowed is None
                or key in seen
                or any(record.get(k) != str(v) for k, v in allowed.items())
            ):
                raise ValueError(f"Stale or duplicate review row {key}")
            seen.add(key)
            label, reviewer = record["label"].strip(), record["reviewer"].strip()
            if not label:
                continue
            if label not in LABELS or not reviewer:
                raise ValueError(f"Invalid label or missing reviewer for {key}")
            rows.append(
                {
                    **allowed,
                    "label": label,
                    "reviewer": reviewer,
                    "notes": record.get("notes", ""),
                    "queue_sha256": queue_sha,
                    "submission_sha256": source_sha,
                }
            )
    if not rows or destination.exists():
        raise ValueError("Review must contain decisions and use a fresh output file")
    write_jsonl(destination, rows)


def main():
    cli = arguments(argparse.ArgumentParser(description=__doc__))
    cli.add_argument("--validate-csv", type=Path)
    args = cli.parse_args()
    directory = args.output / "annotations"
    if args.validate_csv:
        path = args.validate_csv
        validate_submission(
            directory, path, directory / f"reviewed-{sha256_file(path)[:12]}.jsonl"
        )
        return
    torch.set_num_threads(2)
    archive = Archive(args)
    cohorts = ("train", "dev")
    all_rows = {
        name: load_cohort(archive.pilot, archive.extra, name) for name in cohorts
    }
    tables = {
        name: (data, {r["sample_id"]: r for r in rows})
        for name, (data, rows, _) in all_rows.items()
    }
    prior_queue = archive.bound / "annotations/queue.jsonl"
    old = list(iter_jsonl(prior_queue))
    fixed = {
        (name, s): archive.fixed("D", name, int(s))[0]
        for s in ("0", "21")
        for name in cohorts
    }
    tasks, policy = selected_tasks(archive, old, tables)
    thumbs = directory / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        name = task["cohort"]
        data, table = tables[name]
        for t in (task["reference"], *task["targets"]):
            im = t["image_id"]
            t["identities"] = align_identities(
                archive.det.load_geometry(archive.det.by_id[im]),
                data.gt_head_boxes_by_image.get(im, []),
            )
        geometry(task, archive, fixed, table)
        for view in (task["reference"], *task["targets"]):
            preview = digest([task["review_id"], view["image_id"]])[:16] + ".jpg"
            thumbnail(args.root / "dataset/data/raw/images", thumbs / preview, view)
            view["preview"] = f"thumbs/{preview}"
    pending = list(cells(tasks))
    keys = [*pending[0], "label", "reviewer", "notes"]
    write_jsonl(directory / "queue.jsonl", tasks)
    write_csv(directory / "review-template.csv", pending, keys)
    render(directory, tasks, pending)
    write_json(
        directory / "manifest.json",
        {
            "tasks": len(tasks),
            "pending_cells": len(pending),
            "pending_by_split": dict(Counter(r["split"] for r in pending)),
            "selection": policy,
            "archive_queue_sha256": sha256_file(prior_queue),
            "queue_sha256": sha256_file(directory / "queue.jsonl"),
            "allowed_labels": LABELS,
            "policy": "Only reviewed Positive/Negative cells are eligible after audit; ambiguous, invalid and insufficient evidence remain outside training. No cross-cell inference.",
        },
    )


if __name__ == "__main__":
    main()
