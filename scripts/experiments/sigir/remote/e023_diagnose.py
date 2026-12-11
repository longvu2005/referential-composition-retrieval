"""E023: where do DUAL and RELATIONAL lose? Label diagnostics on the TRAIN-pg3 bank (version 3).

Labels are used only to *measure*; nothing here feeds a scorer.

1. Ceiling      Full Positives inside the Top-500 (what any reranker can reach).
2. Loss split   Top-500 AP of a ranking, and the AP regained if one class of negatives
                were pushed below every positive: C = right people / wrong condition,
                P = some but not all referenced people, N = none of them.
3. Grounding    reference people chosen for each Subject against the annotated people
                (exact / role-swapped / wrong / missing).
4. Binding      in the candidates, does the image person most similar in identity to a
                reference person carry that person's annotated identity? collisions
                (two Subjects pick the same image person), injective assignment.
5. Evidence     within-query AUC of Full Positive against C (right people, wrong
                condition) for raw evidence read under oracle / predicted / unbound /
                swapped binding, plus the image-level scores and the best fitted arm.
                For RELATIONAL, the left/right relation of the two bound people (text
                keyword used here only as a diagnostic label).

Usage: python e023_diagnose.py <out.json> [arm npz with held_scores ...]
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import e017_lab as L  # noqa: E402

from rcr.common.data import load_rcr_data, split_samples  # noqa: E402
from rcr.proposed.supervision import align_identities  # noqa: E402

FINAL = "/workspace/runs/rcr-acrr-20261207/inputs/dataset/data/final"
DEV = L.DEV


def detection_labels(common, data, images):
    """Annotated identity of every detection row of the given gallery images (None if unknown)."""
    offsets = common["offsets"].long()
    labels = {}
    for index in images:
        a, b = int(offsets[index]), int(offsets[index + 1])
        if b <= a:
            continue
        item = {
            "boxes_pixel": common["boxes"][a:b].double(),
            "head_boxes_pixel": common["head_boxes"][a:b].double(),
            "head_valid": common["head_valid"][a:b].bool(),
        }
        heads = data.gt_head_boxes_by_image.get(common["image_ids"][index], [])
        for k, label in enumerate(align_identities(item, heads, settings={"head_iou": 0.5})):
            labels[a + k] = label
    return labels


def ap(order_hit):
    hit = order_hit.astype(float)
    if hit.sum() == 0:
        return np.nan
    rank = np.arange(1, len(hit) + 1)
    return float((np.cumsum(hit) / rank * hit).sum() / hit.sum())


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return np.nan
    d = pos[:, None] - neg[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


SIDE = re.compile(r"subject (1|2)\b[^.;]*?\b(left|right) of subject (1|2)\b")


def side_label(text):
    """+1 if Subject 1 should be left of Subject 2, -1 if right, 0 if not stated (diagnostic)."""
    m = SIDE.search(text.lower())
    if not m or m.group(1) == m.group(3):
        return 0
    sign = 1 if m.group(2) == "left" else -1
    return sign if m.group(1) == "1" else -sign


def main():
    out_path = Path(sys.argv[1])
    arm_files = sys.argv[2:]
    bank = L.Bank(("train",))
    cases, albums = L.attach_labels(bank)
    data = load_rcr_data(FINAL)
    labels_by_id = {s["sample_id"]: s for s in split_samples(data, "train")}
    common = torch.load(str(L.BANK / "common.pt"), map_location="cpu")
    image_ids = common["image_ids"]
    holder = {}  # image index -> set of annotated identities
    position = {im: k for k, im in enumerate(image_ids)}
    for image, k in position.items():
        holder[k] = {str(b["identity_id"]) for b in data.gt_head_boxes_by_image.get(image, [])}
    held = {Path(f).stem: np.load(f)["held_scores"].astype(np.float32) for f in arm_files}
    bank.use({"sim", "native", "cos"})
    cx = bank.geometry[:, 0].cpu().numpy()
    result = {"ceiling": {}, "loss_split": {}, "grounding": {}, "binding": {}, "evidence": {}}
    per_query = []  # dicts, one per (seed, query)
    for s, run in enumerate(bank.runs["train"]):
        sample_ids = run["sample_ids"]
        cand = run["cand"].cpu().numpy()
        picked = run["picked"].cpu().numpy()
        good = run["good"].cpu().numpy()
        refs = run["refs"].cpu().numpy()
        full = run["full"].cpu().numpy()
        same = run["same"].cpu().numpy()
        total = run["total"].cpu().numpy()
        base = run["base"].cpu().numpy()
        caption = run["image"][..., 1].cpu().numpy()
        sentence = run["scene"][0].cpu().numpy()
        # every detection row we need a label for: reference images and candidates
        rows_needed = set(np.unique(cand).tolist())
        firsts = refs[:, 0]
        ref_image = np.searchsorted(common["offsets"].numpy(), np.clip(firsts, 0, None), side="right") - 1
        rows_needed |= set(ref_image[firsts >= 0].tolist())
        det = detection_labels(common, data, sorted(rows_needed))
        print("seed", s, "labelled detections", len(det), flush=True)
        ref_subject = None
        raw = torch.load(str(L.BANK / f"bank-{L.SEEDS[s]}.pt"), map_location="cpu")["train"]
        ref_subject = raw["ref_subject"].numpy()
        del raw
        Q = len(sample_ids)
        for q in range(Q):
            sample = labels_by_id[sample_ids[q]]
            case = cases[q]
            subjects = [set(map(str, sub["identity_ids"])) for sub in sample["subjects"]]
            required = set().union(*subjects)
            row = {"seed": s, "q": q, "case": case, "album": albums[q]}
            row["ceiling"] = float(full[q].sum() / max(total[q], 1))
            present = np.array([len(holder[c] & required) for c in cand[q]])
            kind = np.where(full[q], "F", np.where(same[q], "C", np.where(present > 0, "P", "N")))
            row["F_not_same"] = int((full[q] & ~same[q]).sum())
            rankings = {"S_D": base[q]}
            for name, h in held.items():
                rankings[name] = h[s, q]
            if full[q].any():
                for name, sc in rankings.items():
                    order = np.argsort(-sc, kind="stable")
                    k = kind[order]
                    a = ap(k == "F")
                    row[f"ap/{name}"] = a
                    for t in ("C", "P", "N"):
                        keep = k != t
                        row[f"gain/{name}/{t}"] = ap(k[keep] == "F") - a
            # grounding of the reference people
            kept = refs[q][refs[q] >= 0]
            subj = ref_subject[q][: len(kept)]
            ref_lab = [det.get(int(r)) for r in kept]
            g = []
            for k_s, ids in enumerate(subjects):
                mine = {ref_lab[i] for i in range(len(kept)) if subj[i] == k_s}
                other = subjects[1 - k_s] if len(subjects) == 2 else set()
                if not mine:
                    g.append("missing")
                elif mine == ids:
                    g.append("exact")
                elif mine & other and not (mine & ids):
                    g.append("swapped")
                elif mine >= ids:
                    g.append("superset")
                elif mine & ids:
                    g.append("partial")
                else:
                    g.append("wrong")
            row["grounding"] = g
            # binding in the candidates
            sim = run["sim"][q].float().cpu().numpy()  # (m, R, P)
            nb = run["native"][0, q].float().cpu().numpy()
            cosb = run["cos"][0, q].float().cpu().numpy()  # (m, R, P) Subject view vs body
            cosh = run["cos"][1, q].float().cpu().numpy()
            R = len(kept)
            ev = {"F": [], "C": []}
            side = side_label(sample["final_change"]) if len(subjects) == 2 else 0
            bind_stats = {"F": [0, 0, 0, 0], "C": [0, 0, 0, 0], "W": [0, 0, 0, 0]}
            top_wrong = np.argsort(-rankings[list(rankings)[-1]], kind="stable")
            top_wrong = [m for m in top_wrong[:20] if kind[m] in ("P", "N")][:5]
            for m in range(len(cand[q])):
                t = kind[m]
                tag = t if t in ("F", "C") else ("W" if m in top_wrong else None)
                if tag is None or R == 0:
                    continue
                ok = good[q, m]
                det_lab = [det.get(int(picked[q, m, p])) if ok[p] else None for p in range(len(ok))]
                masked = np.where(ok[None, :], sim[m, :R], -9)
                arg = masked.argmax(1)
                # binding accuracy for reference people whose grounding label is a required identity
                correct = total_known = 0
                for r in range(R):
                    if ref_lab[r] in required:
                        total_known += 1
                        correct += int(det_lab[arg[r]] == ref_lab[r])
                coll = 0
                if len(subjects) == 2:
                    a0 = {arg[r] for r in range(R) if subj[r] == 0}
                    a1 = {arg[r] for r in range(R) if subj[r] == 1}
                    coll = int(bool(a0 & a1))
                st = bind_stats[tag]
                st[0] += 1
                st[1] += correct
                st[2] += total_known
                st[3] += coll
                if tag not in ("F", "C") or len(subjects) != 2 or g != ["exact", "exact"]:
                    if tag in ("F", "C") and len(subjects) == 1 and g == ["exact"]:
                        pass
                    else:
                        continue
                # evidence under oracle binding: the image person carrying each Subject's identity
                feats = {}
                o_slot = []
                for r in range(R):
                    hits = [p for p in range(len(ok)) if det_lab[p] == ref_lab[r]]
                    o_slot.append(hits[0] if len(hits) == 1 else -1)
                if min(o_slot) < 0:
                    feats["oracle_missing"] = 1.0
                else:
                    feats["cond_oracle"] = float(sum(cosb[m, r, o_slot[r]] + cosh[m, r, o_slot[r]] for r in range(R)))
                    feats["cond_oracle_body"] = float(sum(cosb[m, r, o_slot[r]] for r in range(R)))
                    feats["native_oracle"] = float(sum(nb[m, r, o_slot[r]] for r in range(R)))
                    if len(subjects) == 2 and R == 2 and subj[0] != subj[1]:
                        feats["cond_swapped"] = float(sum(cosb[m, r, o_slot[1 - r]] + cosh[m, r, o_slot[1 - r]] for r in range(R)))
                        if side:
                            p0 = picked[q, m, o_slot[int(np.where(subj == 0)[0][0])]]
                            p1 = picked[q, m, o_slot[int(np.where(subj == 1)[0][0])]]
                            feats["side_agree"] = float(np.sign(cx[p1] - cx[p0]) == side)
                feats["cond_pred"] = float(sum(cosb[m, r, arg[r]] + cosh[m, r, arg[r]] for r in range(R)))
                feats["cond_unbound"] = float(sum(np.where(ok, cosb[m, r] + cosh[m, r], -9).max() for r in range(R)))
                feats["caption_z"] = float(caption[q, m])
                feats["sentence_global"] = float(sentence[q, m])
                feats["S_D"] = float(base[q, m])
                for name in held:
                    feats[name] = float(held[name][s, q, m])
                ev[tag].append(feats)
            row["bind"] = bind_stats
            row["side"] = side
            if ev["F"] and ev["C"]:
                keys = set().union(*[f.keys() for f in ev["F"] + ev["C"]]) - {"oracle_missing"}
                row["auc"] = {
                    k: auc([f.get(k, np.nan) for f in ev["F"]], [f.get(k, np.nan) for f in ev["C"]])
                    for k in keys
                }
                row["oracle_missing_F"] = float(np.mean([f.get("oracle_missing", 0) for f in ev["F"]]))
                row["oracle_missing_C"] = float(np.mean([f.get("oracle_missing", 0) for f in ev["C"]]))
            per_query.append(row)
        print("seed", s, "done", flush=True)
    # aggregate (mean over seeds and queries)
    for case in L.CASES + ("ALL",):
        rows = [r for r in per_query if case == "ALL" or r["case"] == case]
        result["ceiling"][case] = round(100 * np.mean([r["ceiling"] for r in rows]), 2)
        split = {}
        for key in sorted({k for r in rows for k in r if k.startswith(("ap/", "gain/"))}):
            split[key] = round(100 * float(np.nanmean([r.get(key, np.nan) for r in rows])), 2)
        result["loss_split"][case] = split
        counts = {}
        for r in rows:
            label = "+".join(r["grounding"])
            counts[label] = counts.get(label, 0) + 1
        result["grounding"][case] = {k: round(100 * v / len(rows), 1) for k, v in sorted(counts.items(), key=lambda x: -x[1])[:8]}
        bind = {}
        for tag in ("F", "C", "W"):
            tot = np.sum([r["bind"][tag] for r in rows if "bind" in r], 0)
            if tot[0]:
                bind[tag] = {
                    "candidates": int(tot[0]),
                    "argmax_identity_correct": round(100 * tot[1] / max(tot[2], 1), 1),
                    "collision": round(100 * tot[3] / tot[0], 1),
                }
        result["binding"][case] = bind
        with_auc = [r for r in rows if "auc" in r]
        if with_auc:
            keys = sorted({k for r in with_auc for k in r["auc"]})
            result["evidence"][case] = {
                "queries": len(with_auc),
                "oracle_missing_F": round(100 * np.mean([r["oracle_missing_F"] for r in with_auc]), 1),
                "oracle_missing_C": round(100 * np.mean([r["oracle_missing_C"] for r in with_auc]), 1),
                **{k: round(float(np.nanmean([r["auc"].get(k, np.nan) for r in with_auc])), 3) for k in keys},
            }
            sided = [r for r in with_auc if r["side"] and "side_agree" in r["auc"]]
            result["evidence"][case]["side_queries"] = len(sided)
    out_path.write_text(json.dumps(result, indent=1))
    np.save(out_path.with_suffix(".rows.npy"), np.array(per_query, dtype=object), allow_pickle=True)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
