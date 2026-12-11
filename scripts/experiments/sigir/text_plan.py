"""Anonymized sentences of every canonical TRAIN and VAL query for the text tower.

Two-Subject sentences keep the mention spans of each Subject (binding masks for
Subject views). Single-Subject sentences use the locked Single prompt; TRAIN
takes singular or plural from the annotated identity count, VAL prompts are read
from the frozen membership at inference and are covered by both forms here.
Writes runs/rcr-sigir-20261208/plan/texts.json: items {text, spans}.
"""

import json

from rcr.common.data import inference_sample, split_samples
from scripts.experiments.context_general.build_plan import anonymize
from scripts.experiments.context_general.build_plan_all import single_text
from scripts.experiments.sigir.base import OUT, val_data


def main():
    data = val_data()
    items, stats = {}, {"pair": 0, "single": 0, "skipped": 0}
    for split in ("train", "val"):
        for sample in split_samples(data, split):
            public = inference_sample(sample)
            if len(public["subjects"]) == 2:
                plan = anonymize(public)
                if plan is None:
                    stats["skipped"] += 1
                    continue
                items.setdefault(plan["text"], plan["spans"])
                stats["pair"] += 1
            elif len(public["subjects"]) == 1:
                found = False
                for plural in (False, True):
                    text = single_text(public, plural)
                    if text:
                        items.setdefault(text, [])
                        found = True
                stats["single" if found else "skipped"] += 1
            else:
                stats["skipped"] += 1
    rows = [{"key": k, "text": t, "spans": s} for k, (t, s) in enumerate(items.items())]
    (OUT / "plan").mkdir(exist_ok=True)
    (OUT / "plan/texts.json").write_text(json.dumps(rows))
    pairs = sum(bool(r["spans"]) for r in rows)
    print(json.dumps(stats), "unique texts", len(rows), "with Subject spans", pairs)


if __name__ == "__main__":
    main()
