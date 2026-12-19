"""WhoWeave retrieval with reference grounding and direct APSI reranking."""

SCORER_ARCHITECTURE = "whoweave-fitted-position-mean-role-text-apsi"
PUBLIC_TEXT_POLICY = "whoweave-shared-anonymized-v2"
IMAGE_FEATURE_NAMES = ("z_caption", "log1p(n)")


def bank_schema():
    """Only candidate banks carry this version. Geometry and patch caches are shared."""
    return {
        "text_policy": PUBLIC_TEXT_POLICY,
        "format": "whoweave-candidate-bank-2",
        "image_feature_names": list(IMAGE_FEATURE_NAMES),
        "image_feature_dim": len(IMAGE_FEATURE_NAMES),
    }


def scorer_schema(cfg):
    """The image statistics are sample moments across all TRAIN shortlist rows."""
    person = 2 * cfg["rerank"]["model"]["person_evidence_dim"]
    baseline = cfg["ablation"] == "image-level-fusion"
    if baseline:
        person = 0
    extra = int(baseline)
    return {
        "architecture": SCORER_ARCHITECTURE,
        "condition": {
            **sentence_schema(cfg),
            "subject_views": "sentence-plus-half-role-difference",
            "reader": cfg["role_reader"],
            "views": "TRAIN-own-fold;non-TRAIN-mean-five-folds;reencode-same",
        },
        "initialization": "paired-rho3-image-only-v1"
        if baseline
        else "paired-phi-text-apsi-rho18-reader-v2",
        **({"baseline_features": ["z_id", *IMAGE_FEATURE_NAMES]} if baseline else {}),
        "bank": bank_schema(),
        "normalization": {
            "split": "train",
            "width": len(IMAGE_FEATURE_NAMES),
            "correction": 1,
        },
        "z_person_dim": person,
        "rho_input_dim": person + len(IMAGE_FEATURE_NAMES) + extra,
        "score": "rho([z_person; normalize_TRAIN(d)]) + pair@w + beta*mean_c(R_c)"
        if cfg["ablation"] is None
        else "rho(ablation_inputs)",
    }


def sentence_schema(cfg):
    from rcr.whoweave.features.public_text import CONDITION_WRAPPER

    return {
        "text_policy": PUBLIC_TEXT_POLICY,
        "wrapper": CONDITION_WRAPPER,
        "format": "whoweave-shared-sentence-1",
        "encoder": cfg["text_encoder"],
        "length": cfg["evidence"]["condition_sentences"]["token_length"],
        "preprocessing": "eos-zero-pad-v1",
        "readout": "unmasked-last-position-head-l2-fp16",
    }
