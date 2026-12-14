"""Public TEST feature extension in separate roots, after the required pipeline lock."""

from copy import deepcopy
from pathlib import Path

from rcr.common.io import sha256_file, write_json
from rcr.common.protocol import require_test_access


class InferenceConfig(dict):
    """Internal runtime view; scientific settings and fitted paths stay locked."""

    def __init__(self, cfg):
        super().__init__(deepcopy(cfg))
        self.locked_config = getattr(cfg, "locked_config", cfg)


def test_input_config(cfg):
    """Reuse complete signed source caches, or resolve the separate TEST cache."""
    if isinstance(cfg, InferenceConfig):
        return cfg
    from rcr.common.data import load_rcr_inputs, split_image_ids
    from rcr.common.detection import DetectionCache

    require_test_access(cfg)
    public = load_rcr_inputs(cfg["data"]["final_dir"], splits=("test",), cfg=cfg)
    source = DetectionCache(cfg["data"]["detection_cache"])
    wanted = set(split_image_ids(public, "test"))
    reuse = False
    if wanted <= set(source.image_ids):
        from rcr.whoweave.features.store import GalleryCache, gallery_cache_options

        cache = GalleryCache(**gallery_cache_options(cfg))
        gallery = [cache.by_id[i] for i in wanted]
        references = [cache.by_id[s["query_image_id"]] for s in public.samples]
        try:
            cache.require(gallery, references)
            cache.scene.require(
                __import__("torch").tensor(references, dtype=__import__("torch").long),
                roi=True,
            )
        except ValueError:
            pass
        else:
            reuse = True
    view = InferenceConfig(cfg)
    view.public_sources_reused = reuse
    root = Path(cfg["pipeline"]["output_root"]) / "public-test-features"
    from rcr.common.official import manifest_path

    if manifest_path(cfg).name.startswith("main-manifest-seed-"):
        root = (
            Path(cfg["pipeline"]["output_root"])
            / f"seed-{cfg['pipeline']['seed']}"
            / "public-test-features"
        )
    if not reuse:
        view["runtime"]["shared_features_read_only"] = False
        for key, name in (
            ("detection_cache", "detections"),
            ("crop_cache", "crops"),
            ("image_feature_cache", "images"),
            ("pooled_text_cache", "text"),
        ):
            view["data"][key] = str(root / name)
        view["cache"]["splits"] = ["test"]
        view["cache"]["crop_sources"] = []
    view["evidence"]["image_vectors_path"] = str(
        Path(view["data"]["image_feature_cache"]) / "index.pt"
    )
    view["evidence"]["candidate_bank_dir"] = str(
        Path(cfg["evidence"]["candidate_bank_dir"]) / "test"
    )
    view["evidence"]["crop_vectors_path"] = str(
        Path(view["data"]["crop_cache"]) / "index.pt"
    )
    for key in (
        "scene_tokens_path",
        "detection_patch_boxes_path",
        "condition_sentences_path",
        "condition_sentence_index_path",
    ):
        path = Path(cfg["evidence"][key])
        view["evidence"][key] = str(path.with_name(path.stem + "-test" + path.suffix))
    return view


def extend_test_features(cfg):
    """Extract public pixels/text only, using locked frozen pretrained models."""
    require_test_access(cfg)
    view = test_input_config(cfg)
    if view.public_sources_reused:
        return {"reused": True}
    from rcr.common.official import manifest_path
    from rcr.whoweave.features.build import build_feature_caches

    build_feature_caches(view)
    root = Path(view["data"]["detection_cache"]).parent
    record = {
        "parent_manifest_sha256": sha256_file(manifest_path(cfg)),
        "split": "test",
        "fit": False,
        "files": {
            str(p.relative_to(root)): sha256_file(p)
            for p in sorted(root.rglob("*.pt"))
            if not p.name.startswith("._")
        },
    }
    path = root / "extension.json"
    if path.exists():
        verify_test_features(view)
    else:
        write_json(path, record)
    return record


def verify_test_features(cfg):
    """Check the extension recursively without ever decoding evaluator labels."""
    import json

    from rcr.common.official import manifest_path

    if not isinstance(cfg, InferenceConfig) or cfg.public_sources_reused:
        return
    root = Path(cfg["data"]["detection_cache"]).parent
    path = root / "extension.json"
    if not path.exists():
        raise ValueError(
            "missing locked public TEST features; run extend-test-features"
        )
    record = json.loads(path.read_text())
    if (
        record.get("parent_manifest_sha256")
        != sha256_file(manifest_path(cfg.locked_config))
        or record.get("split") != "test"
        or record.get("fit") is not False
    ):
        raise ValueError("public TEST extension parent/split differs")
    actual = {
        str(p.relative_to(root))
        for p in root.rglob("*.pt")
        if not p.name.startswith("._")
    }
    required = {
        f"{name}/index.pt" for name in ("detections", "crops", "images", "text")
    }
    if not required <= set(record["files"]) or actual != set(record["files"]):
        raise ValueError("public TEST extension file inventory differs")
    for name, digest in record["files"].items():
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or sha256_file(root / name) != digest
        ):
            raise ValueError("public TEST extension SHA differs")
