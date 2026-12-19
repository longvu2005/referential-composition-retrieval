"""Immutable all-seed/all-method TEST authorization, using metadata and hashes."""

import json
from copy import deepcopy
from pathlib import Path

from rcr.common.io import sha256_file, write_json
from rcr.common.protocol import (
    pipeline_lock,
    pipeline_seeds,
    require_training,
    seed_config,
)
from rcr.common.provenance import extension_digest, fit_extension, source_digest

FORMAT = "whoweave-official-sigir-3"
OUTPUT_NAMESPACES = ("historical", "exploratory", "oracle", "reproduction", "official")


MATRIX = Path(__file__).resolve().parents[3] / "configs/sigir_matrix.json"


def study():
    return json.loads(MATRIX.read_text())


def official_methods():
    from rcr.whoweave import PUBLIC_TEXT_POLICY
    from rcr.whoweave.ablation import TRAINED_METHODS
    from rcr.whoweave.grounding.ablation import GROUNDING_ABLATIONS

    plan = study()
    methods = list(plan["retrieval"])
    entries = list(plan["retrieval"].values())
    codes = {code for _, code, _ in entries}
    if (
        methods[0] != "main"
        or not set(methods[1:]) <= TRAINED_METHODS.keys()
        or len(codes) != len(entries)
        or any(
            table not in ("main", "appendix") or not label
            for table, _, label in entries
        )
        or not plan["interaction"].keys() <= codes
        or plan["seeds"] != [0, 7, 21]
        or list(plan["grounding_only"]) != list(GROUNDING_ABLATIONS)
        or plan["text_policy"] != PUBLIC_TEXT_POLICY
        or sha256_file(MATRIX)
        != "6441040d5c69f17fc17cd6a8cb593fbcef88977aaabc37db1062143bd0eb0237"
    ):
        raise ValueError("official SIGIR registration differs")
    return methods


def campaign_inputs(cfg, *, validate=True):
    """Verify the completed campaign without opening TEST inputs or predictions."""
    from rcr.common.campaign import campaign_path, main_manifest_path, verify_seed
    from rcr.common.provenance import config_digest
    from rcr.whoweave.rerank.results import comparison_config, fit_seed_directory

    extension_digest()
    validate_official_roots(cfg)
    validate_official_schedule(cfg)
    if pipeline_seeds(cfg) != study()["seeds"]:
        raise ValueError("the main campaign requires all registered seeds")
    if cfg["rerank"]["evaluate"]["checkpoints"]:
        raise ValueError("official evaluation requires the selected checkpoints")
    results = Path(cfg["pipeline"]["results_root"])
    files = {}

    def bind(path, expected=None):
        digest = sha256_file(path)
        if expected is not None and digest != expected:
            raise ValueError(f"main campaign file SHA differs: {path}")
        files[str(path)] = digest

    bind(campaign_path(cfg))
    for seed in pipeline_seeds(cfg):
        run = method_config(cfg, seed, "main")
        path = main_manifest_path(run)
        bind(path)
        saved = verify_seed(run) if validate else json.loads(path.read_text())
        ground = Path(run["grounding"]["predictions_path"]).parent
        root = ground.parent
        bind(root / "pipeline-lock.json")
        membership = saved["lock"]["artifacts"][
            str(ground / "reference-memberships.pt")
        ]
        for prefix in ("", "test-"):
            for suffix in ("vectors", "token-states"):
                bind(ground / f"{prefix}description-{suffix}.pt")
        output = Path(run["rerank"]["output_dir"])
        checkpoint = output / f"seed-{seed}.pt"
        for split in ("val", "test"):
            dest = fit_seed_directory(results, None, split, seed)
            manifest = dest / "manifest.json"
            bind(
                manifest, saved["val_files"][str(manifest)] if split == "val" else None
            )
            record = json.loads(manifest.read_text())
            hashes = {
                **record["dataset_files_sha256"],
                "samples.jsonl": record["data_snapshot"]["sha256"],
            }
            if not saved["dataset_files"].items() <= hashes.items():
                raise ValueError("main evaluation dataset differs from its seed lock")
            if any(
                record.get(key) != value
                for key, value in {
                    "format": "whoweave-evaluation-5",
                    "fit_seed": seed,
                    "pipeline_seed": seed,
                    "split": split,
                    "ablation": None,
                    "source_digest": source_digest(),
                    "comparison_config_digest": config_digest(comparison_config(run)),
                    "reranker_checkpoint_sha256": saved["lock"]["artifacts"][
                        str(checkpoint)
                    ],
                    "membership_sha256": membership,
                    "coarse_checkpoint_sha256": {
                        str(seed): saved["lock"]["artifacts"][
                            run["coarse"]["checkpoint"]
                        ]
                    },
                    "expected_fit_seeds": pipeline_seeds(cfg),
                    "test_gate": {
                        "allow_test": True,
                        "driver": "scripts/whoweave.bash",
                        "stage": "test",
                    }
                    if split == "test"
                    else None,
                }.items()
            ):
                raise ValueError("incomplete or incompatible main campaign bundle")
            for name in ("metrics.json", "per-query.npz"):
                bind(dest / name, record["artifacts"][name])
        # TEST banks are independent of the TRAIN/VAL evidence-state record.
        bank = Path(run["evidence"]["candidate_bank_dir"])
        state = bank / "evidence-state.json"
        bind(state)
        evidence = json.loads(state.read_text())
        expected = {
            bank / "test/gallery-geometry.pt",
            bank / f"test/candidate-bank-seed-{seed}-test.pt",
        }
        for key in (
            "scene_tokens_path",
            "condition_sentences_path",
            "condition_sentence_index_path",
            "detection_patch_boxes_path",
        ):
            p = Path(run["evidence"][key])
            expected.add(p.with_name(p.stem + "-test" + p.suffix))
        if any(
            evidence["completed"].get(part) != ["test"]
            for part in ("candidate-bank", "condition-sentences", "scene-tokens")
        ):
            raise ValueError("incomplete main TEST evidence")
        public = root / "public-test-features"
        for p in expected | {ground / "reference-memberships-test.pt"}:
            sidecar = p.with_name(p.name + ".provenance.json")
            bind(sidecar)
            meta = json.loads(sidecar.read_text())
            if (
                meta["source_digest"] != source_digest()
                or meta["membership_sha256"] != membership
                or meta["resolved_config"]["pipeline"]["seed"] != seed
                or meta["test_gate"] != record["test_gate"]
            ):
                raise ValueError("main TEST evidence provenance differs")
            bind(p, meta["artifact_sha256"])
            if p in expected:
                if evidence["files"][str(p)] != files[str(p)] or meta["splits"] != [
                    "test"
                ]:
                    raise ValueError("main TEST evidence state SHA or split differs")
                detection = Path(meta["resolved_config"]["data"]["detection_cache"])
                if detection != Path(run["data"]["detection_cache"]) and (
                    detection != public / "detections" or not public.is_dir()
                ):
                    raise ValueError("missing seed-local public TEST features")
        if public.exists():
            extension = public / "extension.json"
            bind(extension)
            record = json.loads(extension.read_text())
            inventory = {
                str(p.relative_to(public))
                for p in public.rglob("*.pt")
                if not p.name.startswith("._")
            }
            if (
                record["parent_manifest_sha256"] != files[str(path)]
                or record["split"] != "test"
                or record["fit"] is not False
                or not {
                    f"{part}/index.pt"
                    for part in ("detections", "crops", "images", "text")
                }
                <= inventory
                or inventory != record["files"].keys()
            ):
                raise ValueError("public TEST feature parent or inventory differs")
            for name, digest in record["files"].items():
                bind(public / name, digest)
    return files


def paper_inputs(cfg, *, validate):
    """Bind VAL per-query bundles, oracle and all standalone grounders."""
    from rcr.whoweave.grounding.paper import ARMS, folder, ground_files
    from rcr.whoweave.rerank.results import fit_seed_directory

    results = Path(cfg["pipeline"]["results_root"])
    paths = [MATRIX, MATRIX.parents[1] / study()["exposure_history"]]
    extension = extension_digest()
    campaign = campaign_inputs(cfg, validate=validate)

    def bundle(directory, checkpoint, seed, method, *, ground=False):
        manifest = directory / "manifest.json"
        record = json.loads(manifest.read_text())
        if (
            record["source_digest"] != source_digest()
            or (ground or method is not None)
            and record.get("extension_digest") != extension
            or record["fit_seed"] != seed
            or record["split"] != "val"
            or record["arm" if ground else "ablation"] != method
            or record["checkpoint" if ground else "reranker_checkpoint_sha256"]
            != sha256_file(checkpoint)
        ):
            raise ValueError("official VAL bundle has different provenance")
        paths.append(manifest)
        for name in ("metrics.json", "per-query.npz"):
            path = directory / name
            if sha256_file(path) != record["artifacts"][name]:
                raise ValueError("official VAL bundle SHA mismatch")
            paths.append(path)

    for seed in pipeline_seeds(cfg):
        bound = method_config(cfg, seed, "main")
        for method in official_methods():
            run = method_config(cfg, seed, method)
            output = Path(run["rerank"]["output_dir"])
            bundle(
                fit_seed_directory(results, run["ablation"], "val", seed),
                output / f"seed-{seed}.pt",
                seed,
                run["ablation"],
            )
            if method != "main":
                paths.append(
                    fit_extension(output) if validate else output / "extension.json"
                )
            if method not in study()["diagnostics"]["exclude"]:
                from rcr.whoweave.diagnostics import (
                    diagnostic_directory,
                    verify_diagnostic,
                )

                dest = (
                    verify_diagnostic(run, "val")
                    if validate
                    else diagnostic_directory(run, "val")
                )
                bundle(dest, output / f"seed-{seed}.pt", seed, run["ablation"])
                if (
                    json.loads((dest / "manifest.json").read_text()).get(
                        "extension_digest"
                    )
                    != extension
                ):
                    raise ValueError("VAL diagnostic extension differs")
        for arm in (None, *ARMS):
            if arm:
                paths.append(
                    fit_extension(folder(bound, arm))
                    if validate
                    else folder(bound, arm) / "extension.json"
                )
            paths.extend(ground_files(bound, arm, validate=validate))
            bundle(
                results / "grounding" / (arm or "main") / "val" / f"seed-{seed}",
                folder(bound, arm) / "reference-grounder.pt",
                seed,
                arm,
                ground=True,
            )
    return {**campaign, **{str(p): sha256_file(p) for p in paths}}


def method_config(cfg, seed, method):
    bound = deepcopy(cfg)
    bound["ablation"] = None if method == "main" else method
    bound["evidence"]["allow_test"] = False
    bound["rerank"]["evaluate"]["allow_test"] = False
    bound["rerank"]["evaluate"]["split"] = "val"
    bound["split"] = "val"
    return seed_config(bound, seed)


def manifest_path(cfg):
    from rcr.common.campaign import main_manifest_path

    # test_input_config and verify_test_features must resolve the parent of
    # the existing seed-local TEST extension even for a matrix-authorized arm.
    if cfg["pipeline"]["seed"] is not None:
        path = main_manifest_path(cfg)
        if path.exists():
            return path
    return matrix_path(cfg)


def matrix_path(cfg):
    return Path(cfg["pipeline"]["output_root"]) / "official-manifest.json"


def dataset_hashes(cfg):
    """Hash opaque source bytes. This deliberately does not decode annotations."""
    root = Path(cfg["data"]["final_dir"])
    names = [
        "manifest.json",
        "samples.jsonl",
        "images.jsonl",
        "gallery.jsonl",
        "head_boxes.jsonl",
    ]
    names += [f"splits/{s}.txt" for s in ("train", "val", "test")]
    return {name: sha256_file(root / name) for name in names}


def locked_runtime_config(cfg):
    """Runtime controls and the authorization scope used by require_test_access."""
    from rcr.common.config import runtime_config

    runtime = runtime_config(cfg)
    # Main and arms share a feature parent and comparison_config. Distinguish
    # their access-scope cache keys so a seed check cannot authorize an arm.
    if cfg["ablation"] is not None:
        runtime["authorization"] = "matrix"
    runtime["pipeline"]["seed"] = None
    runtime.pop("split", None)
    runtime.get("evidence", {}).pop("splits", None)
    runtime.get("evidence", {}).pop("allow_test", None)
    runtime.get("rerank", {}).pop("evaluate", None)
    return runtime


def locked_runtime(cfg):
    """Bind environment and configured stage runtimes, not transient torch state."""
    from rcr.common.runtime import numerical_runtime, resolve_device

    runtime = locked_runtime_config({**cfg, "ablation": None})
    numerical = numerical_runtime(resolve_device(cfg))
    # Thread/determinism state changes between the declared grounding/evidence
    # stages. Actual stage runtimes are hashed inside their checkpoints; compare
    # the environment here, not a transient process state at CLI startup.
    for key in ("cpu_threads", "deterministic_algorithms", "cublas_workspace_config"):
        numerical.pop(key, None)
    return {"config": runtime, "numerical": numerical}


def validate_official_roots(cfg):
    roots = [
        Path(cfg["pipeline"][key]).resolve() for key in ("output_root", "results_root")
    ]
    if any("grounding-ablations" in root.parts for root in roots):
        raise ValueError("grounding ablations are separate TRAIN/VAL experiments")
    if any(
        [part for part in root.parts if part in OUTPUT_NAMESPACES] != ["official"]
        for root in roots
    ):
        raise ValueError(
            "official manifest requires separate official output/results roots; "
            "use reproduction/exploratory/oracle/historical elsewhere"
        )
    if (
        roots[0] == roots[1]
        or roots[0] in roots[1].parents
        or roots[1] in roots[0].parents
    ):
        raise ValueError("official run and result roots must be separate")


def _record(cfg, *, write_locks=False):
    validate_official_roots(cfg)
    validate_official_schedule(cfg)
    if pipeline_seeds(cfg) != [0, 7, 21]:
        raise ValueError("official manifest requires exactly pipeline.seeds [0, 7, 21]")
    methods = official_methods()
    records = []
    for seed in pipeline_seeds(cfg):
        for method in methods:
            lock = pipeline_lock(
                method_config(cfg, seed, method), write=write_locks and method != "main"
            )
            records.append(
                {"seed": seed, "method": method, "split": "test", "lock": lock}
            )
    return {
        "format": FORMAT,
        "extension_digest": extension_digest(),
        "split": "test",
        "fit_split": "train",
        "selection_split": "val",
        "source_digest": source_digest(),
        "seeds": pipeline_seeds(cfg),
        "methods": methods,
        "dataset_files": dataset_hashes(cfg),
        "environment_lock_sha256": sha256_file(cfg["runtime"]["environment_lock"])
        if cfg["runtime"]["environment_lock"]
        else None,
        "runtime": locked_runtime(cfg),
        "pipelines": records,
        "paper_inputs": paper_inputs(cfg, validate=True),
    }


def lock_official_manifest(cfg):
    """Called explicitly after completing every TRAIN/VAL arm; never from TEST."""
    require_training(cfg)
    from rcr.common.runtime import check_environment

    check_environment(cfg)
    if cfg["pipeline"]["seed"] is not None or cfg["ablation"] is not None:
        raise ValueError("lock the complete unbound matrix")
    record = _record(cfg, write_locks=True)
    path = matrix_path(cfg)
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError("official manifest already locked with different content")
    else:
        write_json(path, record)
    return record


def verify_official_manifest(cfg):
    """Fail closed before TEST decoding; missing arms never trigger fitting."""
    validate_official_roots(cfg)
    validate_official_schedule(cfg)
    path = matrix_path(cfg)
    if not path.is_file():
        raise ValueError(
            "TEST requires the completed official manifest for all seeds and methods"
        )
    saved = json.loads(path.read_text())
    # Check source bytes first: label edits must fail provenance independently of
    # the pure scoring invariance tests, before any annotation is decoded.
    if saved.get("dataset_files") != dataset_hashes(cfg):
        raise ValueError("official dataset SHA changed")
    if any(
        saved.get(k) != v
        for k, v in {
            "format": FORMAT,
            "extension_digest": extension_digest(),
            "split": "test",
            "fit_split": "train",
            "selection_split": "val",
            "source_digest": source_digest(),
            "seeds": [0, 7, 21],
            "methods": official_methods(),
            "runtime": locked_runtime(cfg),
            "environment_lock_sha256": sha256_file(cfg["runtime"]["environment_lock"])
            if cfg["runtime"]["environment_lock"]
            else None,
        }.items()
    ) or pipeline_seeds(cfg) != [0, 7, 21]:
        raise ValueError("official manifest seed/method/split/config/runtime differs")
    expected = [(seed, method) for seed in (0, 7, 21) for method in official_methods()]
    rows = saved.get("pipelines", [])
    if [(r.get("seed"), r.get("method")) for r in rows] != expected or any(
        r.get("split") != "test" for r in rows
    ):
        raise ValueError(
            "official manifest has missing/duplicate/wrong seed, method or split"
        )
    if saved.get("paper_inputs") != paper_inputs(cfg, validate=False):
        raise ValueError("official SIGIR input matrix SHA differs")
    checked = {}
    for row in rows:
        verify_locked_pipeline(
            method_config(cfg, row["seed"], row["method"]), row["lock"], checked
        )
    return saved


def verify_locked_pipeline(cfg, record, checked):
    """Read-only verification of the already validated lock and input closure.

    Deduplicate SHA reads within one complete matrix. No torch deserialization,
    selection, normalization, or reconstruction of fitted objects occurs here.
    """
    from rcr.common.provenance import config_digest
    from rcr.whoweave.rerank.results import comparison_config

    root = Path(cfg["grounding"]["predictions_path"]).parent.parent
    path = (
        root / "pipeline-lock.json"
        if cfg["ablation"] is None
        else Path(cfg["rerank"]["output_dir"]) / "pipeline-lock.json"
    )
    if not path.is_file() or json.loads(path.read_text()) != record:
        raise ValueError("official selected pipeline lock changed or is missing")
    if any(
        record.get(k) != v
        for k, v in {
            "protocol": "whoweave-pipeline-3",
            "seed": cfg["pipeline"]["seed"],
            "variant": cfg["ablation"] or "main",
            "fit_split": "train",
            "selection_split": "val",
            "source_digest": source_digest(),
            "config_digest": config_digest(comparison_config(cfg)),
        }.items()
    ):
        raise ValueError(
            "official selected pipeline seed/variant/source/config differs"
        )
    for name, digest in record["artifacts"].items():
        if name not in checked:
            if not Path(name).is_file():
                raise ValueError(f"official artifact missing: {name}")
            checked[name] = sha256_file(name)
        if checked[name] != digest:
            raise ValueError(f"official artifact SHA differs: {name}")


def verify_training_completion(cfg):
    """Verify complete budgets, selected epochs, seed and method without refitting."""
    import torch

    from rcr.common.protocol import _selection_key, pipeline_seed

    seed = pipeline_seed(cfg)
    ground = Path(cfg["grounding"]["predictions_path"]).parent
    coarse = Path(cfg["coarse"]["checkpoint"]).parent
    rerank = Path(cfg["rerank"]["output_dir"])
    paths, result = [], {}
    stages = (
        ("grounding", ground, cfg["grounding"], ground / "reference-grounder.pt"),
        ("coarse", coarse, cfg["coarse"]["train"]["identity"], coarse / "best.pt"),
        ("rerank", rerank, cfg["rerank"]["train"], rerank / f"seed-{seed}.pt"),
    )
    for stage, root, settings, selected in stages:
        table = json.loads((root / "selection.json").read_text())
        rows = table if isinstance(table, list) else table["table"]
        if [r["epoch"] for r in rows] != settings["validation_epochs"]:
            raise ValueError(
                f"{stage}: incomplete VAL schedule; finish every training epoch"
            )
        best = max(rows, key=lambda r: _selection_key(stage, r, r["epoch"]))
        saved = torch.load(selected, weights_only=False, map_location="cpu")
        selected_epoch = (
            saved.get("epoch")
            if stage != "coarse"
            else json.loads((root / "validation.json").read_text())["epoch"]
        )
        if saved.get("seed") != seed or selected_epoch != best["epoch"]:
            raise ValueError(
                f"{stage}: selected checkpoint seed/epoch differs from locked VAL table"
            )
        if stage == "rerank" and saved.get("ablation") != cfg["ablation"]:
            raise ValueError("reranker selected variant differs")
        folders = (
            [root / "full", *[root / f"fold-{k}" for k in range(settings["num_folds"])]]
            if stage == "grounding"
            else [root]
        )
        for folder in folders:
            last = folder / "last.pt"
            if not last.is_file():
                raise ValueError(f"{stage}: missing budget completion record {last}")
            completed = torch.load(last, weights_only=False, map_location="cpu")
            if stage == "coarse":
                state = completed["training_state"]
                complete = (
                    state["reason"] == "completed"
                    and len(state["progress"]["history"]) == settings["epochs"]
                )
            else:
                complete = (
                    completed.get("epoch") == settings["epochs"]
                    and completed.get("seed") == seed
                )
            if not complete:
                raise ValueError(f"{stage}: training budget is incomplete")
            paths.append(last)
            if stage == "grounding":
                chosen = folder / f"epoch-{best['epoch']}.pt"
                fold_model = torch.load(chosen, weights_only=False, map_location="cpu")
                if (
                    fold_model.get("seed") != seed
                    or fold_model.get("epoch") != best["epoch"]
                ):
                    raise ValueError("grounding fold uses another seed/epoch")
                paths.append(chosen)
        result[stage] = {
            "selected_epoch": best["epoch"],
            "budget": settings["epochs"],
            "table": rows,
        }
    from rcr.whoweave.evidence.fitted import load_phase, phase_path
    from rcr.whoweave.reader.fit import choose_epoch

    reader = load_phase(cfg, "role-reader")["values"]
    selection = reader["selection"]
    root = phase_path(cfg, "role-reader").parent.parent / "role-reader"
    histories, counts = [], []
    for entry in selection["inner"]:
        file = root / f"inner-{entry['fold']}/last.pt"
        saved = torch.load(file, weights_only=True, map_location="cpu")
        if (
            saved["epoch"] != cfg["role_reader"]["epochs"]
            or saved["signature"] != entry["signature"]
        ):
            raise ValueError("reader inner training budget/signature is incomplete")
        histories.append(saved["history"])
        counts.append(entry["held_out_pairs"])
        paths.append(file)
    epoch, losses = choose_epoch(histories, counts)
    if (
        epoch != selection["selected_epochs"]
        or losses != selection["held_out_loss_by_epoch"]
    ):
        raise ValueError("reader selected epoch differs from TRAIN fold losses")
    result["role-reader"] = {
        "selected_epoch": epoch,
        "budget": cfg["role_reader"]["epochs"],
        "fold_digest": reader["fold_digest"],
    }
    position = load_phase(cfg, "position-reader")["values"]
    epoch, losses = choose_epoch(position["histories"], position["held_out_pairs"])
    if (
        epoch != position["selected_epochs"]
        or losses != position["held_out_loss_by_epoch"]
        or any(
            len(h) != cfg["position_reader"]["epochs"] for h in position["histories"]
        )
    ):
        raise ValueError("position reader budget/selection differs")
    if position["fold_digest"] != reader["fold_digest"]:
        raise ValueError("position and role reader folds differ")
    load_phase(cfg, "role-term")
    result["position-reader"] = {
        "selected_epoch": epoch,
        "budget": cfg["position_reader"]["epochs"],
        "fold_digest": position["fold_digest"],
    }
    return result, paths


def validate_official_schedule(cfg):
    """Short smoke/reproduction budgets cannot authorize the official TEST."""
    expected = (
        (cfg["coarse"]["scoring"], "shortlist_size", 500),
        (cfg["grounding"], "num_folds", 5),
        (cfg["role_reader"], "epochs", 30),
        (cfg["position_reader"], "epochs", 40),
        (cfg["grounding"], "epochs", 15),
        (cfg["grounding"], "validation_epochs", [5, 10, 15]),
        (cfg["coarse"]["train"]["identity"], "epochs", 10),
        (cfg["coarse"]["train"]["identity"], "validation_epochs", [3, 7, 10]),
        (cfg["rerank"]["train"], "epochs", 20),
        (cfg["rerank"]["train"], "validation_epochs", [5, 10, 15, 20]),
    )
    if any(settings.get(key) != value for settings, key, value in expected):
        raise ValueError(
            "official schedule requires five folds, 15/10/20 epochs, "
            "and the declared VAL checkpoints"
        )
