"""The historical golden is a regression for its recorded numerical runtime."""

import hashlib
import platform

import torch


def runtime_key():
    config = torch.__config__.show()
    return {
        "os": platform.system(),
        "platform": platform.platform(),
        "arch": platform.machine(),
        "torch": str(torch.__version__),
        "torch_build_sha256": hashlib.sha256(config.encode()).hexdigest(),
        "blas": config.split("BLAS_INFO=")[-1].split(",")[0],
        "threads": torch.get_num_threads(),
    }


def compare_historical(actual, golden, recorded):
    exact = runtime_key() == recorded["runtime"]
    assert actual.keys() == golden.keys()
    # Cross-platform BLAS/QR drift is amplified by training. Keep the historical
    # tolerance on frozen inputs/fresh outputs only, never widen it for training.
    portable = {"initial_scores", "pair_feature_mean", "pair_feature_std"}
    for key, value in actual.items():
        assert value.device.type == "cpu" and torch.isfinite(value).all(), key
        if exact:
            assert value.numpy().tobytes() == golden[key].numpy().tobytes(), key
        elif key in portable:
            assert torch.allclose(value, golden[key], rtol=1e-5, atol=1e-6), key
    return exact


def capture_validated_main():
    """Synthetic new-main CPU trace, with a nonzero pair branch and calibrated beta."""
    import json
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace

    from reader_helpers import Tokenizer
    from test_whoweave_ablations import synthetic_case

    from rcr.common.config import load_config
    from rcr.common.protocol import seed_config
    from rcr.common.runtime import isolated_evaluation, rng_state, seed_everything
    from rcr.whoweave.ablation import build_reranker
    from rcr.whoweave.reader.pairs import swap_memberships
    from rcr.whoweave.reader.views import ViewTable
    from rcr.whoweave.rerank.fit_position import fit_position
    from rcr.whoweave.rerank.position import relative_geometry, role_tokens
    from rcr.whoweave.rerank.role_term import estimate_sigma, fit_beta, role_components
    from rcr.whoweave.rerank.train import fit_normalization_moments, fit_reranker

    with (
        isolated_evaluation(),
        torch.enable_grad(),
        tempfile.TemporaryDirectory() as folder,
    ):
        seed_everything(0)
        cfg, case = load_config("configs/whoweave.yaml"), synthetic_case()
        samples = [
            dict(
                sample_id=f"q{i}",
                final_change=text,
                subjects=[{"subject_id": 1}, {"subject_id": 2}],
            )
            for i, text in enumerate(
                (
                    "Subject 1 is left of Subject 2",
                    "Subject 2 is tall and Subject 1 sits",
                )
            )
        ]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(113)
            embedding = torch.nn.Embedding(64, 768).eval().requires_grad_(False)
        resource = SimpleNamespace(
            tokenizer=Tokenizer(),
            tower=SimpleNamespace(
                embeddings=SimpleNamespace(token_embedding=embedding)
            ),
        )
        views = case.ev.condition_views.vectors.clone()
        views[:, 1].neg_()
        case.ev.condition_views = ViewTable(
            SimpleNamespace(resources=resource), samples, views
        )
        generator = torch.Generator().manual_seed(91)
        case.ev.people = torch.cat(
            (
                torch.randn(10, 2, generator=generator) * 50,
                torch.rand(10, 2, generator=generator) * 40 + 10,
            ),
            1,
        )
        cfg = seed_config(cfg, 0)
        cfg["data"]["final_dir"] = folder
        cfg["rerank"]["train"].update(epochs=2, validation_epochs=[], batch_size=2)
        cfg["position_reader"]["epochs"] = 2
        ev, run = case.ev, case.run_data
        ev.image_ids = ["a", "b"]
        ev.banks = {"train": [run]}
        records = [
            dict(
                pair_id=str(q),
                split="train",
                sample_id=f"q{q}",
                target_image_id=ev.image_ids[q],
                status="verified",
                case_type="DUAL",
                negative_change="exchanged",
            )
            for q in range(2)
        ]
        (Path(folder) / "context_pairs.jsonl").write_text(
            "\n".join(map(json.dumps, records)) + "\n"
        )
        tokens = role_tokens(ev.condition_views, ev.device)
        people = ev.people[torch.tensor([[2, 3], [4, 5]])]
        d12 = relative_geometry(people[:, 0], people[:, 1])
        d21 = relative_geometry(people[:, 1], people[:, 0])
        rows = torch.arange(2)
        _, states = fit_position(
            cfg, tokens, rows, torch.stack((d12 - d21, d21 - d12), 1), rows, rows[:0], 2
        )
        from rcr.whoweave.rerank.position import PositionReader

        reader = PositionReader().eval()
        reader.load_state_dict(states[-1])
        with torch.no_grad():
            vectors = reader(tokens, rows)
        ev.condition_views.fitted_relation = vectors
        tokens.pop("fitted", None)
        seed_everything(0)
        stats = fit_normalization_moments(ev, [run], rows, cfg)
        normalization = {"moments": stats, "rng_after_probe": rng_state()}
        model = build_reranker(cfg)
        with torch.no_grad():
            initial = model(ev, run, rows, stats)
        model, _, _ = fit_reranker(cfg, ev, 0, normalization=normalization)
        sigma, _ = estimate_sigma(ev, run, 2)
        with torch.no_grad():
            score = model(ev, run, rows, stats)
            swapped = model(ev, swap_memberships(run), rows, stats)
            role = role_components(ev, run, rows, sigma)
            other = role_components(ev, swap_memberships(run), rows, sigma)
            m0 = (score - swapped)[rows, rows]
            dr = (role - other)[rows, rows]
        with torch.enable_grad():
            beta = fit_beta(m0, dr)
        return {
            "initial_scores": initial,
            "trained_scores": score,
            "position_vectors": vectors,
            "role_components": role,
            "sigma": sigma,
            "beta": beta,
            "role_margins": m0 + dr * beta,
            "combined_scores": score + role * beta,
            "pair_feature_mean": stats["pair_features"][0],
            "pair_feature_std": stats["pair_features"][1],
        }


def generate_validated_main(directory=None):
    """Append a separate torch-2.5.1 fixture; never replace historical artifacts."""
    import json
    from pathlib import Path

    if torch.__version__.split("+")[0] != "2.5.1":
        raise RuntimeError("validated-main golden generation requires torch 2.5.1")
    root = Path(directory) if directory else Path(__file__).parent / "data"
    path = root / "rerank_simplified_main.pt"
    sidecar = path.with_suffix(".runtime.json")
    if path.exists() or sidecar.exists():
        raise FileExistsError("validated-main golden already exists")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        values = capture_validated_main()
        torch.save(values, path)
        sidecar.write_text(
            json.dumps(
                {
                    "runtime": runtime_key(),
                    "golden_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "protocol": (
                        "synthetic-simplified-main-text-apsi-scalar-mean-role-1"
                    ),
                },
                indent=2,
            )
            + "\n"
        )
    finally:
        torch.set_num_threads(previous)
