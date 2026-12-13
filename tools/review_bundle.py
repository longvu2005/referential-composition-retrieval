"""Build and audit an anonymous local review tree from an explicit file allow-list."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlparse

import yaml

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = {
    ".git",
    ".aws",
    ".codex",
    ".agents",
    "dataset",
    "results",
    "runs",
    "cache",
    "checkpoints",
    "third_party",
    "tracking",
    "wandb",
    "__pycache__",
}
PRIVATE_SEGMENTS = {".git", ".aws", ".codex", ".agents", "__pycache__"}


def forbidden_path(rel):
    return rel.parts[0] in FORBIDDEN or any(p in PRIVATE_SEGMENTS for p in rel.parts)


ALLOWED_SUFFIXES = {".py", ".md", ".yaml", ".json", ".toml", ".txt", ".bash"}
UPSTREAM_URLS = {
    "https://github.com/hnuzhy/BPJDet.git",
    "https://api.wandb.ai",
}


def digest(value):
    return hashlib.sha256(value).hexdigest()


def problems(text):
    """Fail closed on personal paths, credentials, unfinished text and unknown URLs."""
    issues = []
    patterns = {
        "personal path": r"/(?:Users|Volumes|home)/[^\s\"'`]+",
        "unfinished marker": r"\b(?:TO" + r"DO|FIX" + r"ME)\b",
        "secret": (
            r"(?:sk-[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16}|"
            r"-----BEGIN [A-Z ]*PRIVATE KEY)"
        ),
        "email": r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b",
    }
    for label, pattern in patterns.items():
        if re.search(pattern, text):
            issues.append(label)
    for url in re.findall(r"https?://[^\s\"'<>`)]+", text):
        if url.startswith(("http://{args.host}", "http://127.0.0.1:")):
            continue
        if url.rstrip(".,;") not in UPSTREAM_URLS:
            issues.append("unreviewed external URL")
    return sorted(set(issues))


def scan_tree(root):
    """Scan text and structured metadata, and verify local Markdown link targets."""
    failures, counts = (
        [],
        {
            "text_files": 0,
            "metadata_files": 0,
            "tensor_fixtures": 0,
            "local_links": 0,
            "results": 0,
            "checkpoints": 0,
        },
    )
    for path in sorted(root.rglob("*")):
        if path.name.startswith("._"):
            failures.append(
                {
                    "file": str(path.relative_to(root)),
                    "issues": ["unapproved filesystem metadata"],
                }
            )
            continue
        rel = path.relative_to(root)
        if path.is_symlink() or forbidden_path(rel):
            failures.append({"file": str(rel), "issues": ["forbidden path or symlink"]})
            continue
        if not path.is_file():
            continue
        if path.suffix == ".pt":
            if str(rel) != "tests/data/rerank_golden.pt":
                failures.append(
                    {"file": str(rel), "issues": ["unapproved tensor artifact"]}
                )
                continue
            import torch

            value = torch.load(path, weights_only=True, map_location="cpu")

            # Synthetic scores/moments only; never include real model checkpoints.
            def strings(item):
                if isinstance(item, dict):
                    return " ".join(str(k) + " " + strings(v) for k, v in item.items())
                if isinstance(item, (list, tuple)):
                    return " ".join(strings(x) for x in item)
                return item if isinstance(item, str) else ""

            text = strings(value)
            counts["tensor_fixtures"] += 1
        elif path.suffix not in ALLOWED_SUFFIXES:
            failures.append({"file": str(rel), "issues": ["unapproved file type"]})
            continue
        else:
            text = path.read_text()
            counts["text_files"] += 1
            metadata_issues = []
            if path.suffix in (".json", ".yaml", ".toml"):
                counts["metadata_files"] += 1
                if path.suffix == ".json":
                    metadata = json.loads(text)
                elif path.suffix == ".yaml":
                    metadata = yaml.safe_load(text)
                else:
                    import tomllib

                    metadata = tomllib.loads(text)

                def inspect(value, sink=metadata_issues):
                    if isinstance(value, dict):
                        for key, item in value.items():
                            if (
                                str(key).lower()
                                in {
                                    "author",
                                    "authors",
                                    "account",
                                    "entity",
                                    "email",
                                    "hostname",
                                    "api_key",
                                    "secret",
                                    "access_token",
                                }
                                and item
                            ):
                                sink.append("private metadata field")
                            inspect(item)
                    elif isinstance(value, list):
                        for item in value:
                            inspect(item)
                    elif isinstance(value, str):
                        sink.extend(problems(value))

                inspect(metadata)
        issues = problems(text) + (metadata_issues if path.suffix != ".pt" else [])
        if path.suffix == ".md":
            for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", text):
                if urlparse(target).scheme:
                    continue
                name, _, fragment = target.strip("<>").partition("#")
                if name:
                    counts["local_links"] += 1
                    candidate = (path.parent / name).resolve()
                    if (
                        not candidate.is_relative_to(root.resolve())
                        or not candidate.exists()
                    ):
                        issues.append("broken or escaping local link")
                else:
                    candidate = path
                if fragment and candidate.is_file() and candidate.suffix == ".md":
                    headings = re.findall(r"^#+\s+(.+)$", candidate.read_text(), re.M)
                    slugs = {
                        re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                        for h in headings
                    }
                    if fragment not in slugs:
                        issues.append("broken local fragment")
        if issues:
            failures.append({"file": str(rel), "issues": sorted(set(issues))})
    manifest_path = root / "review-manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        expected = manifest["files"]
        actual = {
            str(p.relative_to(root))
            for p in root.rglob("*")
            if p.is_file() and not p.name.startswith("._")
        }
        for name in (
            actual - set(expected) - {"review-manifest.json", "review-scan.json"}
        ):
            failures.append({"file": name, "issues": ["unlisted bundle file"]})
        for name, entry in expected.items():
            path = root / name
            if (
                not path.is_file()
                or path.is_symlink()
                or not path.resolve().is_relative_to(root.resolve())
                or digest(path.read_bytes()) != entry["bundle_sha256"]
            ):
                failures.append(
                    {"file": name, "issues": ["bundle SHA differs or missing"]}
                )
    return {
        "counts": counts,
        "failures": failures,
        "external_links": "declared upstream service/source URLs; offline, not fetched",
        "status": "PASS" if not failures else "FAIL",
    }


def transformed(relative, raw):
    if relative == "requirements/whoweave-environment.json":
        value = json.loads(raw)
        # Keep every numerical package/hardware pin. Internal original remains intact.
        value["source"] = {
            "derivation": "anonymous metadata projection",
            "original_sha256": digest(raw),
            "verified_date": value["source"]["verified_date"],
            "source_file_sha256": sorted(value["source"]["files"].values()),
        }
        return (json.dumps(value, indent=2) + "\n").encode()
    text = raw.decode()
    text = text.replace("/Volumes/T9/whoweave-sigir-work", "reproduction")
    text = text.replace("dataset/README.md", "docs/review_assets.md")
    text = text.replace("../results/whoweave/README.md", "whoweave_results.md")
    text = text.replace(
        "results/experiments/README.md", "docs/whoweave_test_history.md"
    )
    for old, new in (
        ("whoweave_pipeline_audit.md", "whoweave_protocol_v2.md"),
        ("whoweave_tracking.md", "whoweave_reproduction.md"),
    ):
        text = re.sub(re.escape(old) + r"(?:#[^)\s]+)?", new, text)
    if relative == "docs/experiments.md":
        text = text.replace(
            "../docs/whoweave_test_history.md", "whoweave_test_history.md"
        )
    text = text.replace("full_positive_audit.md", "benchmark_protocol.md")
    if relative == "docs/whoweave_test_history.md":
        return (
            b"# Prior TEST exposure\n\n"
            b"The benchmark TEST split was inspected by earlier architectures on "
            b"2026-12-05 (pilot) and 2026-12-12. No historical TEST numbers are "
            b"distributed. Later protocol locks do not restore an unseen holdout. "
            b"Decision influence remains unverified. Freeze architecture and claims "
            b"on TRAIN/VAL, disclose both exposures, and resolve an independent "
            b"evaluation remedy before a final TEST claim.\n"
        )
    return text.encode()


def build(output, *, source=ROOT, allowlist=None):
    allowlist = allowlist or ROOT / "configs/review_allowlist.json"
    spec = json.loads(allowlist.read_text())
    if output.exists():
        raise FileExistsError("use a fresh bundle output directory")
    contents, derivations = {}, {}
    for name in spec["files"]:
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or forbidden_path(rel):
            raise ValueError("unsafe allow-list entry")
        path = source / rel
        if (
            path.is_symlink()
            or not path.is_file()
            or not path.resolve().is_relative_to(source.resolve())
        ):
            raise ValueError(f"missing or escaping allow-list entry: {name}")
        raw = path.read_bytes()
        value = raw if path.suffix == ".pt" else transformed(name, raw)
        contents[name] = value
        derivations[name] = {
            "source_sha256": digest(raw),
            "bundle_sha256": digest(value),
            "transformed": value != raw,
        }
    output.mkdir(parents=True)
    for name, value in contents.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
    manifest = {
        "format": "whoweave-anonymous-source-1",
        "files": derivations,
        "allowlist_sha256": digest(allowlist.read_bytes()),
        "assets": (
            "no benchmark data or pretrained/real fitted weights; "
            "synthetic regression fixture only"
        ),
        "licence": "not selected; local review only; owner must clear redistribution",
        "provenance": (
            "derived source snapshot; reproduction runs need new manifests and roots"
        ),
    }
    (output / "review-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # Strip only sidecars generated in this new output. Never touch source files.
    def strip_sidecars():
        for path in output.rglob("._*"):
            if path.is_file() and not path.is_symlink():
                path.unlink()

    strip_sidecars()
    report = scan_tree(output)
    (output / "review-scan.json").write_text(json.dumps(report, indent=2) + "\n")
    strip_sidecars()
    if report["failures"]:
        raise ValueError(f"anonymous review scan failed: {report['failures']}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scan-only", action="store_true")
    args = parser.parse_args(argv)
    report = scan_tree(args.output) if args.scan_only else build(args.output)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
