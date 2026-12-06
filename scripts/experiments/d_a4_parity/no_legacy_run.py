"""Run tools/run.py with FAFA, FDA and CLIP packages made unimportable."""

import importlib.abc
import json
import sys

BLOCKED = ("clip", "open_clip", "lavis", "fafa", "Composed_Person_Retrieval")
LEGACY = (
    "rcr.proposed.cache.fafa",
    "rcr.proposed.cache.native",
    "rcr.proposed.cache.person_encoder",
    "rcr.proposed.losses",
    "rcr.proposed.batch",
)
ATTEMPTS = []


class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in BLOCKED or name in LEGACY:
            ATTEMPTS.append(name)
            raise ModuleNotFoundError(f"blocked legacy dependency {name}")
        return None


def main():
    sys.meta_path.insert(0, Block())
    from tools.run import main as run

    run(sys.argv[1:])
    loaded = sorted(
        name for name in sys.modules if name.split(".")[0] in BLOCKED or name in LEGACY
    )
    print(json.dumps({"blocked_attempts": ATTEMPTS, "legacy_modules_loaded": loaded}))
    if loaded:
        raise SystemExit("legacy modules were imported")


if __name__ == "__main__":
    main()
