"""Build the precomputed data files used by the interactive demos.

Each module in this folder named like ``ch2_5.py`` defines ``build()``, which returns a
JSON-serializable dict. The result is written to ``docs/data/<module name>.json``.

Run from anywhere, using the environment from requirements.txt:

    python tools/demo_data/build_demo_data.py            # build every data file
    python tools/demo_data/build_demo_data.py ch2_5      # build one

Modules run with the repository root as the working directory, so notebook data paths
such as ``./data/ch02/...`` work unchanged. Code in the modules should follow the
notebook it comes from as closely as possible, with fixed random seeds.
"""
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "docs" / "data"


def _round(obj, sig=5):
    """Round floats to a few significant digits so the JSON stays small and diffs stay readable."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return float(f"{obj:.{sig}g}")
    if isinstance(obj, dict):
        return {k: _round(v, sig) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, sig) for v in obj]
    if hasattr(obj, "tolist"):  # numpy arrays and scalars
        return _round(obj.tolist(), sig)
    return obj


def build(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        data = module.build()
    finally:
        os.chdir(cwd)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(_round(data), separators=(",", ":")) + "\n")
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(p.stem for p in HERE.glob("ch*.py"))
    for n in names:
        build(n)
