"""Write results/manifest.json: sha256 + size of every checkpoint, ONNX file and result file, plus env and config.

The manifest lets anyone check that a downloaded artifact bundle (tools/pack_artifacts.py) is complete and
unmodified, and records which code (git commit + src hash) and which command lines produced each result.

    files[]          {"path": relative to the project root, "kind", "size_bytes", "sha256"}
    stages           {arch: {stage_json: provenance}} collected from every result JSON that carries one
    env              copy of results/env.json
    git_commit, git_dirty, src_hash, created, results_dir, ckpt_dir, totals

Example:
    python src/manifest.py                       # results/ + checkpoints/
    python src/manifest.py --smoke               # results_smoke/ + checkpoints_smoke/
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import common

KINDS = {".pth": "checkpoint", ".onnx": "onnx", ".json": "result", ".csv": "result", ".npy": "array",
         ".npz": "array", ".png": "figure", ".pdf": "figure", ".txt": "log", ".log": "log"}


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(common.ROOT).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def collect_provenance(res: Path) -> dict:
    stages: dict = {}
    for f in sorted(res.glob("*.json")):
        if f.name == "manifest.json":
            continue
        d = common.load_json(f, {}) or {}
        if not isinstance(d, dict):
            continue
        if "provenance" in d:
            stages.setdefault(d.get("arch", "_all"), {})[f.stem] = d["provenance"]
        for k, v in d.items():  # files keyed by architecture
            if isinstance(v, dict) and "provenance" in v:
                stages.setdefault(k, {})[f.stem] = v["provenance"]
    return stages


def build(res: Path, ckpt: Path, include_last: bool = True) -> dict:
    files = []
    for root, kind_default in ((ckpt, None), (res, None)):
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.name == "manifest.json" or p.suffix == ".tmp":
                continue
            if not include_last and p.name.endswith("_last.pth"):
                continue
            files.append({"path": _rel(p), "kind": KINDS.get(p.suffix, kind_default or "other"),
                          "size_bytes": p.stat().st_size, "sha256": sha256(p)})
    totals: dict = {}
    for f in files:
        t = totals.setdefault(f["kind"], {"n": 0, "bytes": 0})
        t["n"] += 1
        t["bytes"] += f["size_bytes"]
    return {"created": common.now_iso(), "results_dir": _rel(res), "ckpt_dir": _rel(ckpt), **common.git_info(),
            "src_hash": common.src_hash(), "env": common.load_json(res / "env.json", {}),
            "run_all_timing": common.load_json(res / "run_all_timing.json", {}),
            "stages": collect_provenance(res), "totals": totals, "n_files": len(files), "files": files}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--results-dir", default=None)
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--no-last", action="store_true", help="leave the resumable *_last.pth checkpoints out")
    args = p.parse_args()
    res = Path(args.results_dir or (common.ROOT / ("results_smoke" if args.smoke else "results")))
    ckpt = Path(args.ckpt_dir or (common.ROOT / ("checkpoints_smoke" if args.smoke else "checkpoints")))
    m = build(res, ckpt, include_last=not args.no_last)
    common.save_json(m, res / "manifest.json")
    print(f"[manifest] {m['n_files']} files " + ", ".join(f"{k}: {v['n']} ({v['bytes'] / 1e6:.1f} MB)"
                                                       for k, v in m["totals"].items()) + f" -> {res / 'manifest.json'}")


if __name__ == "__main__":
    main()
