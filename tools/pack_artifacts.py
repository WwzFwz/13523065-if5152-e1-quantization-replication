"""Pack checkpoints/ + results/ into dist/E1_artifacts_<date>.zip for upload (Google Drive / Hugging Face).

1. regenerates results/manifest.json (sha256 + size of every file, env, provenance of every stage);
2. zips the checkpoint and results folders (paths inside the zip are relative to the project root, so
   unzipping in the project folder restores checkpoints/ and results/ exactly);
3. prints and writes the zip's sha256 (dist/<zip>.sha256) - paste it into the README next to the download link.

The resumable *_last.pth checkpoints (optimizer state, ~2x the model size) are left out unless --include-last.
dist/ is git-ignored. Nothing is uploaded by this script.

Examples:
    python tools/pack_artifacts.py
    python tools/pack_artifacts.py --smoke            # results_smoke/ + checkpoints_smoke/
    python tools/pack_artifacts.py --results-only     # results/ only (small; everything needed for the report)
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common  # noqa: E402
import manifest  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--results-dir", default=None)
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--out", default=None, help="default dist/E1_artifacts[_smoke]_<YYYYMMDD>.zip")
    p.add_argument("--include-last", action="store_true", help="also pack the resumable *_last.pth checkpoints")
    p.add_argument("--results-only", action="store_true")
    args = p.parse_args()
    res = Path(args.results_dir or (ROOT / ("results_smoke" if args.smoke else "results")))
    ckpt = Path(args.ckpt_dir or (ROOT / ("checkpoints_smoke" if args.smoke else "checkpoints")))
    if not res.exists():
        raise SystemExit(f"{res} does not exist")
    m = manifest.build(res, ckpt if not args.results_only else res / "__none__", include_last=args.include_last)
    common.save_json(m, res / "manifest.json")
    stamp = dt.date.today().strftime("%Y%m%d")
    out = Path(args.out or (ROOT / "dist" / f"E1_artifacts{'_smoke' if args.smoke else ''}"
                                             f"{'_results' if args.results_only else ''}_{stamp}.zip"))
    out.parent.mkdir(parents=True, exist_ok=True)
    roots = [res] if args.results_only else [ckpt, res]
    n = 0
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for r in roots:
            if not r.exists():
                print(f"[pack] {r} missing; skipped")
                continue
            for f in sorted(r.rglob("*")):
                if not f.is_file() or f.suffix == ".tmp" or "__pycache__" in f.parts:
                    continue
                if f.name.endswith("_last.pth") and not args.include_last:
                    continue
                try:
                    arc = f.resolve().relative_to(ROOT).as_posix()
                except ValueError:
                    arc = f"{r.name}/{f.relative_to(r).as_posix()}"
                z.write(f, arc)
                n += 1
    digest = manifest.sha256(out)
    (out.parent / (out.name + ".sha256")).write_text(f"{digest}  {out.name}\n", encoding="utf-8")
    print(f"[pack] {n} files -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"[pack] sha256 {digest}")
    print("[pack] paste into README:  | " + out.name + f" | {out.stat().st_size / 1e6:.1f} MB | `{digest}` | <link> |")


if __name__ == "__main__":
    main()
