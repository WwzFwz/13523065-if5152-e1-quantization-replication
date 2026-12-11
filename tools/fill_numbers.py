"""Fill the report's number macros from results/*.json.

Reads report/placeholders.json (macro -> source file + key expression) and report/numbers.tex (the
placeholder file, one \\newcommand per macro), resolves every key against the JSON results, and writes
report/numbers_filled.tex: identical to numbers.tex except that every resolvable \\TBD[...]{...} is replaced
by the formatted value (Indonesian decimal comma, e.g. 93{,}41). Unresolved macros keep their \\TBD and are
listed on stdout. report/main.tex and report/numbers.tex are never modified.

Key expressions supported (as written in placeholders.json):
    a/b[0]/c                 path into the JSON file (dict keys, list indices)
    path / 1e6, path * 1000  arithmetic with literals, evaluated left to right
    pathA / pathB            ratio of two paths in the same file
    macroA - macroB          arithmetic on other macros (raw, unformatted values)
    path + path              text concatenation (for 'teks' units)
    trailing "(...)" or " [...]" notes are ignored.
Aliases: results/intarith.json -> results/intarith_check.json, key k -> headline/k (see docs/RESULTS_SCHEMA.md).

Usage:
    python tools/fill_numbers.py                       # results/ -> report/numbers_filled.tex
    python tools/fill_numbers.py --results-dir results_smoke --out report/numbers_filled_smoke.tex
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE_ALIASES = {"intarith.json": ("intarith_check.json", "headline/")}
# formatting: unit -> decimals (None = integer)
DECIMALS = {"%": 2, "pp": 2, "ms": 2, "MB": 1, "x": 2, "citra/s": 0, "menit": 1, "juta": 2, "GB": 2, "dB": 1,
            "LSB": None}


class Missing(Exception):
    pass


def load(results: Path, name: str, cache: dict):
    if name not in cache:
        f = results / name
        cache[name] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    if cache[name] is None:
        raise Missing(f"file {name} not found")
    return cache[name]


def get_path(obj, path: str):
    cur = obj
    for part in [p for p in path.strip().split("/") if p]:
        m = re.fullmatch(r"([^\[\]]+)((?:\[\d+\])*)", part)
        if not m:
            raise Missing(f"bad key part {part!r}")
        name, idx = m.group(1), m.group(2)
        if not isinstance(cur, dict) or name not in cur:
            raise Missing(f"key {name!r} not found")
        cur = cur[name]
        for i in re.findall(r"\[(\d+)\]", idx):
            if not isinstance(cur, list) or int(i) >= len(cur):
                raise Missing(f"index [{i}] out of range at {name!r}")
            cur = cur[int(i)]
    if cur is None:
        raise Missing(f"value at {path!r} is null")
    return cur


def clean_expr(key: str) -> str:
    key = re.sub(r"\s+\([^)]*\)", "", key)        # "(calib_batches=1)" notes
    key = re.sub(r"\s+\[[^\]]*\]", "", key)       # " [BELUM ...]" notes
    return key.strip()


def evaluate(entry: dict, entries: dict, results: Path, cache: dict, raw: dict, stack=()):
    macro = entry["macro"]
    if macro in raw:
        return raw[macro]
    if macro in stack:
        raise Missing("circular reference")
    fname = Path(entry["file"]).name
    prefix = ""
    if fname in FILE_ALIASES:
        fname, prefix = FILE_ALIASES[fname]
    tokens = re.split(r"\s+([/*+\-])\s+", clean_expr(entry["key"]))
    vals, ops = [], tokens[1::2]
    for tok in tokens[0::2]:
        tok = tok.strip()
        if re.fullmatch(r"[-+]?\d+(\.\d+)?([eE][-+]?\d+)?", tok):
            vals.append(float(tok))
        elif tok in entries:
            vals.append(evaluate(entries[tok], entries, results, cache, raw, stack + (macro,)))
        else:
            data = load(results, fname, cache)
            try:
                vals.append(get_path(data, prefix + tok))
            except Missing:
                # "a/b/c + d" : d is a sibling of c
                first = tokens[0].strip()
                if "/" not in first or tok == first:
                    raise
                vals.append(get_path(data, prefix + first.rsplit("/", 1)[0] + "/" + tok))
    v = vals[0]
    for op, w in zip(ops, vals[1:]):
        if op == "+" and (isinstance(v, str) or isinstance(w, str)):
            v = f"{v} {w}"
        elif op == "+":
            v = v + w
        elif op == "-":
            v = v - w
        elif op == "*":
            v = v * w
        elif op == "/":
            v = v / w if w else math.nan
    raw[macro] = v
    return v


def tex_escape(s: str) -> str:
    rep = {"\\": r"\textbackslash{}", "_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#", "$": r"\$", "{": r"\{",
           "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(c, c) for c in s)


BOOL_WORDS = ("ya", "tidak")  # --lang en switches to ("yes", "no")


def fmt_num(v: float, dec: int | None) -> str:
    if isinstance(v, bool):
        return BOOL_WORDS[0] if v else BOOL_WORDS[1]
    if dec is None or (isinstance(v, int) and dec == 0):
        s = f"{int(round(v))}"
    else:
        s = f"{v:.{dec}f}"
    neg = s.startswith("-")
    s = s.lstrip("-").replace(".", "{,}")
    return f"$-$" + s if neg and float(s.replace("{,}", ".")) != 0 else s


def format_value(v, unit: str) -> str:
    if isinstance(v, str):
        s = " ".join(v.split())
        return tex_escape(s[:300] + (" ..." if len(s) > 300 else ""))
    if isinstance(v, bool):
        return BOOL_WORDS[0] if v else BOOL_WORDS[1]
    if isinstance(v, (list, dict)):
        return tex_escape(json.dumps(v)[:200])
    if isinstance(v, float) and not math.isfinite(v):
        return r"$\infty$" if v > 0 else "n/a"
    if unit in DECIMALS:
        return fmt_num(v, DECIMALS[unit])
    if isinstance(v, int) or float(v).is_integer():
        return f"{int(v)}"
    if abs(v) != 0 and (abs(v) < 1e-2 or abs(v) >= 1e6):
        mant, exp = f"{v:.2e}".split("e")
        return f"${mant.replace('.', '{,}')}\\times 10^{{{int(exp)}}}$"
    return f"{v:.3g}".replace(".", "{,}")


def split_newcommand(line: str):
    m = re.match(r"\\newcommand\{\\(\w+)\}\{", line)
    if not m:
        return None
    i, depth = m.end(), 1
    while i < len(line) and depth:
        depth += {"{": 1, "}": -1}.get(line[i], 0)
        i += 1
    return m.group(1), line[:m.end()], line[m.end():i - 1], line[i:]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default=str(ROOT / "results"))
    p.add_argument("--placeholders", default=str(ROOT / "report" / "placeholders.json"))
    p.add_argument("--numbers", default=str(ROOT / "report" / "numbers.tex"))
    p.add_argument("--out", default=None, help="default report/numbers_filled.tex (en: report/numbers_filled_en.tex)")
    p.add_argument("--lang", choices=("id", "en"), default="id",
                   help="id: decimal comma, ya/tidak (main.tex); en: decimal point, yes/no (main_en.tex)")
    args = p.parse_args()
    global BOOL_WORDS
    if args.lang == "en":
        BOOL_WORDS = ("yes", "no")
    if args.out is None:
        args.out = str(ROOT / "report" / ("numbers_filled_en.tex" if args.lang == "en" else "numbers_filled.tex"))
    results = Path(args.results_dir)
    spec = json.loads(Path(args.placeholders).read_text(encoding="utf-8"))
    entries = {e["macro"]: e for e in spec["placeholders"]}
    cache, raw, filled, missing = {}, {}, {}, {}
    for macro, e in entries.items():
        try:
            filled[macro] = format_value(evaluate(e, entries, results, cache, raw), e.get("unit", ""))
        except Missing as ex:
            missing[macro] = f"{e['file']}: {e['key']}  -> {ex}"
        except Exception as ex:  # noqa: BLE001
            missing[macro] = f"{e['file']}: {e['key']}  -> {type(ex).__name__}: {ex}"
    smoke = any(isinstance(d, dict) and (d.get("smoke") or any(isinstance(x, dict) and x.get("smoke")
                                                                for x in d.values()))
                for d in cache.values() if d)
    # env check for the "known" block (values are kept, mismatches are reported)
    env = cache.get("env.json") or (json.loads((results / "env.json").read_text(encoding="utf-8"))
                                    if (results / "env.json").exists() else {})
    for k in spec.get("known", []):
        src = k.get("source", "")
        if src.startswith("env.json:"):
            real = env.get(src.split(":", 1)[1].strip())
            if real is not None and str(k["value"]) not in str(real):
                print(f"[known] {k['macro']}: numbers.tex has {k['value']!r} but env.json has {real!r}")

    out_lines = [f"% numbers_filled.tex -- generated by tools/fill_numbers.py from {results} "
                 f"({len(filled)} filled, {len(missing)} still \\TBD)."]
    if smoke:
        out_lines.append("% WARNING: at least one source JSON is a SMOKE run -- numbers are NOT meaningful.")
    for line in Path(args.numbers).read_text(encoding="utf-8").splitlines():
        parts = split_newcommand(line)
        if parts and parts[0] in filled:
            name, head, _, tail = parts
            line = f"{head}{filled[name]}}}{tail}"
        if args.lang == "en" and not line.lstrip().startswith("%"):
            line = line.replace("{,}", ".")  # decimal point, also in the hand-written "known" values
        out_lines.append(line)
    Path(args.out).write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"[fill_numbers] {len(filled)} macros filled, {len(missing)} unresolved -> {args.out}"
          + ("  (SMOKE results!)" if smoke else ""))
    if missing:
        print("Unresolved (left as \\TBD):")
        for m, why in sorted(missing.items()):
            print(f"  {m:18s} {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
