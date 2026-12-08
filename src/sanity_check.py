"""Sanity checks on the results of every stage, so a broken full run is caught early (not after 4 hours).

run_all.py calls this after each stage (``--stage <stage> --arch <tag>``) and once at the end (``--stage final``);
it can also be run standalone on any results directory. Results are merged into results/sanity.json and every
non-passing check is printed as a loud line:

    !!! SANITY FAIL  [resnet18/train] loss_finite: training loss contains NaN/inf ...
    !!! SANITY WARN  [mobilenet_v2/ptq] drop_paper: INT8 drop 7.12 pp > 5 pp -> INVESTIGATE ...

Status levels
    PASS  check satisfied
    WARN  implausible / worth a look (never silently ignored; run continues)
    FAIL  hard failure: NaN/inf, missing output file or key, ONNX-vs-PyTorch agreement < --agree-fail.
          ``run_all.py --stop-on-fail`` aborts after a stage with a FAIL; standalone ``--strict`` exits with 2.
    SKIP  not applicable (e.g. accuracy thresholds in --smoke, where the models are untrained)
    INFO  value recorded for the reader (e.g. the known saturation diagnostics)

Checks (thresholds are CLI options; accuracy-based checks are skipped or relaxed with --smoke)
    train    log + checkpoint present; loss finite (FAIL); loss decreasing; FP32 test top-1 >= --min-fp32
             (ResNet-18 90 %, MobileNetV2 88 % for the 60-epoch run)
    ptq/qat  every INT8 variant within a sane band of FP32: drop > --drop-investigate (5 pp) INVESTIGATE,
             > --drop-bug (20 pp) LIKELY BUG (wrong calibration / saturation / export) - except the known saturation
             diagnostics (scheme "paper", ORT U8S8 without reduce_range), which are labelled and reported as INFO/WARN
    export   same-model ONNX vs PyTorch top-1 agreement >= --agree-warn (99 %), FAIL below --agree-fail (95 %);
             INT8 ONNX file size / FP32 ONNX size within --size-ratio (0.20-0.35) for graphs that execute INT8
    bench    latency stats sane: median > 0, min <= median <= p90, bootstrap CI contains the median, throughput > 0;
             WARN if measured on battery
    intarith integer-only vs PyTorch exact-match >= --intarith-min (99 %) for conv/linear and residual adds
             (the paper scheme is reported but labelled, saturation can lower it)
    sat      per-tensor (reduce_range) scheme: outputs > 1 LSB off below 0.1 %; paper scheme values reported
    bitwidth 8/8-bit fake-quant accuracy close to PTQ (|drop difference| <= --bitwidth-tol pp) and monotone-ish
             (accuracy does not fall by more than --mono-tol pp when a bit width increases)
    final    every expected result file / key of docs/RESULTS_SCHEMA.md present; every report placeholder resolvable
             (dry run of tools/fill_numbers.py into a scratch file, never into report/)

Example:
    python src/sanity_check.py --results-dir results            # all stages, all archs found
    python src/sanity_check.py --stage train --arch resnet18     # only the FP32 stage
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import common

STAGES = ("train", "ptq", "qat", "export", "bench", "sens", "intarith", "sat", "bitwidth", "final")
# variants whose large drop is an expected, documented diagnostic rather than a bug
KNOWN_DIAG = {
    "paper": "paper scheme: full 8-bit activations on AVX2 fbgemm (int16 saturation risk, see saturation_<arch>.json)",
    "ptq_ort_perchannel": "ORT U8S8 without reduce_range on AVX2 (vpmaddubsw saturation; compare ptq_ort_perchannel_rr)",
    "ptq_ort_pertensor": "ORT U8S8 without reduce_range on AVX2 (vpmaddubsw saturation risk)",
    "qat_ort_static": "ORT U8S8 without reduce_range on AVX2 + QAT ranges discarded (fallback/control)",
}


def known_diag(variant: str) -> str | None:
    for k, why in KNOWN_DIAG.items():
        if k in variant:
            return why
    return None


class Checker:
    def __init__(self, args):
        self.a = args
        self.res = Path(args.results_dir)
        self.rows: list[dict] = []

    def add(self, arch, stage, check, status, msg, value=None, threshold=None, label=None):
        self.rows.append({"arch": arch, "stage": stage, "check": check, "status": status, "message": msg,
                          "value": value, "threshold": threshold, "label": label})

    def load(self, name):
        return common.load_json(self.res / name, None)

    def ckpt_status(self, path) -> str:
        """Checkpoint existence: FAIL normally, SKIP with --results-only (re-analysis from results/ alone)."""
        if Path(path).exists():
            return "PASS"
        return "SKIP" if self.a.results_only else "FAIL"

    def need(self, arch, stage, name, keys=()):
        """FAIL if the file or one of the key paths ('a/b/c') is missing; returns the JSON or None."""
        d = self.load(name)
        if d is None:
            self.add(arch, stage, f"file:{name}", "FAIL", f"missing {self.res / name}")
            return None
        missing = []
        for k in keys:
            cur = d
            for part in k.split("/"):
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                else:
                    missing.append(k)
                    break
        if missing:
            self.add(arch, stage, f"keys:{name}", "FAIL", f"missing keys {missing}")
        else:
            self.add(arch, stage, f"file:{name}", "PASS", "present with expected keys")
        return d

    def finite(self, arch, stage, check, values):
        bad = [v for v in values if v is None or not math.isfinite(float(v))]
        self.add(arch, stage, check, "FAIL" if bad else "PASS",
                 f"{len(bad)} non-finite value(s)" if bad else f"{len(values)} values finite")
        return not bad

    def drop(self, arch, stage, variant, fp32, acc):
        if fp32 is None or acc is None:
            self.add(arch, stage, f"drop_{variant}", "FAIL", "accuracy missing")
            return
        d = fp32 - acc
        if self.a.smoke:
            self.add(arch, stage, f"drop_{variant}", "SKIP", f"smoke run (drop {d:.2f} pp not meaningful)", d)
            return
        why = known_diag(variant)
        if d > self.a.drop_bug:
            st, lab = ("WARN", "KNOWN-DIAGNOSTIC: " + why) if why else ("WARN", "LIKELY BUG")
            self.add(arch, stage, f"drop_{variant}", st, f"INT8 drop {d:.2f} pp > {self.a.drop_bug} pp -> {lab} "
                     "(check calibration images, observer ranges, saturation, export)", d, self.a.drop_bug, lab)
        elif d > self.a.drop_investigate:
            lab = ("KNOWN-DIAGNOSTIC: " + why) if why else "INVESTIGATE"
            self.add(arch, stage, f"drop_{variant}", "WARN" if not why else "INFO",
                     f"INT8 drop {d:.2f} pp > {self.a.drop_investigate} pp -> {lab}", d, self.a.drop_investigate, lab)
        else:
            self.add(arch, stage, f"drop_{variant}", "PASS", f"drop {d:.2f} pp", d, self.a.drop_investigate)

    # ------------------------------------------------------------------ stages
    def train(self, tag):
        d = self.need(tag, "train", f"train_fp32_{tag}.json",
                      ["best_val_acc", "test_acc_fp32_cpu", "log", "params", "mean_step_time_ms", "provenance"])
        ck = Path(self.a.ckpt_dir) / f"{tag}_fp32.pth"
        self.add(tag, "train", "checkpoint", self.ckpt_status(ck), str(ck))
        if not d:
            return
        losses = [r["train_loss"] for r in d["log"]]
        if not self.finite(tag, "train", "loss_finite", losses + [r["val_acc"] for r in d["log"]]):
            return
        if len(losses) >= 2:
            ok = losses[-1] < losses[0] and (self.a.smoke or losses[-1] < 0.6 * losses[0])
            self.add(tag, "train", "loss_decreasing", "PASS" if ok else "WARN",
                     f"train loss {losses[0]:.4f} (epoch 1) -> {losses[-1]:.4f} (last)", losses[-1])
        thr = self.a.min_fp32.get(tag.split("_relu6")[0])
        acc = d["test_acc_fp32_cpu"]
        if self.a.smoke:
            self.add(tag, "train", "fp32_test_top1", "SKIP", f"smoke run ({acc:.2f}%)", acc, thr)
        elif thr is not None:
            self.add(tag, "train", "fp32_test_top1", "PASS" if acc >= thr else "WARN",
                     f"FP32 test top-1 {acc:.2f}% (expected >= {thr}% for {d['epochs']} epochs)", acc, thr)

    def ptq(self, tag):
        d = self.need(tag, "ptq", f"ptq_{tag}.json", ["fp32/test_top1", "schemes", "provenance"])
        self.need(tag, "ptq", f"ablation_calibration_{tag}.json", ["results", "fp32_top1", "n_eval"])
        if not d:
            return
        for s, r in d["schemes"].items():
            ck = Path(r.get("checkpoint", ""))
            self.add(tag, "ptq", f"checkpoint_{s}", self.ckpt_status(ck), str(ck))
            if self.finite(tag, "ptq", f"acc_finite_{s}", [r["test_top1"], r["val_top1"]]):
                self.drop(tag, "ptq", f"torch_ptq_{s}", d["fp32"]["test_top1"], r["test_top1"])

    def qat(self, tag, scheme):
        st = f"qat_{scheme}"
        d = self.need(tag, st, f"qat_{tag}_{scheme}.json", ["test_top1_int8", "fp32_test_top1", "log", "provenance"])
        if not d:
            return
        for k, p in d.get("checkpoints", {}).items():
            if k != "last":
                self.add(tag, st, f"checkpoint_{k}", self.ckpt_status(p), p)
        if self.finite(tag, st, "loss_finite", [r["train_loss"] for r in d["log"]] + [d["test_top1_int8"]]):
            self.drop(tag, st, f"torch_qat_{scheme}", d["fp32_test_top1"], d["test_top1_int8"])
            fq, i8 = d.get("test_top1_fakequant"), d["test_top1_int8"]
            if fq is not None and not self.a.smoke:
                gap = abs(fq - i8)
                self.add(tag, st, "fakequant_vs_int8", "PASS" if gap <= 1.0 else "WARN",
                         f"fake-quant {fq:.2f}% vs converted INT8 {i8:.2f}% (|gap| {gap:.2f} pp)", gap, 1.0)

    def export(self, tag):
        d = (self.load("onnx_verification.json") or {}).get(tag)
        if d is None:
            self.add(tag, "export", "file:onnx_verification.json", "FAIL", f"no entry for {tag}")
            return
        V = d["variants"]
        fp32 = V.get("fp32", {})
        for v, r in V.items():
            stt = r.get("status")
            if stt == "failed":
                self.add(tag, "export", f"status_{v}", "WARN", f"export failed: {r.get('error', '')[:160]}")
                continue
            if stt != "ok":
                self.add(tag, "export", f"status_{v}", "INFO", f"{stt} (documented friction point)")
                continue
            if not self.finite(tag, "export", f"finite_{v}", [r.get("onnx_top1"), r.get("max_abs_diff")]):
                continue
            ref = r.get("reference", "")
            same_model = not v.startswith("ptq_ort") and not v.startswith("qat_ort_static")
            if same_model:  # ONNX graph of exactly this PyTorch model
                ag = r["top1_agreement"]
                lo_fail = self.a.agree_fail if not self.a.smoke else 0.0
                st = "PASS" if ag >= self.a.agree_warn else ("WARN" if ag >= lo_fail else "FAIL")
                note = " (smoke: untrained models have many exact logit ties; FAIL disabled)" if self.a.smoke else ""
                self.add(tag, "export", f"agreement_{v}", st, f"ONNX vs {ref} top-1 agreement {ag:.2f}%{note}",
                         ag, self.a.agree_warn)
            else:
                self.drop(tag, "export", v, fp32.get("onnx_top1"), r.get("onnx_top1"))
            if v != "fp32" and r.get("executes_int8") and fp32.get("size_mb"):
                ratio = r["size_mb"] / fp32["size_mb"]
                lo, hi = self.a.size_ratio
                self.add(tag, "export", f"size_ratio_{v}", "PASS" if lo <= ratio <= hi else "WARN",
                         f"INT8 ONNX {r['size_mb']:.2f} MB / FP32 {fp32['size_mb']:.2f} MB = {ratio:.3f}", ratio, [lo, hi])

    def bench(self, tag):
        d = (self.load("benchmark.json") or {}).get(tag)
        if d is None:
            self.add(tag, "bench", "file:benchmark.json", "FAIL", f"no entry for {tag}")
            return
        bad = []
        for v, e in d["variants"].items():
            for k, lat in e["latency"].items():
                med, p90, mn = lat["median_ms"], lat["p90_ms"], lat["min_ms"]
                ci = lat.get("median_ci95_ms", [med, med])
                thr = lat.get("throughput_img_s", 1.0)
                if not (med > 0 and mn > 0 and mn <= med <= p90 and ci[0] <= med <= ci[1] and thr > 0
                        and all(math.isfinite(x) for x in (med, p90, mn))):
                    bad.append(f"{v}/{k}: median {med}, p90 {p90}, min {mn}, ci {ci}")
        self.add(tag, "bench", "latency_stats", "FAIL" if bad else "PASS",
                 f"{len(bad)} inconsistent latency record(s): {bad[:3]}" if bad else "all latency records consistent")
        env = d.get("env_at_run") or {}
        if env.get("ac_power") is False:
            self.add(tag, "bench", "ac_power", "WARN" if not self.a.smoke else "INFO",
                     f"benchmark ran on BATTERY ({env.get('battery_percent')}%, plan {env.get('power_plan')}); "
                     "latencies may be throttled - re-run the bench stage on AC power")
        elif env.get("ac_power") is True:
            self.add(tag, "bench", "ac_power", "PASS", f"AC power, plan {env.get('power_plan')}")

    def sens(self, tag):
        d = self.need(tag, "sens", f"sensitivity_{tag}.json",
                      ["acc_fp32", "schemes", "ranked", "headline_scheme", "max_channel_range_ratio", "n_eval"])
        if d:
            self.finite(tag, "sens", "acc_finite", [d["acc_fp32"]] + [r["acc_int8_all"] for r in d["schemes"].values()])

    def intarith(self, tag):
        d = (self.load("intarith_check.json") or {}).get(tag)
        if d is None:
            self.add(tag, "intarith", "file:intarith_check.json", "FAIL", f"no entry for {tag}")
            return
        thr = self.a.intarith_min
        for s, layers in d["schemes"].items():
            for n, r in layers.items():
                ex = 100 * r["intonly_vs_pytorch_exact_frac"]
                eq7 = r["eq7_expanded_equals_direct"]
                st = "PASS" if ex >= thr and eq7 else ("INFO" if s == "paper" else "WARN")
                lab = known_diag("paper") if (s == "paper" and st != "PASS") else None
                self.add(tag, "intarith", f"exact_{s}_{n}", st, f"integer-only == PyTorch on {ex:.3f}% of outputs "
                         f"(max {r['intonly_vs_pytorch_max_lsb']} LSB), eq7 identity {eq7}", ex, thr, lab)
        for s, ra in (d.get("residual_add") or {}).items():
            sm = ra.get("summary")
            if not sm:
                continue
            ex = 100 * sm["intonly_vs_pytorch_exact_frac"]
            self.add(tag, "intarith", f"residual_add_{s}", "PASS" if ex >= thr else "WARN",
                     f"integer-only residual add == PyTorch on {ex:.3f}% ({sm['n_adds']} adds, max "
                     f"{sm['intonly_vs_pytorch_max_lsb']} LSB)", ex, thr)

    def sat(self, tag):
        d = self.need(tag, "sat", f"saturation_{tag}.json", ["schemes", "fp32_top1", "n_eval"])
        if not d:
            return
        for s, r in d["schemes"].items():
            sm = r["summary"]
            f = 100 * sm["frac_outputs_gt1lsb"]
            msg = (f"{f:.4f}% of conv/linear outputs > 1 LSB off ({sm['n_layers_with_gt1lsb']}/{sm['n_layers']} layers, "
                   f"max {sm['max_lsb']} LSB); top-1 PyTorch {r['acc_int8_pytorch']:.2f}% vs exact kernels "
                   f"{r['acc_int8_exact_kernels']:.2f}%")
            if s == "paper":
                self.add(tag, "sat", f"saturation_{s}", "INFO", msg, f, None, known_diag("paper"))
            else:
                self.add(tag, "sat", f"saturation_{s}", "PASS" if f < 0.1 else "WARN", msg, f, 0.1)

    def bitwidth(self, tag):
        d = self.need(tag, "bitwidth", f"bitwidth_{tag}.json", ["top1", "bits", "fp32_top1", "summary", "headline"])
        if not d:
            return
        vals = [v for g in d["top1"].values() for row in g for v in row]
        if not self.finite(tag, "bitwidth", "finite", vals):
            return
        if self.a.smoke:
            self.add(tag, "bitwidth", "monotone", "SKIP", "smoke run")
            return
        bits = d["bits"]
        worst = 0.0
        for g in d["top1"].values():
            for i in range(len(bits)):
                for j in range(len(bits) - 1):
                    worst = max(worst, g[i][j] - g[i][j + 1], g[j][i] - g[j + 1][i])
        self.add(tag, "bitwidth", "monotone", "PASS" if worst <= self.a.mono_tol else "WARN",
                 f"largest accuracy decrease when one bit width grows: {worst:.2f} pp", worst, self.a.mono_tol)
        ptq = (self.load(f"ptq_{tag}.json") or {})
        pr = ptq.get("schemes", {}).get("paper")
        if pr and 8 in bits and "pertensor" in d["top1"]:
            i8 = bits.index(8)
            bw_drop = d["fp32_top1"] - d["top1"]["pertensor"][i8][i8]
            ptq_drop = ptq["fp32"]["test_top1"] - pr["test_top1"]
            diff = abs(bw_drop - ptq_drop)
            self.add(tag, "bitwidth", "w8a8_vs_ptq_paper", "PASS" if diff <= self.a.bitwidth_tol else "WARN",
                     f"fake-quant W8A8 drop {bw_drop:.2f} pp (val subset) vs real INT8 PTQ paper drop {ptq_drop:.2f} pp "
                     "(test); differences come from the split and from kernel saturation", diff, self.a.bitwidth_tol)

    def final(self, tags):
        # manifest.json is written after this check by run_all.py, so it is not required here
        exp = {"env.json": ["cpu_name", "torch", "onnxruntime"], "stats.json": [], "summary_table.csv": None,
               "benchmark.csv": None}
        for name, keys in exp.items():
            if name.endswith(".csv") or keys is None:
                ok = (self.res / name).exists()
                self.add("_all", "final", f"file:{name}", "PASS" if ok else "FAIL",
                         str(self.res / name) + ("" if ok else " missing"))
            else:
                self.need("_all", "final", name, keys)
        for tag in tags:
            for sub in ("preds", "logits", "qparams"):
                n = len(list((self.res / sub).glob(f"{tag}_*")))
                self.add(tag, "final", f"dir:{sub}", "PASS" if n else "FAIL", f"{n} file(s) in {sub}/")
        figs = ["accuracy_vs_latency", "variant_overview", "model_size", "speedup", "calibration_ablation",
                "training_curves", "saturation"] + [f"{k}_{t}" for t in tags for k in ("sensitivity", "bitwidth")]
        missing = [f for f in figs if not (self.res / "figures" / f"{f}.png").exists()]
        self.add("_all", "final", "figures", "PASS" if not missing else "WARN",
                 f"missing figures: {missing}" if missing else f"{len(figs)} figures present")
        # report placeholders: dry run of fill_numbers into a scratch file (never report/numbers_filled.tex)
        ph = common.ROOT / "report" / "placeholders.json"
        if ph.exists() and not self.a.no_placeholders:
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "numbers_dryrun.tex"
                cp = subprocess.run([sys.executable, str(common.ROOT / "tools" / "fill_numbers.py"), "--results-dir",
                                     str(self.res), "--out", str(out)], capture_output=True, text=True,
                                    encoding="utf-8", errors="replace")
            lines = cp.stdout.splitlines()
            head = next((l for l in lines if l.startswith("[fill_numbers]")), "")
            unresolved = [l.split()[0] for l in lines if l.startswith("  ") and l.strip()]
            st = "FAIL" if cp.returncode else ("PASS" if not unresolved else ("INFO" if self.a.smoke else "WARN"))
            self.add("_all", "final", "report_placeholders", st,
                     (head or cp.stderr[-300:]) + (f"; unresolved: {unresolved[:40]}" if unresolved else ""),
                     len(unresolved), 0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default=None)
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--smoke", action="store_true", help="relax/skip accuracy-based checks (default: read from results)")
    p.add_argument("--arch", nargs="*", default=None, help="architecture tags (default: all found)")
    p.add_argument("--stage", nargs="*", default=None, help=f"subset of {STAGES} or qat_<scheme> (default: all)")
    p.add_argument("--qat-schemes", nargs="*", default=list(common.QAT_SCHEMES))
    p.add_argument("--min-fp32", nargs="*", default=["resnet18=90", "mobilenet_v2=88"])
    p.add_argument("--drop-investigate", type=float, default=5.0)
    p.add_argument("--drop-bug", type=float, default=20.0)
    p.add_argument("--agree-warn", type=float, default=99.0)
    p.add_argument("--agree-fail", type=float, default=95.0)
    p.add_argument("--size-ratio", type=float, nargs=2, default=[0.20, 0.35])
    p.add_argument("--intarith-min", type=float, default=99.0)
    p.add_argument("--bitwidth-tol", type=float, default=3.0)
    p.add_argument("--mono-tol", type=float, default=1.5)
    p.add_argument("--no-placeholders", action="store_true")
    p.add_argument("--results-only", action="store_true",
                   help="re-analysis from results/ alone (e.g. a results-only artifact zip): missing checkpoints -> SKIP")
    p.add_argument("--strict", action="store_true", help="exit code 2 if any FAIL")
    args = p.parse_args()
    smoke_dir = args.smoke or (args.results_dir and Path(args.results_dir).name.endswith("_smoke"))
    args.results_dir = args.results_dir or str(common.ROOT / ("results_smoke" if args.smoke else "results"))
    res = Path(args.results_dir)
    args.ckpt_dir = args.ckpt_dir or str(common.ROOT / ("checkpoints_smoke" if smoke_dir else "checkpoints"))
    if not args.smoke:  # infer from the result files themselves
        args.smoke = any((common.load_json(f, {}) or {}).get("smoke") for f in res.glob("train_fp32_*.json"))
    args.min_fp32 = {k: float(v) for k, v in (x.split("=") for x in args.min_fp32)}
    tags = args.arch or sorted({f.stem[len("train_fp32_"):] for f in res.glob("train_fp32_*.json")} |
                               {f.stem[len("ptq_"):] for f in res.glob("ptq_*.json")})
    stages = args.stage or list(STAGES)
    c = Checker(args)
    for st in stages:
        if st == "final":
            c.final(tags)
            continue
        for tag in tags:
            if st == "qat":
                for s in args.qat_schemes:
                    c.qat(tag, s)
            elif st.startswith("qat_"):
                c.qat(tag, st[4:])
            elif st in ("train", "ptq", "export", "bench", "sens", "intarith", "sat", "bitwidth"):
                getattr(c, st)(tag)
            else:
                raise SystemExit(f"unknown stage {st}")
    # merge into results/sanity.json (replace the rows of the (arch, stage) pairs checked now)
    old = common.load_json(res / "sanity.json", {}) or {}
    done = {(r["arch"], r["stage"]) for r in c.rows}
    rows = [r for r in old.get("checks", []) if (r["arch"], r["stage"]) not in done] + c.rows
    summ = {s: sum(r["status"] == s for r in rows) for s in ("PASS", "WARN", "FAIL", "SKIP", "INFO")}
    by_stage: dict = {}
    order = {"FAIL": 4, "WARN": 3, "INFO": 2, "PASS": 1, "SKIP": 0}
    for r in rows:
        cur = by_stage.setdefault(r["arch"], {}).get(r["stage"], "SKIP")
        if order[r["status"]] > order[cur]:
            by_stage[r["arch"]][r["stage"]] = r["status"]
        else:
            by_stage[r["arch"]].setdefault(r["stage"], cur)
    out = {"updated": common.now_iso(), "results_dir": str(res), "smoke": bool(args.smoke),
           "thresholds": {k: getattr(args, k) for k in ("min_fp32", "drop_investigate", "drop_bug", "agree_warn",
                                                         "agree_fail", "size_ratio", "intarith_min", "bitwidth_tol",
                                                         "mono_tol")},
           "summary": summ, "by_stage": by_stage, "checks": rows}
    common.save_json(out, res / "sanity.json")
    now = {s: sum(r["status"] == s for r in c.rows) for s in ("PASS", "WARN", "FAIL", "SKIP", "INFO")}
    for r in c.rows:
        if r["status"] in ("WARN", "FAIL"):
            print(f"!!! SANITY {r['status']:4s} [{r['arch']}/{r['stage']}] {r['check']}: {r['message']}", flush=True)
    print(f"[sanity] {', '.join(f'{k} {v}' for k, v in now.items())} (this call; stages {stages}, archs {tags}) "
          f"-> {res / 'sanity.json'}")
    if now["FAIL"]:
        print(f"!!! SANITY: {now['FAIL']} HARD FAILURE(S) - fix before trusting or continuing the run")
    sys.exit(2 if (args.strict and now["FAIL"]) else 0)


if __name__ == "__main__":
    main()
