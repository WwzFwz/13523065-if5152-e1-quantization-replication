"""Stage 4 - export every variant to ONNX (opset 17, dynamic batch) and verify against PyTorch.

Variants written to checkpoints/onnx/{arch}_{variant}.onnx
    fp32                       FP32 model (TorchScript exporter, dynamo=False)
    ptq_ort_perchannel         ORT quantize_static, QDQ, U8 activations / S8 weights, per-channel weights
    ptq_ort_pertensor          same, per-tensor weights
    ptq_ort_perchannel_rr      same as ptq_ort_perchannel with reduce_range=True (AVX2 saturation diagnostic)
    ptq_torch_{scheme}         PyTorch eager PTQ INT8 model exported as QDQ (PyTorch's own scales/zero-points)
    qat_torch_{scheme}         PyTorch QAT model *after convert()* exported as QDQ (learned QAT ranges)
    qat_fakequant_{scheme}     QAT fake-quant (prepared, not converted) graph -> QuantizeLinear/DequantizeLinear
    qat_ort_static_{scheme}    FALLBACK/CONTROL: ORT quantize_static applied to the BN-folded QAT float weights
                               (QAT-learned ranges discarded, re-calibrated by ORT MinMax)

For the ``paper`` scheme only ptq_torch_paper and qat_torch_paper are produced (the fake-quant / ORT-static
controls add nothing scheme-specific). Every exported INT8 graph's scales / zero-points are dumped to
results/qparams/{arch}_{variant}.json/.npz.

The naive export of the prepared QAT model (with FusedMovingAvgObsFakeQuantize) is also attempted and its
exact error is logged to results/errors/ (expected failure, documented friction point).

Verification (results/onnx_verification.json, keyed by arch): max/mean |logit diff|, top-1 agreement over the
test set vs the PyTorch counterpart, ONNX test top-1, and the op histogram ORT executes after graph
optimisation (proves whether INT8 kernels such as QLinearConv are actually used).

Example:
    python src/export_onnx.py --arch resnet18
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

import common
import onnx_utils as ou
import qparams
from data import calibration_batches, get_eval_splits, predict_logits
from models import load_fp32, load_int8, load_qat_fq, qat_to_float_folded, swap_fake_quant_for_export


class BatchReader(CalibrationDataReader):
    def __init__(self, batches, input_name: str = "input"):
        self.data = [{input_name: b.numpy().astype(np.float32)} for b in batches]
        self.it = iter(self.data)

    def get_next(self):
        return next(self.it, None)

    def rewind(self):
        self.it = iter(self.data)


def ort_quantize_static(fp32_onnx: Path, out: Path, batches, per_channel: bool, reduce_range: bool = False,
                        method: str = "minmax") -> None:
    pre = out.with_name(out.stem + "_pre.onnx")
    quant_pre_process(str(fp32_onnx), str(pre), skip_symbolic_shape=False)
    calib = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
             "percentile": CalibrationMethod.Percentile}[method]
    quantize_static(str(pre), str(out), BatchReader(batches), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=per_channel,
                    reduce_range=reduce_range, calibrate_method=calib)
    pre.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(p)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--calib-batches", type=int, default=None, help="default 16 (2 with --smoke); same images as ptq.py")
    p.add_argument("--calib-batch-size", type=int, default=32)
    p.add_argument("--ort-calib-method", choices=("minmax", "entropy", "percentile"), default="minmax")
    p.add_argument("--ptq-schemes", nargs="*", default=["perchannel", "pertensor", "paper"])
    p.add_argument("--qat-schemes", nargs="*", default=["perchannel", "pertensor", "paper"])
    p.add_argument("--control-schemes", nargs="*", default=["perchannel", "pertensor"],
                   help="QAT schemes that also get the qat_fq_raw / qat_fakequant / qat_ort_static controls")
    p.add_argument("--no-rr-variant", action="store_true", help="skip the reduce_range ORT diagnostic variant")
    p.add_argument("--engine", default="x86")
    args = p.parse_args()
    if args.calib_batches is None:
        args.calib_batches = 2 if args.smoke else 16
    args = common.finalize_args(args)
    tag = common.arch_tag(args)
    common.print_header(f"[export_onnx] {tag}", args)
    common.seed_everything(args.seed)
    engine = common.set_quant_engine(args.engine)
    ckpt_dir, res_dir = Path(args.ckpt_dir), Path(args.results_dir)
    onnx_dir = ckpt_dir / "onnx"
    val, test = get_eval_splits(args.data_dir, args.val_subset, args.test_subset)
    labels = test.y.numpy()
    batches = calibration_batches(val, args.calib_batches, args.calib_batch_size)
    bs = args.eval_batch_size
    ver: dict = {}
    ref_cache: dict = {}

    def ref(name, model_fn):
        if name not in ref_cache:
            ref_cache[name] = predict_logits(model_fn(), test, "cpu", bs).numpy()
        return ref_cache[name]

    def verify(variant, path, ref_name, model_fn, extra=None):
        t0 = time.perf_counter()
        sess = ou.session(path)
        logits = ou.ort_logits(sess, test.x, bs)
        rec = {"status": "ok", "onnx_path": str(path), "size_mb": common.file_size_mb(path), "reference": ref_name}
        rec.update(ou.compare_logits(logits, ref(ref_name, model_fn), labels))
        rec["agreement_vs_fp32"] = float((logits.argmax(1) == ref("torch_fp32", fp32_fn).argmax(1)).mean() * 100)
        rec["preds_path"] = str(common.save_preds(res_dir, tag, variant, logits, labels))
        counts = ou.optimized_op_counts(path)
        rec["ort_optimized_ops"] = counts
        rec.update(ou.int8_summary(counts))
        rec["verify_time_s"] = time.perf_counter() - t0
        if extra:
            rec.update(extra)
        if variant != "fp32":
            try:
                rec["qparams_path"] = str(qparams.save_onnx(res_dir, tag, variant, path))
            except Exception as e:  # noqa: BLE001
                common.log_error(res_dir, f"{tag}_{variant}_qparams", e)
        ver[variant] = rec
        print(f"  {variant:28s} top1 {rec['onnx_top1']:6.2f}% | vs {ref_name}: max|d| {rec['max_abs_diff']:.4g} "
              f"agree {rec['top1_agreement']:.2f}% | int8 nodes {rec['int8_kernel_nodes']} float Conv "
              f"{rec['float_conv_nodes']} | {rec['size_mb']:.2f} MB", flush=True)

    def attempt(variant, fn):
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - every failure is logged with its exact text
            log = common.log_error(res_dir, f"{tag}_{variant}_export", e)
            ver[variant] = {"status": "failed", "error": f"{type(e).__name__}: {str(e)[:500]}", "error_log": str(log)}
            print(f"  {variant:28s} FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)

    fp32_ckpt = ckpt_dir / f"{tag}_fp32.pth"
    fp32_fn = lambda: load_fp32(fp32_ckpt, args.arch, args.act)  # noqa: E731
    fp32_onnx = onnx_dir / f"{tag}_fp32.onnx"

    # (a) FP32 -------------------------------------------------------------------------------------
    def _fp32():
        ou.export_torch(fp32_fn(), fp32_onnx, args.opset)
        verify("fp32", fp32_onnx, "torch_fp32", fp32_fn)
    attempt("fp32", _fp32)

    # (b) ORT static PTQ ----------------------------------------------------------------------------
    ort_variants = [("ptq_ort_perchannel", True, False, "perchannel"), ("ptq_ort_pertensor", False, False, "pertensor")]
    if not args.no_rr_variant:
        ort_variants.append(("ptq_ort_perchannel_rr", True, True, "perchannel"))
    for variant, pc, rr, scheme in ort_variants:
        def _ort(variant=variant, pc=pc, rr=rr, scheme=scheme):
            out = onnx_dir / f"{tag}_{variant}.onnx"
            t0 = time.perf_counter()
            ort_quantize_static(fp32_onnx, out, batches, per_channel=pc, reduce_range=rr, method=args.ort_calib_method)
            # ORT defaults for QInt8 weights: WeightSymmetric=True (zero-point 0), ActivationSymmetric=False;
            # reduce_range=True means 7-bit *weights* in ORT (PyTorch's reduce_range means 7-bit activations)
            extra = {"quantize_time_s": time.perf_counter() - t0, "per_channel": pc, "reduce_range": rr,
                     "weight_symmetric": True, "activation_symmetric": False,
                     "calib_method": args.ort_calib_method, "calib_images": sum(len(b) for b in batches)}
            # compare against the source FP32 model; the cross-framework comparison with PyTorch PTQ is extra
            verify(variant, out, "torch_fp32", fp32_fn, extra)
            tp = ckpt_dir / f"{tag}_ptq_{scheme}_int8.pth"
            if tp.exists():
                torch_q = ref(f"torch_ptq_{scheme}", lambda: load_int8(tp, args.arch, args.act, scheme, "ptq"))
                ol = ou.ort_logits(ou.session(out), test.x, bs)
                ver[variant]["agreement_vs_torch_ptq_same_scheme"] = float((ol.argmax(1) == torch_q.argmax(1)).mean() * 100)
        attempt(variant, _ort)

    # (b2) PyTorch PTQ INT8 -> ONNX QDQ --------------------------------------------------------------
    for scheme in args.ptq_schemes:
        tp = ckpt_dir / f"{tag}_ptq_{scheme}_int8.pth"
        if not tp.exists():
            continue
        def _tptq(scheme=scheme, tp=tp):
            fn = lambda: load_int8(tp, args.arch, args.act, scheme, "ptq")  # noqa: E731
            out = onnx_dir / f"{tag}_ptq_torch_{scheme}.onnx"
            ou.export_torch(fn(), out, args.opset)
            verify(f"ptq_torch_{scheme}", out, f"torch_ptq_{scheme}", fn)
        attempt(f"ptq_torch_{scheme}", _tptq)

    # (c) QAT ------------------------------------------------------------------------------------------
    for scheme in args.qat_schemes:
        fq_p = ckpt_dir / f"{tag}_qat_{scheme}_fq.pth"
        i8_p = ckpt_dir / f"{tag}_qat_{scheme}_int8.pth"
        if not (fq_p.exists() and i8_p.exists()):
            print(f"  (no QAT checkpoints for scheme {scheme}; skipped)")
            continue
        fq_fn = lambda fq_p=fq_p, scheme=scheme: load_qat_fq(fq_p, args.arch, args.act, scheme)  # noqa: E731
        i8_fn = lambda i8_p=i8_p, scheme=scheme: load_int8(i8_p, args.arch, args.act, scheme, "qat")  # noqa: E731

        # c1: converted QAT INT8 -> QDQ (primary QAT ONNX model)
        def _qt(scheme=scheme, i8_fn=i8_fn):
            out = onnx_dir / f"{tag}_qat_torch_{scheme}.onnx"
            ou.export_torch(i8_fn(), out, args.opset)
            verify(f"qat_torch_{scheme}", out, f"torch_qat_{scheme}", i8_fn)
        attempt(f"qat_torch_{scheme}", _qt)
        if scheme not in args.control_schemes:
            continue

        # c0: naive export of the prepared fake-quant model, exactly as produced by prepare_qat (expected to fail)
        raw = onnx_dir / f"{tag}_qat_{scheme}_fq_raw.onnx"
        try:
            ou.export_torch(fq_fn(), raw, args.opset)
            ver[f"qat_fq_raw_{scheme}"] = {"status": "ok_unexpected", "onnx_path": str(raw)}
        except Exception as e:  # noqa: BLE001
            log = common.log_error(res_dir, f"{tag}_qat_fq_raw_{scheme}_export", e,
                                   text="Naive torch.onnx.export(dynamo=False) of the prepared QAT model "
                                        "(eval mode, CPU, observers disabled, opset %d)." % args.opset)
            ver[f"qat_fq_raw_{scheme}"] = {"status": "failed_expected", "error": f"{type(e).__name__}: {str(e)[:500]}",
                                           "error_log": str(log)}
            print(f"  qat_fq_raw_{scheme:18s} failed as expected: {type(e).__name__}: {str(e)[:120]}")
            raw.unlink(missing_ok=True)

        # c2: fake-quant graph with export-friendly FakeQuantize (BN folding stays in-graph)
        def _qfq(scheme=scheme, fq_fn=fq_fn):
            out = onnx_dir / f"{tag}_qat_fakequant_{scheme}.onnx"
            ou.export_torch(swap_fake_quant_for_export(fq_fn()), out, args.opset)
            verify(f"qat_fakequant_{scheme}", out, f"torch_qat_fq_{scheme}", fq_fn)
        attempt(f"qat_fakequant_{scheme}", _qfq)

        # c3: fallback / control - ORT static quantization of the QAT float (BN-folded) weights
        def _qst(scheme=scheme, fq_fn=fq_fn, i8_fn=i8_fn):
            flt = onnx_dir / f"{tag}_qat_{scheme}_float.onnx"
            ou.export_torch(qat_to_float_folded(fq_fn()), flt, args.opset)
            out = onnx_dir / f"{tag}_qat_ort_static_{scheme}.onnx"
            ort_quantize_static(flt, out, batches, per_channel=(scheme == "perchannel"), method=args.ort_calib_method)
            verify(f"qat_ort_static_{scheme}", out, f"torch_qat_{scheme}", i8_fn,
                   {"label": "fallback/control: ORT quantize_static on QAT float weights (QAT ranges discarded)"})
            flt.unlink(missing_ok=True)
        attempt(f"qat_ort_static_{scheme}", _qst)

    common.update_json(res_dir / "onnx_verification.json", tag,
                       {"opset": args.opset, "engine": engine, "n_test": len(test), "variants": ver,
                        "smoke": args.smoke, "provenance": common.provenance(args)})
    print(f"[export_onnx] wrote {res_dir / 'onnx_verification.json'} ({len(ver)} entries for {tag})")


if __name__ == "__main__":
    main()
