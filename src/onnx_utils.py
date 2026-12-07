"""ONNX / ONNX Runtime helpers shared by export_onnx.py, benchmark.py and sensitivity tooling."""
from __future__ import annotations

import collections
import os
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

INT8_OPS = ("QLinearConv", "QGemm", "QLinearMatMul", "ConvInteger", "MatMulInteger", "QLinearAdd",
            "QLinearGlobalAveragePool", "QLinearConcat", "QLinearMul", "QLinearAveragePool")


def export_torch(model: torch.nn.Module, path: str | Path, opset: int = 17, dynamic: bool = True) -> None:
    """TorchScript-based exporter (dynamo=False; onnxscript is not installed in this environment)."""
    model = model.cpu().eval()
    dummy = torch.randn(1, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    axes = {"input": {0: "batch"}, "logits": {0: "batch"}} if dynamic else None
    with torch.no_grad():
        torch.onnx.export(model, dummy, str(path), export_params=True, opset_version=opset, do_constant_folding=True,
                          input_names=["input"], output_names=["logits"], dynamic_axes=axes, dynamo=False)
    onnx.checker.check_model(onnx.load(str(path)))


def session(path: str | Path, threads: int | None = None, opt_level: str = "ORT_ENABLE_ALL",
            optimized_path: str | Path | None = None) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = getattr(ort.GraphOptimizationLevel, opt_level)
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if threads is not None:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
    if optimized_path is not None:
        so.optimized_model_filepath = str(optimized_path)
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def ort_logits(sess: ort.InferenceSession, x: torch.Tensor | np.ndarray, batch_size: int = 256) -> np.ndarray:
    name = sess.get_inputs()[0].name
    x = x.numpy() if isinstance(x, torch.Tensor) else x
    outs = [sess.run(None, {name: np.ascontiguousarray(x[i:i + batch_size], dtype=np.float32)})[0]
            for i in range(0, len(x), batch_size)]
    return np.concatenate(outs)


def op_counts(path: str | Path) -> dict:
    return dict(collections.Counter(n.op_type for n in onnx.load(str(path)).graph.node))


def optimized_op_counts(path: str | Path) -> dict:
    """Op histogram of the graph ORT actually executes (after ORT_ENABLE_ALL fusions on CPU EP).

    QLinearConv / QGemm / QLinearAdd in this histogram prove that INT8 kernels run; float ``Conv``
    nodes surrounded by Q/DQ mean the model is only *simulating* quantization in FP32.
    """
    fd, tmp = tempfile.mkstemp(suffix="_opt.onnx")
    os.close(fd)
    try:
        session(path, optimized_path=tmp)
        return op_counts(tmp)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def int8_summary(counts: dict) -> dict:
    n_int8 = sum(v for k, v in counts.items() if k in INT8_OPS)
    return {"int8_kernel_nodes": n_int8, "float_conv_nodes": counts.get("Conv", 0),
            "float_gemm_nodes": counts.get("Gemm", 0) + counts.get("MatMul", 0),
            "qdq_nodes": counts.get("QuantizeLinear", 0) + counts.get("DequantizeLinear", 0),
            "executes_int8": n_int8 > 0 and counts.get("Conv", 0) == 0}


def compare_logits(onnx_logits: np.ndarray, ref_logits: np.ndarray, labels: np.ndarray) -> dict:
    diff = np.abs(onnx_logits - ref_logits)
    return {"max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
            "top1_agreement": float((onnx_logits.argmax(1) == ref_logits.argmax(1)).mean() * 100.0),
            "onnx_top1": float((onnx_logits.argmax(1) == labels).mean() * 100.0),
            "ref_top1": float((ref_logits.argmax(1) == labels).mean() * 100.0)}
