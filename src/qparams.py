"""Dump the quantization parameters of every INT8 model so they can be analysed without the checkpoints.

results/qparams/<tag>_<variant>.json   per-layer summary (readable)
results/qparams/<tag>_<variant>.npz    full arrays (per-channel scales / zero-points, int32-able biases, ...)

PyTorch INT8 models (``torch_ptq_<scheme>``, ``torch_qat_<scheme>``), per quantized module:
    type, output scale / zero_point, weight dtype and qscheme, weight scale / zero_point (scalar for
    per-tensor; min / median / max summary + full array in the .npz for per-channel), int8 range actually
    used by the weights (int_repr min / max), |bias| max.
Observers (PTQ: the calibrated prepared model; QAT: the fake-quant model), per activation_post_process:
    observer type, dtype, qscheme, quant_min / quant_max, observed min_val / max_val, resulting scale / zero_point.
ONNX QDQ models (``<variant>`` names from export_onnx.py): every QuantizeLinear / DequantizeLinear whose scale
    is an initializer: quantized tensor name, op, scale, zero_point (+ dtype), axis.

npz keys are "<module or tensor name>|<field>" (e.g. "layer1.0.conv1|weight_scale").
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.ao.nn.quantized as nnq
import torch.ao.quantization as tq

import common


def _summ(a: np.ndarray) -> dict:
    a = np.asarray(a, dtype=np.float64).ravel()
    return {"n": int(a.size), "min": float(a.min()), "median": float(np.median(a)), "max": float(a.max())}


def torch_qparams(q: torch.nn.Module, observers: torch.nn.Module | None = None) -> tuple[dict, dict]:
    layers, arrays = {}, {}
    for name, m in q.named_modules():
        if isinstance(m, (nnq.Conv2d, nnq.Linear)):  # includes ConvReLU2d / LinearReLU
            w = m.weight()
            wi = w.int_repr()
            rec = {"type": type(m).__name__, "out_scale": float(m.scale), "out_zero_point": int(m.zero_point),
                   "weight_dtype": str(w.dtype), "weight_qscheme": str(w.qscheme()),
                   "weight_int_min": int(wi.min()), "weight_int_max": int(wi.max()), "weight_shape": list(w.shape)}
            if w.qscheme() in (torch.per_channel_affine, torch.per_channel_symmetric):
                sc = w.q_per_channel_scales().numpy()
                zp = w.q_per_channel_zero_points().numpy()
                rec["weight_scale"], rec["weight_zero_point"] = _summ(sc), _summ(zp)
                arrays[f"{name}|weight_scale"], arrays[f"{name}|weight_zero_point"] = sc, zp
            else:
                rec["weight_scale"], rec["weight_zero_point"] = float(w.q_scale()), int(w.q_zero_point())
            b = m.bias()
            if b is not None:
                arrays[f"{name}|bias"] = b.detach().numpy()
                rec["bias_abs_max"] = float(b.detach().abs().max())
            layers[name] = rec
        elif isinstance(m, nnq.Quantize):
            layers[name] = {"type": "Quantize", "out_scale": float(m.scale), "out_zero_point": int(m.zero_point),
                            "dtype": str(m.dtype)}
        elif isinstance(m, nnq.QFunctional):
            layers[name] = {"type": "QFunctional", "out_scale": float(m.scale), "out_zero_point": int(m.zero_point)}
    obs = {}
    if observers is not None:
        for name, m in observers.named_modules():
            if name.endswith("activation_post_process") and "." in name and isinstance(
                    observers.get_submodule(name.rsplit(".", 1)[0]), tq.FakeQuantizeBase):
                continue  # inner observer of a FakeQuantize: reported through its parent
            if not isinstance(m, (tq.ObserverBase, tq.FakeQuantizeBase)):
                continue
            inner = m.activation_post_process if isinstance(m, tq.FakeQuantizeBase) else m
            rec = {"type": type(m).__name__, "observer": type(inner).__name__, "dtype": str(getattr(inner, "dtype", "")),
                   "qscheme": str(getattr(inner, "qscheme", "")), "quant_min": getattr(inner, "quant_min", None),
                   "quant_max": getattr(inner, "quant_max", None),
                   "reduce_range": bool(getattr(inner, "reduce_range", False))}
            mn, mx = getattr(inner, "min_val", None), getattr(inner, "max_val", None)
            if isinstance(mn, torch.Tensor) and mn.numel() > 0:
                if mn.numel() == 1:
                    rec["min_val"], rec["max_val"] = float(mn), float(mx)
                else:
                    rec["min_val"], rec["max_val"] = _summ(mn.numpy()), _summ(mx.numpy())
                    arrays[f"{name}|min_val"], arrays[f"{name}|max_val"] = mn.numpy(), mx.numpy()
                try:
                    s, z = (m.scale, m.zero_point) if isinstance(m, tq.FakeQuantizeBase) else inner.calculate_qparams()
                    s, z = s.detach().numpy().ravel(), z.detach().numpy().ravel()
                    rec["scale"] = float(s[0]) if s.size == 1 else _summ(s)
                    rec["zero_point"] = int(z[0]) if z.size == 1 else _summ(z)
                except Exception as e:  # noqa: BLE001
                    rec["qparams_error"] = f"{type(e).__name__}: {e}"
            obs[name] = rec
    return {"kind": "pytorch", "n_layers": len(layers), "layers": layers, "observers": obs}, arrays


def onnx_qparams(path: str | Path) -> tuple[dict, dict]:
    import onnx
    from onnx import numpy_helper
    g = onnx.load(str(path)).graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    consts = {}
    for n in g.node:  # Constant nodes (TorchScript exporter emits scalars this way)
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    consts[n.output[0]] = numpy_helper.to_array(a.t)
    val = {**consts, **init}
    tensors, arrays = {}, {}
    for n in g.node:
        if n.op_type not in ("QuantizeLinear", "DequantizeLinear") or len(n.input) < 2 or n.input[1] not in val:
            continue
        x = n.input[0]
        key = f"{x}|{n.op_type}"
        if key in tensors:
            continue
        s = np.asarray(val[n.input[1]])
        z = np.asarray(val[n.input[2]]) if len(n.input) > 2 and n.input[2] in val else np.zeros_like(s, dtype=np.uint8)
        axis = next((a.i for a in n.attribute if a.name == "axis"), None)
        rec = {"op": n.op_type, "tensor": x, "zp_dtype": str(z.dtype), "is_initializer_input": x in init}
        if s.size == 1:
            rec["scale"], rec["zero_point"] = float(s.ravel()[0]), int(z.ravel()[0])
        else:
            rec["scale"], rec["zero_point"], rec["axis"] = _summ(s), _summ(z), axis
            arrays[f"{key}|scale"], arrays[f"{key}|zero_point"] = s, z
        tensors[key] = rec
    return {"kind": "onnx_qdq", "onnx_path": str(path), "n_qdq": len(tensors), "tensors": tensors}, arrays


def save(results_dir: str | Path, tag: str, variant: str, info: dict, arrays: dict, extra: dict | None = None) -> Path:
    d = Path(results_dir) / "qparams"
    d.mkdir(parents=True, exist_ok=True)
    info = {"arch": tag, "variant": variant, **(extra or {}), **info}
    common.save_json(info, d / f"{tag}_{variant}.json")
    np.savez_compressed(d / f"{tag}_{variant}.npz", **{k: np.asarray(v) for k, v in arrays.items()})
    return d / f"{tag}_{variant}.json"


def save_torch(results_dir, tag, variant, q, observers=None, extra=None) -> Path:
    info, arrays = torch_qparams(q, observers)
    return save(results_dir, tag, variant, info, arrays, extra)


def save_onnx(results_dir, tag, variant, path, extra=None) -> Path:
    info, arrays = onnx_qparams(path)
    return save(results_dir, tag, variant, info, arrays, extra)
