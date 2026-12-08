"""CIFAR-10 variants of torchvision's *quantizable* ResNet-18 / MobileNetV2 + quantization helpers.

torchvision.models.quantization models already contain QuantStub/DeQuantStub, FloatFunctional
skip-adds and a ``fuse_model()`` method, so eager-mode PTQ and QAT work without editing forward().

CIFAR adaptations (32x32 inputs)
--------------------------------
* ResNet-18: conv1 = 3x3, stride 1, padding 1 (instead of 7x7/2) and maxpool -> Identity.
  Feature maps: 32 -> 32 (layer1) -> 16 -> 8 -> 4 (layer4), then global average pooling.
* MobileNetV2: features[0] (first 3x3 conv) stride 2 -> 1, and the 2nd inverted-residual stage
  (t=6, c=24, n=2) stride 2 -> 1. Total down-sampling 32x -> 8x, last feature map 4x4
  (same as the widely used CIFAR MobileNetV2 of kuangliu/pytorch-cifar). Width multiplier 1.0.
* MobileNetV2 activation: torchvision's quantizable builder replaces ReLU6 by ReLU because eager
  mode cannot fuse Conv+BN+ReLU6. ``act="relu6"`` keeps ReLU6 (paper setting): Conv+BN are fused and
  ReLU6 is quantized as a separate op (nnq.ReLU6).

Quantization schemes (``scheme``)
---------------------------------
* ``perchannel``    : PyTorch x86 default - HistogramObserver activations (quint8, affine),
                      per-channel symmetric qint8 weights.
* ``pertensor``     : paper-faithful (Jacob et al. 2018: one scale/zero-point per layer, ranges from
                      min/max) - MinMaxObserver activations, per-tensor *affine* qint8 weights.
* ``pertensor_hist``: HistogramObserver activations + per-tensor affine weights; differs from
                      ``perchannel`` only in weight granularity (isolates that factor).
* ``paper``         : the paper's exact ranges - per-tensor affine everywhere, MinMax ranges, activations
                      full 8-bit uint8 [0, 255] (reduce_range=False) and weights restricted to [-127, 127]
                      (Sec. 3.1 / Appendix B: the int8 weight value -128 is never used).
On x86/fbgemm the activation observers of perchannel/pertensor/pertensor_hist use reduce_range=True (7-bit
activations) because fbgemm's AVX2 u8*s8 kernels (vpmaddubsw) add pairs of u8*s8 products in int16 and can
saturate on CPUs without VNNI (255*128*2 = 65280 > 32767; with 7-bit activations 127*128*2 = 32512 fits).
``paper`` deliberately keeps full-range activations; src/saturation_check.py measures what that costs.
"""
from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.ao.nn.intrinsic as nni
import torch.ao.quantization as tq
from torch.ao.quantization import (FusedMovingAvgObsFakeQuantize, HistogramObserver, MinMaxObserver,
                                   MovingAverageMinMaxObserver, QConfig)
from torchvision.models import quantization as tvq
from torchvision.models.quantization.mobilenetv2 import QuantizableInvertedResidual, QuantizableMobileNetV2
from torchvision.ops.misc import Conv2dNormActivation

CIFAR_MBV2_SETTING = [
    # t, c, n, s
    [1, 16, 1, 1],
    [6, 24, 2, 1],  # ImageNet: stride 2  -> CIFAR: stride 1
    [6, 32, 3, 2],
    [6, 64, 4, 2],
    [6, 96, 3, 1],
    [6, 160, 3, 2],
    [6, 320, 1, 1],
]


class QuantizableMobileNetV2ReLU6(QuantizableMobileNetV2):
    """MobileNetV2 keeping ReLU6: fuse Conv+BN only; ReLU6 stays a separate (quantizable) module."""

    def fuse_model(self, is_qat: bool | None = None) -> None:
        if is_qat is None:
            is_qat = self.training
        fuse = tq.fuse_modules_qat if is_qat else tq.fuse_modules
        for m in self.modules():
            if type(m) is Conv2dNormActivation:
                fuse(m, ["0", "1"], inplace=True)
            if type(m) is QuantizableInvertedResidual:
                m.fuse_model(is_qat)


def build_model(arch: str, act: str = "relu", num_classes: int = 10) -> nn.Module:
    if arch == "resnet18":
        m = tvq.resnet18(weights=None, quantize=False, num_classes=num_classes)
        m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        nn.init.kaiming_normal_(m.conv1.weight, mode="fan_out", nonlinearity="relu")
        m.maxpool = nn.Identity()
        return m
    if arch == "mobilenet_v2":
        if act == "relu6":
            m = QuantizableMobileNetV2ReLU6(num_classes=num_classes, block=QuantizableInvertedResidual,
                                            inverted_residual_setting=CIFAR_MBV2_SETTING)
        else:
            m = tvq.mobilenet_v2(weights=None, quantize=False, num_classes=num_classes,
                                 inverted_residual_setting=CIFAR_MBV2_SETTING)  # ReLU6 -> ReLU inside
        m.features[0][0].stride = (1, 1)
        return m
    raise ValueError(arch)


# --------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------
def save_checkpoint(path: str | Path, model: nn.Module, **meta) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), **meta}, path)


def load_state(path: str | Path) -> dict:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    return obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj


def load_fp32(path: str | Path, arch: str, act: str = "relu") -> nn.Module:
    m = build_model(arch, act)
    m.load_state_dict(load_state(path))
    return m.eval()


# --------------------------------------------------------------------------------------
# QConfigs
# --------------------------------------------------------------------------------------
def _reduce_range() -> bool:
    return torch.backends.quantized.engine in ("x86", "fbgemm", "onednn")


def ptq_qconfig(scheme: str) -> QConfig:
    rr = _reduce_range()
    if scheme == "perchannel":
        return tq.get_default_qconfig(torch.backends.quantized.engine)
    w_pt = MinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_tensor_affine)
    if scheme == "pertensor":
        return QConfig(activation=MinMaxObserver.with_args(dtype=torch.quint8, qscheme=torch.per_tensor_affine,
                                                           reduce_range=rr), weight=w_pt)
    if scheme == "pertensor_hist":
        return QConfig(activation=HistogramObserver.with_args(reduce_range=rr), weight=w_pt)
    if scheme == "paper":
        return QConfig(activation=MinMaxObserver.with_args(dtype=torch.quint8, qscheme=torch.per_tensor_affine,
                                                           reduce_range=False),
                       weight=MinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_tensor_affine,
                                                       quant_min=-127, quant_max=127))
    raise ValueError(scheme)


def qat_qconfig(scheme: str) -> QConfig:
    rr = _reduce_range()
    if scheme == "perchannel":
        return tq.get_default_qat_qconfig(torch.backends.quantized.engine)  # version=1 (fused FQ)
    if scheme == "pertensor":
        act = FusedMovingAvgObsFakeQuantize.with_args(observer=MovingAverageMinMaxObserver, quant_min=0,
                                                      quant_max=255, dtype=torch.quint8, reduce_range=rr)
        wt = FusedMovingAvgObsFakeQuantize.with_args(observer=MovingAverageMinMaxObserver, quant_min=-128,
                                                     quant_max=127, dtype=torch.qint8,
                                                     qscheme=torch.per_tensor_affine)
        return QConfig(activation=act, weight=wt)
    if scheme == "paper":  # same ranges as the PTQ "paper" scheme: uint8 [0,255] activations, weights [-127,127]
        act = FusedMovingAvgObsFakeQuantize.with_args(observer=MovingAverageMinMaxObserver, quant_min=0,
                                                      quant_max=255, dtype=torch.quint8, reduce_range=False)
        wt = FusedMovingAvgObsFakeQuantize.with_args(observer=MovingAverageMinMaxObserver, quant_min=-127,
                                                     quant_max=127, dtype=torch.qint8,
                                                     qscheme=torch.per_tensor_affine)
        return QConfig(activation=act, weight=wt)
    raise ValueError(f"QAT scheme {scheme} not supported (use perchannel|pertensor|paper)")


# --------------------------------------------------------------------------------------
# PTQ / QAT plumbing
# --------------------------------------------------------------------------------------
def fused_float(model: nn.Module) -> nn.Module:
    """Eval-mode Conv+BN(+ReLU) fusion (BN folded into conv weights). Returns a copy."""
    m = copy.deepcopy(model).cpu().eval()
    m.fuse_model(is_qat=False)
    return m


def prepare_ptq(model: nn.Module, scheme: str) -> nn.Module:
    m = fused_float(model)
    m.qconfig = ptq_qconfig(scheme)
    tq.prepare(m, inplace=True)
    return m


@torch.no_grad()
def calibrate(prepared: nn.Module, batches) -> None:
    prepared.eval()
    for xb in batches:
        prepared(xb)


def convert_int8(prepared: nn.Module) -> nn.Module:
    return tq.convert(copy.deepcopy(prepared).cpu().eval(), inplace=False)


def ptq_int8_skeleton(arch: str, act: str, scheme: str) -> nn.Module:
    """Empty converted INT8 model with the right module types; load an INT8 state_dict into it."""
    m = prepare_ptq(build_model(arch, act), scheme)
    m(torch.zeros(1, 3, 32, 32))  # give observers a range so convert() does not warn
    return tq.convert(m, inplace=False)


def prepare_qat_model(model: nn.Module, scheme: str) -> nn.Module:
    m = copy.deepcopy(model).cpu().train()
    m.fuse_model(is_qat=True)
    m.qconfig = qat_qconfig(scheme)
    tq.prepare_qat(m, inplace=True)
    return m


def qat_fq_skeleton(arch: str, act: str, scheme: str) -> nn.Module:
    return prepare_qat_model(build_model(arch, act), scheme)


def qat_int8_skeleton(arch: str, act: str, scheme: str) -> nn.Module:
    m = qat_fq_skeleton(arch, act, scheme).eval()
    m(torch.zeros(1, 3, 32, 32))
    return tq.convert(m, inplace=False)


def load_int8(path: str | Path, arch: str, act: str, scheme: str, kind: str = "ptq") -> nn.Module:
    m = ptq_int8_skeleton(arch, act, scheme) if kind == "ptq" else qat_int8_skeleton(arch, act, scheme)
    m.load_state_dict(load_state(path))
    return m.eval()


def load_qat_fq(path: str | Path, arch: str, act: str, scheme: str) -> nn.Module:
    m = qat_fq_skeleton(arch, act, scheme)
    m.load_state_dict(load_state(path))
    m.eval()
    m.apply(tq.disable_observer)
    return m


def qat_to_float_folded(qat_model: nn.Module) -> nn.Module:
    """QAT-fine-tuned weights as a *float* model with BN folded (QAT modules -> ``to_float()``).

    Fake-quant modules are dropped; QuantStub/DeQuantStub become identities. Used for the
    ``qat_ort_static`` fallback (ORT quantize_static on the QAT float weights) and for reporting
    the float accuracy of QAT weights.
    """
    m = copy.deepcopy(qat_model).cpu().eval()

    def _swap(parent: nn.Module):
        for name, child in list(parent.named_children()):
            if hasattr(child, "to_float") and hasattr(child, "weight_fake_quant"):
                setattr(parent, name, child.to_float())
            else:
                _swap(child)
    _swap(m)
    # remove remaining observers / fake-quant (QuantStub, FloatFunctional, ReLU6 ...)
    for mod in m.modules():
        if hasattr(mod, "activation_post_process"):
            mod.activation_post_process = nn.Identity()
        mod._forward_hooks.clear()
        mod._forward_pre_hooks.clear()
    return m.eval()


QUANT_LEAF_TYPES = (nn.Conv2d, nni.ConvReLU2d, nn.Linear)


def quant_layer_names(fused: nn.Module) -> list[str]:
    """Names of quantizable compute layers (conv / conv+relu / linear) in a fused float model."""
    names = []
    for n, m in fused.named_modules():
        if isinstance(m, QUANT_LEAF_TYPES):
            # skip the inner Conv2d of an intrinsic ConvReLU2d
            parent = n.rsplit(".", 1)[0] if "." in n else ""
            if parent and isinstance(fused.get_submodule(parent), nni.ConvReLU2d):
                continue
            names.append(n)
    return names


def conv_of(m: nn.Module) -> nn.Module:
    return m[0] if isinstance(m, nni.ConvReLU2d) else m


def layer_kind(m: nn.Module) -> str:
    c = conv_of(m)
    if isinstance(c, nn.Linear):
        return "linear"
    if c.groups > 1 and c.groups == c.in_channels:
        return "depthwise"
    if c.kernel_size == (1, 1):
        return "pointwise"
    return "conv"


# --------------------------------------------------------------------------------------
# ONNX export helper for the QAT fake-quant graph
# --------------------------------------------------------------------------------------
class FixedFakeQuant(nn.Module):
    """Export-friendly replacement for (Fused)FakeQuantize with frozen scale/zero-point.

    ``FusedMovingAvgObsFakeQuantize`` lowers to ``aten::fused_moving_avg_obs_fake_quant`` which the
    TorchScript ONNX exporter cannot export. The plain ``fake_quantize_per_*_affine`` ops map to
    QuantizeLinear/DequantizeLinear. Per-tensor scale/zero-point are passed as Python scalars so the
    ONNX graph gets *scalar* constants (shape [1] tensors make ORT's QLinearAdd fusion fail with
    "Scale and Zero-point must be a scalar").
    """

    def __init__(self, fq: nn.Module):
        super().__init__()
        self.register_buffer("scale", fq.scale.detach().clone().float())
        self.register_buffer("zero_point", fq.zero_point.detach().clone().to(torch.int32))
        self.qmin, self.qmax = int(fq.quant_min), int(fq.quant_max)
        self.per_channel = fq.qscheme in (torch.per_channel_symmetric, torch.per_channel_affine)
        self.ch_axis = int(getattr(fq, "ch_axis", 0))

    def forward(self, x):
        if self.per_channel:
            return torch.fake_quantize_per_channel_affine(x, self.scale, self.zero_point, self.ch_axis,
                                                          self.qmin, self.qmax)
        return torch.fake_quantize_per_tensor_affine(x, float(self.scale.item()), int(self.zero_point.item()),
                                                     self.qmin, self.qmax)


def swap_fake_quant_for_export(model: nn.Module) -> nn.Module:
    m = copy.deepcopy(model).cpu().eval()
    for mod in list(m.modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, tq.FakeQuantizeBase):
                setattr(mod, cname, FixedFakeQuant(child))
    return m
