"""MAC count per image for the CIFAR models (src/models.py) vs torchvision ImageNet models.

Used for the "CIFAR-10 instead of ImageNet" cost estimate in report Sec. III-F.
Run from the repository root:  python report/scripts/count_macs.py
Result on 7 Dec 2026 (PyTorch 2.6.0): ResNet-18 CIFAR 0.555 GMAC, ResNet-18 ImageNet 1.814 GMAC (3.27x),
ResNet-50 ImageNet 4.089 GMAC; 1,281,167 / 45,000 = 28.47x images -> ~93x (ResNet-18) and ~210x (ResNet-50) per epoch.
"""
import sys
from pathlib import Path

import torch
import torchvision
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from models import build_model  # noqa: E402


def macs(model, shape):
    model.eval()
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(torch.zeros(shape))
    return fc.get_total_flops() / 2  # FlopCounterMode counts a multiply-add as 2 FLOPs


if __name__ == "__main__":
    r = {
        "resnet18_cifar32": macs(build_model("resnet18"), (1, 3, 32, 32)),
        "mobilenet_v2_cifar32": macs(build_model("mobilenet_v2"), (1, 3, 32, 32)),
        "resnet18_imagenet224": macs(torchvision.models.resnet18(), (1, 3, 224, 224)),
        "resnet50_imagenet224": macs(torchvision.models.resnet50(), (1, 3, 224, 224)),
    }
    for k, v in r.items():
        print(f"{k:24s} {v / 1e9:.3f} GMAC")
    img = 1281167 / 45000
    per_img = r["resnet18_imagenet224"] / r["resnet18_cifar32"]
    print(f"images ImageNet/CIFAR-train: {img:.2f}x")
    print(f"ResNet-18 per image: {per_img:.2f}x -> per epoch {img * per_img:.0f}x")
    print(f"ResNet-50 (ImageNet) vs ResNet-18 (CIFAR) per epoch: {img * r['resnet50_imagenet224'] / r['resnet18_cifar32']:.0f}x")
