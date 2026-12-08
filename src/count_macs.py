"""MACs per image of the CIFAR models (src/models.py) vs torchvision ImageNet models -> results/macs.json.

Design-rationale numbers for the "CIFAR-10 instead of ImageNet" cost estimate in the report (Sec. III-F):
GMAC per image, the ImageNet/CIFAR per-image ratio, the train-image ratio (ImageNet-1k train / our CIFAR-10 train
split) and the resulting cost ratio per epoch. MACs are counted with torch.utils.flop_counter (a multiply-add = 2
FLOPs); the torchvision models are built without weights (nothing is downloaded). Only the model graph is used, so
no checkpoint, GPU or dataset is needed. Same method as report/scripts/count_macs.py.

Example:
    python src/count_macs.py --results-dir results
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torchvision
from torch.utils.flop_counter import FlopCounterMode

import common
from data import N_TRAIN
from models import build_model

IMAGENET_TRAIN_IMAGES = 1_281_167  # ILSVRC-2012 train set


def macs(model: torch.nn.Module, shape: tuple[int, ...]) -> float:
    model.eval()
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(torch.zeros(shape))
    return fc.get_total_flops() / 2


def compute() -> dict:
    m = {"resnet18_cifar32": macs(build_model("resnet18"), (1, 3, 32, 32)),
         "mobilenet_v2_cifar32": macs(build_model("mobilenet_v2"), (1, 3, 32, 32)),
         "resnet18_imagenet224": macs(torchvision.models.resnet18(weights=None), (1, 3, 224, 224)),
         "resnet50_imagenet224": macs(torchvision.models.resnet50(weights=None), (1, 3, 224, 224))}
    img_ratio = IMAGENET_TRAIN_IMAGES / N_TRAIN
    per_img = m["resnet18_imagenet224"] / m["resnet18_cifar32"]
    r50_per_img = m["resnet50_imagenet224"] / m["resnet18_cifar32"]
    return {
        "gmac_per_image": {k: v / 1e9 for k, v in m.items()},
        "macs_per_image": m,
        "imagenet_train_images": IMAGENET_TRAIN_IMAGES,
        "cifar_train_images": N_TRAIN,
        "train_image_ratio_imagenet_over_cifar": img_ratio,
        "resnet18_imagenet_over_cifar_per_image": per_img,
        "resnet18_imagenet_over_cifar_per_epoch": img_ratio * per_img,
        "resnet50_imagenet_over_resnet18_cifar_per_image": r50_per_img,
        "resnet50_imagenet_over_resnet18_cifar_per_epoch": img_ratio * r50_per_img,
        "method": "torch.utils.flop_counter.FlopCounterMode, MAC = FLOP/2, batch 1, eval mode; "
                  "CIFAR models from src/models.py (32x32), ImageNet models torchvision (224x224, 1000 classes)",
        "torch_version": torch.__version__, "torchvision_version": torchvision.__version__,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--results-dir", default=None)
    args = p.parse_args()
    res = Path(args.results_dir or (common.ROOT / ("results_smoke" if args.smoke else "results")))
    out = compute()
    out["provenance"] = common.provenance(args, __file__)
    common.save_json(out, res / "macs.json")
    for k, v in out["gmac_per_image"].items():
        print(f"  {k:24s} {v:.3f} GMAC")
    print(f"  train images ImageNet/CIFAR: {out['train_image_ratio_imagenet_over_cifar']:.2f}x; ResNet-18 per image "
          f"{out['resnet18_imagenet_over_cifar_per_image']:.2f}x -> per epoch "
          f"{out['resnet18_imagenet_over_cifar_per_epoch']:.0f}x; ResNet-50 per epoch "
          f"{out['resnet50_imagenet_over_resnet18_cifar_per_epoch']:.0f}x")
    print(f"[macs] wrote {res / 'macs.json'}")


if __name__ == "__main__":
    main()
