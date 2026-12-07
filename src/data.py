"""CIFAR-10 data: fixed 45k/5k train/val split, training DataLoader, in-memory eval tensors.

* train (45k): RandomCrop(32, padding=4) + RandomHorizontalFlip + Normalize, via DataLoader.
* val (5k):   no augmentation; used for calibration (PTQ) and model selection (FP32/QAT).
* test (10k): no augmentation; used ONLY for the final reported numbers.

The split is produced by ``torch.randperm`` with a dedicated ``torch.Generator`` seeded
with ``split_seed`` (default 42), so it is identical across stages and machines.
Evaluation/calibration data are materialised once as normalised float tensors (CIFAR is tiny),
which avoids DataLoader worker processes for CPU INT8 evaluation (important on Windows).
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CIFAR10_CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
N_TRAIN, N_VAL = 45_000, 5_000


def _train_tf():
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def _eval_tf():
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)])


def split_indices(split_seed: int = 42) -> tuple[list[int], list[int]]:
    g = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(N_TRAIN + N_VAL, generator=g).tolist()
    return perm[:N_TRAIN], perm[N_TRAIN:]


def _seed_worker(worker_id: int) -> None:  # DataLoader worker seeding (reproducible augmentation)
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def get_train_loader(data_dir: str, batch_size: int = 128, num_workers: int = 2, seed: int = 42,
                     train_subset: int | None = None, split_seed: int = 42) -> DataLoader:
    ds = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=_train_tf())
    tr_idx, _ = split_indices(split_seed)
    if train_subset is not None:
        tr_idx = tr_idx[:train_subset]
    g = torch.Generator().manual_seed(seed)
    return DataLoader(Subset(ds, tr_idx), batch_size=batch_size, shuffle=True, drop_last=True,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=num_workers > 0, worker_init_fn=_seed_worker, generator=g)


@dataclass
class TensorSplit:
    x: torch.Tensor  # (N,3,32,32) float32, normalised
    y: torch.Tensor  # (N,) int64

    def __len__(self) -> int:
        return len(self.y)

    def batches(self, batch_size: int, limit: int | None = None):
        n = len(self) if limit is None else min(limit, len(self))
        for i in range(0, n, batch_size):
            yield self.x[i:i + batch_size], self.y[i:i + batch_size]


def _materialise(ds, indices) -> TensorSplit:
    data = ds.data[indices] if indices is not None else ds.data  # uint8 (N,32,32,3)
    targets = np.asarray(ds.targets)[indices] if indices is not None else np.asarray(ds.targets)
    x = torch.from_numpy(data).permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(1, 3, 1, 1)
    x = (x - mean) / std  # identical to ToTensor()+Normalize()
    return TensorSplit(x.contiguous(), torch.from_numpy(targets).long())


def get_eval_splits(data_dir: str, val_subset: int | None = None, test_subset: int | None = None,
                    split_seed: int = 42) -> tuple[TensorSplit, TensorSplit]:
    """Return (val, test) as in-memory normalised tensors."""
    train_ds = datasets.CIFAR10(root=data_dir, train=True, download=True)
    test_ds = datasets.CIFAR10(root=data_dir, train=False, download=True)
    _, va_idx = split_indices(split_seed)
    if val_subset is not None:
        va_idx = va_idx[:val_subset]
    val = _materialise(train_ds, np.asarray(va_idx))
    test_idx = np.arange(len(test_ds)) if test_subset is None else np.arange(min(test_subset, len(test_ds)))
    test = _materialise(test_ds, test_idx)
    return val, test


@torch.no_grad()
def predict_logits(model: torch.nn.Module, split: TensorSplit, device: torch.device | str = "cpu",
                   batch_size: int = 256, limit: int | None = None, amp: bool = False) -> torch.Tensor:
    model.eval()
    outs = []
    dev = torch.device(device)
    for xb, _ in split.batches(batch_size, limit):
        xb = xb.to(dev, non_blocking=True)
        if amp and dev.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(xb)
        else:
            out = model(xb)
        outs.append(out.float().cpu())
    return torch.cat(outs)


def accuracy(model: torch.nn.Module, split: TensorSplit, device="cpu", batch_size: int = 256,
             limit: int | None = None) -> float:
    logits = predict_logits(model, split, device, batch_size, limit)
    y = split.y[: len(logits)]
    return 100.0 * (logits.argmax(1) == y).float().mean().item()


def accuracy_and_logits(model: torch.nn.Module, split: TensorSplit, device="cpu", batch_size: int = 256):
    """(top-1 %, logits) in one pass; the logits feed common.save_preds."""
    logits = predict_logits(model, split, device, batch_size)
    return 100.0 * (logits.argmax(1) == split.y[: len(logits)]).float().mean().item(), logits


def calibration_batches(val: TensorSplit, n_batches: int, batch_size: int = 32):
    """First n_batches*batch_size validation images (deterministic, val split is already shuffled)."""
    out = []
    for i, (xb, _) in enumerate(val.batches(batch_size)):
        if i >= n_batches:
            break
        out.append(xb)
    if len(out) < n_batches:
        print(f"[calib] only {len(out)} batches of {batch_size} available (requested {n_batches})")
    return out
