"""Stage 1 - train the FP32 baseline on CIFAR-10 (GPU, AMP).

SGD(momentum 0.9, nesterov, wd 5e-4), cosine LR (per iteration) with linear warm-up, batch 128.
Best-validation checkpoint -> checkpoints/{arch}_fp32.pth; per-epoch log -> results/train_fp32_{arch}.csv/.json.
The test set is evaluated once, with the best checkpoint, at the end.

Example:
    python src/train_fp32.py --arch resnet18 --epochs 60
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn as nn

import common
from data import accuracy, get_eval_splits, get_train_loader
from models import build_model, save_checkpoint


def make_scheduler(opt, total_steps: int, warmup_steps: int):
    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(p)
    p.add_argument("--epochs", type=int, default=None, help="default 60 (1 with --smoke)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--channels-last", action="store_true",
                   help="opt-in; measured 3.5x (ResNet-18) / 8.7x (MobileNetV2) SLOWER at 32x32 on RTX 3060 Laptop")
    args = p.parse_args()
    if args.epochs is None:
        args.epochs = 1 if args.smoke else 60
    args = common.finalize_args(args)
    tag = common.arch_tag(args)
    common.print_header(f"[train_fp32] {tag}", args)
    common.seed_everything(args.seed, deterministic_algorithms=True)
    device = common.get_device(args.device)
    use_amp = (not args.no_amp) and device.type == "cuda"
    mem_fmt = torch.channels_last if (args.channels_last and device.type == "cuda") else torch.contiguous_format

    train_loader = get_train_loader(args.data_dir, args.batch_size, args.num_workers, args.seed, args.train_subset)
    val, test = get_eval_splits(args.data_dir, args.val_subset, args.test_subset)
    print(f"train={len(train_loader.dataset)} val={len(val)} test={len(test)} amp={use_amp}")

    model = build_model(args.arch, args.act).to(device).to(memory_format=mem_fmt)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, nesterov=True,
                          weight_decay=args.wd)
    steps = args.epochs * len(train_loader)
    sched = make_scheduler(opt, steps, int(args.warmup_epochs * len(train_loader)))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    ckpt = Path(args.ckpt_dir) / f"{tag}_fp32.pth"
    csv_path = Path(args.results_dir) / f"train_fp32_{tag}.csv"
    log, best = [], -1.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        tot_loss, tot_correct, seen, n_steps = 0.0, 0, 0, 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True).to(memory_format=mem_fmt)
            yb = yb.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                out = model(xb)
                loss = crit(out, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_loss += loss.item() * yb.size(0)
            tot_correct += (out.argmax(1) == yb).sum().item()
            seen += yb.size(0)
            n_steps += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_time = time.perf_counter() - t0
        val_acc = accuracy(model, val, device, args.eval_batch_size)
        row = {"epoch": ep, "lr": opt.param_groups[0]["lr"], "train_loss": tot_loss / seen,
               "train_acc": 100.0 * tot_correct / seen, "val_acc": val_acc, "epoch_time_s": ep_time,
               "step_time_ms": 1e3 * ep_time / max(1, n_steps), "steps": n_steps}
        log.append(row)
        if val_acc > best:
            best = val_acc
            save_checkpoint(ckpt, model.to(memory_format=torch.contiguous_format), arch=args.arch, act=args.act,
                            epoch=ep, val_acc=val_acc, seed=args.seed)
            model.to(memory_format=mem_fmt)
        print(f"ep {ep:3d}/{args.epochs} loss {row['train_loss']:.4f} train {row['train_acc']:.2f}% "
              f"val {val_acc:.2f}% (best {best:.2f}%) {ep_time:.1f}s", flush=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerows(log)

    total = time.perf_counter() - t_start
    peak_mb = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else None
    peak_res_mb = torch.cuda.max_memory_reserved() / 2 ** 20 if device.type == "cuda" else None
    common.set_deterministic_algorithms(False)  # CPU evaluation below
    # final test evaluation with the best checkpoint (FP32 on GPU and on CPU)
    from models import load_fp32
    best_model = load_fp32(ckpt, args.arch, args.act)
    test_acc_cpu = accuracy(best_model, test, "cpu", args.eval_batch_size)
    best_ep = max(log, key=lambda r: r["val_acc"])["epoch"]
    summary = {
        "arch": tag, "params": n_params, "epochs": args.epochs, "best_epoch": best_ep, "best_val_acc": best,
        "test_acc_fp32_cpu": test_acc_cpu, "train_time_s": total,
        "mean_epoch_time_s": sum(r["epoch_time_s"] for r in log) / len(log),
        "mean_step_time_ms": sum(r["step_time_ms"] for r in log) / len(log),
        "steps_per_epoch": log[-1]["steps"],
        "peak_gpu_mem_allocated_mb": peak_mb, "peak_gpu_mem_reserved_mb": peak_res_mb,
        "max_memory_allocated_gb": peak_mb / 1024 if peak_mb is not None else None,
        "epoch_time_note": "epoch_time_s = wall time of the training loop incl. data loading, excl. validation",
        "n_train": len(train_loader.dataset), "n_val": len(val), "n_test": len(test),
        "hparams": {k: getattr(args, k) for k in ("batch_size", "lr", "momentum", "wd", "warmup_epochs",
                                                   "label_smoothing", "seed", "num_workers")},
        "amp": use_amp, "channels_last": mem_fmt == torch.channels_last,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "checkpoint": str(ckpt), "log": log, "smoke": args.smoke,
    }
    common.save_json(summary, Path(args.results_dir) / f"train_fp32_{tag}.json")
    common.write_env(args.results_dir)
    print(f"[train_fp32] best val {best:.2f}% @ep{best_ep}  test(CPU) {test_acc_cpu:.2f}%  total {total/60:.1f} min")


if __name__ == "__main__":
    main()
