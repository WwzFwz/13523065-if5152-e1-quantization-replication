"""Stage 3 - eager-mode quantization-aware training (QAT) starting from the FP32 checkpoint.

fuse (QAT fusion: Conv+BN kept as ConvBn modules with BN folding simulated in training)
-> qconfig (FakeQuantize on weights and activations) -> prepare_qat -> fine-tune on GPU
-> freeze BN statistics after --freeze-bn-epoch and observers (quantization ranges) after
--freeze-observer-epoch (Jacob et al. 2018 Sec. 3.2 / PyTorch QAT tutorial practice)
-> convert to INT8 on CPU -> evaluate. Model selection on the INT8 *validation* accuracy.

Outputs
    checkpoints/{arch}_qat_{scheme}_fq.pth    prepared (fake-quant) state_dict  -> ONNX QDQ export
    checkpoints/{arch}_qat_{scheme}_int8.pth  converted INT8 state_dict
    results/qat_{arch}_{scheme}.csv / .json   per-epoch log and final test accuracy

Example:
    python src/qat.py --arch resnet18 --scheme perchannel --epochs 10 --lr 1e-3
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.ao.quantization as tq
from torch.ao.nn.intrinsic import qat as nniqat

import common
from data import accuracy, accuracy_and_logits, get_eval_splits, get_train_loader
from models import convert_int8, load_fp32, prepare_qat_model, qat_to_float_folded


def _observer_flags(model):
    return {n: m.observer_enabled.clone() for n, m in model.named_modules() if isinstance(m, tq.FakeQuantizeBase)}


def _restore_flags(model, flags):
    for n, m in model.named_modules():
        if n in flags:
            m.observer_enabled.copy_(flags[n])


def eval_fake_quant(model, split, device, bs):
    """Accuracy of the fake-quant model without letting observers see evaluation data."""
    flags = _observer_flags(model)
    model.apply(tq.disable_observer)
    acc = accuracy(model, split, device, bs)
    _restore_flags(model, flags)
    return acc


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(p)
    p.add_argument("--scheme", choices=("perchannel", "pertensor"), default="perchannel")
    p.add_argument("--epochs", type=int, default=None, help="default 10 (2 with --smoke)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--freeze-bn-epoch", type=int, default=None,
                   help="BN running stats frozen after this epoch (default 4; 1 with --smoke)")
    p.add_argument("--freeze-observer-epoch", type=int, default=None,
                   help="quantization ranges frozen after this epoch (default 6; 1 with --smoke)")
    p.add_argument("--engine", default="x86")
    args = p.parse_args()
    if args.epochs is None:
        args.epochs = 2 if args.smoke else 10
    if args.freeze_bn_epoch is None:
        args.freeze_bn_epoch = 1 if args.smoke else 4
    if args.freeze_observer_epoch is None:
        args.freeze_observer_epoch = 1 if args.smoke else 6
    args = common.finalize_args(args)
    tag = common.arch_tag(args)
    common.print_header(f"[qat] {tag} scheme={args.scheme}", args)
    common.seed_everything(args.seed, deterministic_algorithms=True)
    engine = common.set_quant_engine(args.engine)
    device = common.get_device(args.device)

    ckpt_dir, res_dir = Path(args.ckpt_dir), Path(args.results_dir)
    fp32 = load_fp32(ckpt_dir / f"{tag}_fp32.pth", args.arch, args.act)
    train_loader = get_train_loader(args.data_dir, args.batch_size, args.num_workers, args.seed, args.train_subset)
    val, test = get_eval_splits(args.data_dir, args.val_subset, args.test_subset)

    model = prepare_qat_model(fp32, args.scheme).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True, weight_decay=args.wd)
    total = args.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    crit = nn.CrossEntropyLoss()

    log, best = [], -1.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    fq_path = ckpt_dir / f"{tag}_qat_{args.scheme}_fq.pth"
    int8_path = ckpt_dir / f"{tag}_qat_{args.scheme}_int8.pth"
    csv_path = res_dir / f"qat_{tag}_{args.scheme}.csv"
    t_start = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        if ep > args.freeze_bn_epoch:
            model.apply(nniqat.freeze_bn_stats)
        if ep > args.freeze_observer_epoch:
            model.apply(tq.disable_observer)
        model.train()
        common.set_deterministic_algorithms(True)
        t0 = time.perf_counter()
        tot_loss, correct, seen, n_steps = 0.0, 0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            out = model(xb)
            loss = crit(out, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += loss.item() * yb.size(0)
            correct += (out.argmax(1) == yb).sum().item()
            seen += yb.size(0)
            n_steps += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_time = time.perf_counter() - t0
        common.set_deterministic_algorithms(False)  # CPU INT8 conversion/eval
        fq_val = eval_fake_quant(model, val, device, args.eval_batch_size)
        q = convert_int8(model)  # copies to CPU
        int8_val = accuracy(q, val, "cpu", args.eval_batch_size)
        row = {"epoch": ep, "lr": opt.param_groups[0]["lr"], "train_loss": tot_loss / seen,
               "train_acc": 100.0 * correct / seen, "val_acc_fakequant": fq_val, "val_acc_int8": int8_val,
               "bn_frozen": ep > args.freeze_bn_epoch, "observers_frozen": ep > args.freeze_observer_epoch,
               "epoch_time_s": ep_time, "step_time_ms": 1e3 * ep_time / max(1, n_steps)}
        log.append(row)
        if int8_val > best:
            best = int8_val
            torch.save(model.state_dict(), fq_path)
            torch.save(q.state_dict(), int8_path)
        print(f"ep {ep}/{args.epochs} loss {row['train_loss']:.4f} val(fq) {fq_val:.2f}% val(int8) {int8_val:.2f}% "
              f"bn_frozen={row['bn_frozen']} obs_frozen={row['observers_frozen']} {ep_time:.1f}s", flush=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerows(log)

    train_time = time.perf_counter() - t_start
    peak_mb = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else None
    from models import load_int8, load_qat_fq
    q_best = load_int8(int8_path, args.arch, args.act, args.scheme, kind="qat")
    fq_best = load_qat_fq(fq_path, args.arch, args.act, args.scheme)
    int8_test, lg_i8 = accuracy_and_logits(q_best, test, "cpu", args.eval_batch_size)
    fq_test, lg_fq = accuracy_and_logits(fq_best, test, "cpu", args.eval_batch_size)
    float_test, lg_fl = accuracy_and_logits(qat_to_float_folded(fq_best), test, "cpu", args.eval_batch_size)
    for vname, lg in ((f"torch_qat_{args.scheme}", lg_i8), (f"torch_qat_fq_{args.scheme}", lg_fq),
                      (f"torch_qat_float_{args.scheme}", lg_fl)):
        common.save_preds(res_dir, tag, vname, lg, test.y)
    fp32_test = accuracy(fp32, test, "cpu", args.eval_batch_size)
    best_ep = max(log, key=lambda r: r["val_acc_int8"])["epoch"]
    summary = {"arch": tag, "scheme": args.scheme, "engine": engine, "epochs": args.epochs, "best_epoch": best_ep,
               "best_val_int8": best, "test_top1_int8": int8_test, "test_top1_fakequant": fq_test,
               "test_top1_qat_weights_float": float_test, "fp32_test_top1": fp32_test,
               "drop_vs_fp32": fp32_test - int8_test, "train_time_s": train_time,
               "mean_epoch_time_s": sum(r["epoch_time_s"] for r in log) / len(log),
               "mean_step_time_ms": sum(r["step_time_ms"] for r in log) / len(log),
               "peak_gpu_mem_allocated_mb": peak_mb,
               "max_memory_allocated_gb": peak_mb / 1024 if peak_mb is not None else None,
               "train_time_note": "train_time_s includes per-epoch CPU INT8 conversion + val evaluation",
               "state_dict_mb_int8": common.state_dict_size_mb(q_best),
               "hparams": {k: getattr(args, k) for k in ("batch_size", "lr", "wd", "freeze_bn_epoch",
                                                          "freeze_observer_epoch", "seed")},
               "qconfig": str(fq_best.qconfig), "n_train": len(train_loader.dataset), "n_val": len(val),
               "n_test": len(test), "checkpoints": {"fq": str(fq_path), "int8": str(int8_path)}, "log": log,
               "smoke": args.smoke}
    common.save_json(summary, res_dir / f"qat_{tag}_{args.scheme}.json")
    print(f"[qat] {tag}/{args.scheme}: INT8 test {int8_test:.2f}% (FP32 {fp32_test:.2f}%, fake-quant {fq_test:.2f}%, "
          f"QAT weights in float {float_test:.2f}%) train {train_time/60:.1f} min")


if __name__ == "__main__":
    main()
