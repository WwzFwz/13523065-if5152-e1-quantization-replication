"""Shared helpers: paths, seeding, CLI arguments, JSON I/O, environment capture.

Every stage script (train_fp32.py, ptq.py, qat.py, ...) imports this module so that
seeds, directories and the --smoke behaviour are identical everywhere.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import io
import json
import os
import platform
import random
import sys
import traceback
from pathlib import Path
from typing import Any

# cuBLAS needs this *before* CUDA is initialised for deterministic GEMMs.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARCHS = ("resnet18", "mobilenet_v2")
SCHEMES = ("perchannel", "pertensor", "pertensor_hist")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def add_common_args(p: argparse.ArgumentParser, arch: bool = True) -> argparse.ArgumentParser:
    if arch:
        p.add_argument("--arch", choices=ARCHS, default="resnet18")
        p.add_argument("--act", choices=("relu", "relu6"), default="relu",
                       help="MobileNetV2 activation. torchvision's quantizable model uses ReLU (default); "
                            "relu6 keeps the paper's ReLU6 (Conv+BN fused, ReLU6 quantized separately).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                   help="device for training (quantized INT8 inference is always CPU)")
    p.add_argument("--smoke", action="store_true", help="tiny fast run; writes to results_smoke/ and checkpoints_smoke/")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--results-dir", default=None, help="default: results/ (results_smoke/ with --smoke)")
    p.add_argument("--ckpt-dir", default=None, help="default: checkpoints/ (checkpoints_smoke/ with --smoke)")
    p.add_argument("--num-workers", type=int, default=2, help="DataLoader workers for training (Windows: keep small)")
    p.add_argument("--train-subset", type=int, default=None, help="use only N of the 45k training images")
    p.add_argument("--val-subset", type=int, default=None, help="use only N of the 5k validation images")
    p.add_argument("--test-subset", type=int, default=None, help="use only N of the 10k test images")
    p.add_argument("--eval-batch-size", type=int, default=256)
    return p


SMOKE_DEFAULTS = {"train_subset": 4096, "val_subset": 1024, "test_subset": 1000}


def finalize_args(args: argparse.Namespace) -> argparse.Namespace:
    """Resolve smoke defaults and output directories; create the directories."""
    if args.smoke:
        for k, v in SMOKE_DEFAULTS.items():
            if getattr(args, k, None) is None:
                setattr(args, k, v)
    if args.results_dir is None:
        args.results_dir = str(ROOT / ("results_smoke" if args.smoke else "results"))
    if args.ckpt_dir is None:
        args.ckpt_dir = str(ROOT / ("checkpoints_smoke" if args.smoke else "checkpoints"))
    for d in (args.results_dir, args.ckpt_dir, Path(args.results_dir) / "errors",
              Path(args.results_dir) / "figures", Path(args.ckpt_dir) / "onnx"):
        Path(d).mkdir(parents=True, exist_ok=True)
    return args


def arch_tag(args: argparse.Namespace) -> str:
    """File stem for an architecture (adds _relu6 when the ReLU6 MobileNetV2 variant is used)."""
    if getattr(args, "arch", None) == "mobilenet_v2" and getattr(args, "act", "relu") == "relu6":
        return "mobilenet_v2_relu6"
    return args.arch


# --------------------------------------------------------------------------------------
# Seeding / devices
# --------------------------------------------------------------------------------------
def seed_everything(seed: int, deterministic_algorithms: bool = False) -> None:
    """Seed python/numpy/torch and make cuDNN deterministic.

    ``deterministic_algorithms=True`` additionally calls ``torch.use_deterministic_algorithms(True,
    warn_only=True)``; only the GPU training stages use it, because on CPU every quantized op
    (e.g. ``quantized_resize_cpu_``) emits a non-determinism warning per call and floods the log.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    set_deterministic_algorithms(deterministic_algorithms)


def set_deterministic_algorithms(flag: bool) -> None:
    torch.use_deterministic_algorithms(flag, warn_only=True)


def get_device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        print(f"[device] {name} requested but CUDA is unavailable -> cpu")
        return torch.device("cpu")
    return torch.device(name)


def set_quant_engine(preferred: str = "x86") -> str:
    """Pick the PyTorch quantized engine. x86 (fbgemm+onednn dispatch) on Intel/AMD, qnnpack on ARM."""
    engines = torch.backends.quantized.supported_engines
    if platform.machine().lower() in ("arm64", "aarch64") and "qnnpack" in engines:
        preferred = "qnnpack"
    if preferred not in engines:
        preferred = "fbgemm" if "fbgemm" in engines else engines[-1]
    torch.backends.quantized.engine = preferred
    return preferred


# --------------------------------------------------------------------------------------
# I/O helpers
# --------------------------------------------------------------------------------------
def _to_jsonable(o: Any):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_to_jsonable)


def load_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def update_json(path: str | Path, key: str, value: Any) -> dict:
    """Read-modify-write a JSON dict keyed by architecture (stages run sequentially)."""
    data = load_json(path, default={}) or {}
    data[key] = value
    save_json(data, path)
    return data


def log_error(results_dir: str | Path, name: str, exc: BaseException | None = None, text: str = "") -> Path:
    """Write an error log (exact exception text + traceback) to results/errors/<name>.txt."""
    path = Path(results_dir) / "errors" / f"{name}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# {name}\n# time: {now_iso()}\n# python: {sys.version.split()[0]}  torch: {torch.__version__}\n\n")
        if text:
            f.write(text.rstrip() + "\n\n")
        if exc is not None:
            f.write(f"{type(exc).__name__}: {exc}\n\n")
            f.write("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
    print(f"[error-log] {path}")
    return path


def save_preds(results_dir: str | Path, tag: str, variant: str, logits, labels) -> Path:
    """Per-image test predictions for McNemar tests (src/stats.py).

    results/preds/<tag>_<variant>.npy : int8 array (N, 2), column 0 = predicted class id, column 1 = 1 if correct.
    results/preds/<tag>_labels.npy    : int8 array (N,), ground-truth class ids (same image order for every variant).
    """
    logits = logits.detach().cpu().numpy() if isinstance(logits, torch.Tensor) else np.asarray(logits)
    labels = labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
    labels = labels[: len(logits)]
    pred = logits.argmax(1).astype(np.int8)
    d = Path(results_dir) / "preds"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{tag}_labels.npy", labels.astype(np.int8))
    path = d / f"{tag}_{variant}.npy"
    np.save(path, np.stack([pred, (pred == labels).astype(np.int8)], axis=1))
    return path


def now_iso() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def state_dict_size_mb(model: torch.nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(buf.getvalue()) / 1e6


def file_size_mb(path: str | Path) -> float:
    return os.path.getsize(path) / 1e6


# --------------------------------------------------------------------------------------
# Environment capture
# --------------------------------------------------------------------------------------
def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    if sys.platform.startswith("linux"):
        try:
            for line in open("/proc/cpuinfo", encoding="utf-8"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def total_ram_gb() -> float | None:
    try:
        if sys.platform == "win32":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return round(st.ullTotalPhys / 1024 ** 3, 1)
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3, 1)
    except Exception:
        return None


def power_info() -> dict:
    """Windows power plan (``powercfg /getactivescheme``) and AC/battery state (GetSystemPowerStatus).

    Read-only queries; any failure is recorded as None so env capture never breaks a stage."""
    info: dict = {"power_plan": None, "power_plan_guid": None, "ac_power": None, "battery_percent": None}
    if sys.platform != "win32":
        return info
    try:
        import re
        import subprocess
        out = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=10).stdout
        m = re.search(r"([0-9a-fA-F-]{36})\s*\((.*)\)", out)
        if m:
            info["power_plan_guid"], info["power_plan"] = m.group(1), m.group(2).strip()
        elif out.strip():
            info["power_plan"] = out.strip()
    except Exception:  # noqa: BLE001
        pass
    try:
        import ctypes

        class SYSTEM_POWER_STATUS(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                        ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
        st = SYSTEM_POWER_STATUS()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)):
            info["ac_power"] = {0: False, 1: True}.get(st.ACLineStatus)  # 255 = unknown -> None
            info["battery_percent"] = None if st.BatteryLifePercent == 255 else int(st.BatteryLifePercent)
    except Exception:  # noqa: BLE001
        pass
    return info


def capture_env(quant_engine: str | None = None) -> dict:
    import torchvision
    env = {
        "captured_at": now_iso(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_name": cpu_name(),
        "cpu_arch": platform.machine(),
        "logical_cores": os.cpu_count(),
        "ram_gb": total_ram_gb(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "torch_num_threads_default": torch.get_num_threads(),
        "quantized_engines_supported": list(torch.backends.quantized.supported_engines),
        "quantized_engine_used": quant_engine or torch.backends.quantized.engine,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_total_mem_gb": (round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
                             if torch.cuda.is_available() else None),
        **power_info(),
    }
    try:
        import onnx
        env["onnx"] = onnx.__version__
    except ImportError:
        env["onnx"] = None
    try:
        import onnxruntime as ort
        env["onnxruntime"] = ort.__version__
        env["onnxruntime_providers"] = ort.get_available_providers()
    except ImportError:
        env["onnxruntime"] = None
    return env


def write_env(results_dir: str | Path, quant_engine: str | None = None) -> dict:
    env = capture_env(quant_engine)
    save_json(env, Path(results_dir) / "env.json")
    return env


def print_header(title: str, args: argparse.Namespace | None = None) -> None:
    print("=" * 80)
    print(title)
    if args is not None:
        keys = ("arch", "seed", "device", "smoke", "results_dir", "ckpt_dir")
        print("  " + "  ".join(f"{k}={getattr(args, k)}" for k in keys if hasattr(args, k)))
    print("=" * 80, flush=True)
