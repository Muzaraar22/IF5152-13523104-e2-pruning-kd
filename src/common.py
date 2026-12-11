"""Fungsi bantu umum: seed, device, path output, info environment, simpan/baca JSON."""
import json
import os
import platform
import random
import subprocess
import sys

# Harus di-set sebelum CUDA dipakai agar cuBLAS deterministik (tidak berpengaruh kalau tidak perlu).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Set seed semua RNG. deterministic=True lebih lambat tapi hasil bit-exact."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        # Lebih cepat; selisih antar-run hanya di desimal terakhir akurasi.
        torch.backends.cudnn.benchmark = True


def get_device() -> torch.device:
    """Pilih CUDA, lalu MPS, lalu CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_paths(smoke: bool = False) -> dict:
    """Lokasi semua output (./ atau ./smoke/ untuk smoke test).
    E2_CKPT_DIR bisa diarahkan ke Google Drive agar checkpoint aman saat Colab putus."""
    root = "smoke" if smoke else "."
    ckpt = os.environ.get("E2_CKPT_DIR", os.path.join(root, "checkpoints"))
    if smoke and "E2_CKPT_DIR" in os.environ:
        ckpt = os.path.join(ckpt, "smoke")
    paths = {
        "data": os.environ.get("E2_DATA_DIR", "./data"),
        "ckpt": ckpt,
        "results": os.path.join(root, "results"),
        "runs": os.path.join(root, "results", "runs"),
        "logs": os.path.join(root, "results", "logs"),
        "figures": os.path.join(root, "results", "figures"),
        "onnx": os.path.join(root, "onnx"),
    }
    for k, v in paths.items():
        if k != "data":
            os.makedirs(v, exist_ok=True)
    return paths


def _cpu_name() -> str:
    """Nama CPU (Linux: /proc/cpuinfo, Windows: registry)."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def env_info() -> dict:
    """Catat versi software dan hardware untuk laporan."""
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": _cpu_name(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["gpu"] = p.name
        info["gpu_mem_gb"] = round(p.total_memory / 1024**3, 2)
    try:
        import torchvision
        info["torchvision"] = torchvision.__version__
    except ImportError:
        pass
    for mod in ("onnx", "onnxruntime"):
        try:
            info[mod] = __import__(mod).__version__
        except ImportError:
            info[mod] = None
    try:
        out = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, timeout=10)
        info["nvcc"] = out.stdout.strip().splitlines()[-1] if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        info["nvcc"] = None
    return info


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str):
    with open(path) as f:
        return json.load(f)
