"""Reusable pre-flight gate run before any GPU training or large dataset download."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import torch


def run_preflight(
    require_cuda: bool = True,
    min_free_disk_gb: float = 5.0,
    min_free_vram_mb: float = 2500.0,
    required_paths: list[str | Path] | None = None,
) -> torch.device:
    print("=== PRE-FLIGHT CHECK ===")
    py_exe = Path(sys.executable)
    in_venv = ".venv" in str(py_exe).lower()
    print(f"  Python      : {py_exe} (in_venv={in_venv})")
    if not in_venv:
        raise RuntimeError(f"Wrong Python interpreter active ({py_exe}). Activate .\\.venv\\Scripts\\Activate.ps1 first.")

    free_gb = shutil.disk_usage(".").free / (1024**3)
    print(f"  Free Disk   : {free_gb:.2f} GB (min={min_free_disk_gb:.1f} GB)")
    if free_gb < min_free_disk_gb:
        raise RuntimeError(f"Insufficient disk space: {free_gb:.2f} GB free < {min_free_disk_gb:.1f} GB required.")

    for p in (required_paths or []):
        path_obj = Path(p)
        if not path_obj.exists():
            raise FileNotFoundError(f"Missing required input path: {path_obj}")
    if required_paths:
        print(f"  Input Paths : {len(required_paths)} verified")

    if require_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA unavailable in {py_exe} (torch={torch.__version__}, cuda_build={torch.version.cuda}). "
                "Reinstall cu124 PyTorch before training."
            )
        gpu_name = torch.cuda.get_device_name(0)
        free_vram_mb, total_vram_mb = [x / (1024**2) for x in torch.cuda.mem_get_info(0)]
        # Live GPU compute smoke test
        t = torch.randn(512, 512, device="cuda")
        _ = (t @ t).sum().item()
        del t
        torch.cuda.empty_cache()
        print(f"  GPU         : {gpu_name} | Free VRAM: {free_vram_mb:.0f} / {total_vram_mb:.0f} MiB | Torch: {torch.__version__}")
        if free_vram_mb < min_free_vram_mb:
            raise RuntimeError(f"Low free VRAM: {free_vram_mb:.0f} MiB < {min_free_vram_mb:.0f} MiB. Close GPU apps first.")
        print("=== PRE-FLIGHT PASSED (GPU READY) ===\n")
        return torch.device("cuda")

    print("=== PRE-FLIGHT PASSED (CPU/IO) ===\n")
    return torch.device("cpu")


if __name__ == "__main__":
    run_preflight(require_cuda=True)
