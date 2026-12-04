"""Collect the hardware/software facts every benchmark result must record."""

from __future__ import annotations

import platform
import subprocess

import torch


def _cmd(args: list[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def env_info(device: torch.device) -> dict[str, str]:
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
        info["cuda"] = str(torch.version.cuda)
        info["driver"] = _cmd(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    elif platform.system() == "Darwin":
        info["chip"] = _cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        mem = _cmd(["sysctl", "-n", "hw.memsize"])
        info["ram_gb"] = f"{int(mem) / 2**30:.0f}" if mem.isdigit() else "?"
    else:
        info["cpu"] = platform.processor()
    return info
