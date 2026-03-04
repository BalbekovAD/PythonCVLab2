from __future__ import annotations

import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from importlib.util import find_spec
from typing import Any


@dataclass(frozen=True)
class SystemCheckResult:
    python_version: str
    platform: str
    nvidia_smi_ok: bool
    torch_installed: bool
    ultralytics_installed: bool
    cuda_available: bool
    cuda_device_name: str | None
    cuda_arch_supported: bool
    cuda_warning: str | None
    missing_modules: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _run_cmd_ok(cmd: list[str]) -> bool:
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return True
    except Exception:
        return False


def run_system_check() -> SystemCheckResult:
    required = ["numpy", "cv2", "tqdm", "ultralytics", "torch", "jupyter", "ipykernel", "h5py"]
    missing = [m for m in required if find_spec(m) is None]

    torch_installed = find_spec("torch") is not None
    ultralytics_installed = find_spec("ultralytics") is not None

    cuda_available = False
    cuda_device_name: str | None = None
    cuda_arch_supported = False
    cuda_warning: str | None = None
    if torch_installed:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            cuda_device_name = str(torch.cuda.get_device_name(0))
            major, minor = torch.cuda.get_device_capability(0)
            arch_token = f"sm_{major}{minor}"
            cuda_arch_supported = arch_token in set(torch.cuda.get_arch_list())
            if not cuda_arch_supported:
                cuda_warning = (
                    f"GPU arch {arch_token} is not in torch arch list. "
                    "Reinstall torch with a newer CUDA backend."
                )

    return SystemCheckResult(
        python_version=sys.version.split()[0],
        platform=f"{platform.system()} {platform.release()}",
        nvidia_smi_ok=_run_cmd_ok(["nvidia-smi"]),
        torch_installed=torch_installed,
        ultralytics_installed=ultralytics_installed,
        cuda_available=cuda_available,
        cuda_device_name=cuda_device_name,
        cuda_arch_supported=cuda_arch_supported,
        cuda_warning=cuda_warning,
        missing_modules=missing,
    )


if __name__ == "__main__":
    print(run_system_check().to_dict())
