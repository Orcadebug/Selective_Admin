"""Minimal GPU runtime smoke test for Colab/VS Code worker."""

from __future__ import annotations

import json
import platform


def main() -> None:
    info: dict[str, object] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }

    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_capability"] = torch.cuda.get_device_capability(0)
            x = torch.randn(1024, 1024, device="cuda")
            y = x @ x.T
            torch.cuda.synchronize()
            info["matmul_mean"] = float(y.mean().item())
    except Exception as exc:  # pragma: no cover - this is a diagnostic script
        info["torch_error"] = repr(exc)

    try:
        import triton

        info["triton"] = triton.__version__
    except Exception as exc:  # pragma: no cover
        info["triton_error"] = repr(exc)

    print(json.dumps(info, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
