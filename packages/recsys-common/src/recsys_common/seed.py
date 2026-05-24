"""Reproducibility seeding utility.

Seeds Python's `random`, NumPy, and (if installed) PyTorch CPU + CUDA RNGs so
that two runs of the same training script against the same artifacts produce
identical metrics and ONNX exports.

PyTorch is imported lazily so this module can be imported by packages that do
not depend on torch.
"""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int, *, deterministic_torch: bool = False) -> None:
    """Seed every RNG we know about.

    Args:
        seed: The integer seed to apply.
        deterministic_torch: If True, also set torch.backends.cudnn.deterministic
            and disable cudnn benchmarking. Off by default because it can slow
            training noticeably; flip on when you really need bit-for-bit
            reproducibility on GPU.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
