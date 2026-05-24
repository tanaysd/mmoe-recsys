"""set_seed should make Python, NumPy, and Torch deterministic across calls."""

from __future__ import annotations

import random

import numpy as np
import torch
from recsys_common.seed import set_seed


def test_python_random_is_deterministic():
    set_seed(123)
    a = [random.random() for _ in range(5)]
    set_seed(123)
    b = [random.random() for _ in range(5)]
    assert a == b


def test_numpy_is_deterministic():
    set_seed(7)
    a = np.random.rand(8).tolist()
    set_seed(7)
    b = np.random.rand(8).tolist()
    assert a == b


def test_torch_is_deterministic():
    set_seed(99)
    a = torch.randn(8)
    set_seed(99)
    b = torch.randn(8)
    assert torch.equal(a, b)


def test_different_seeds_diverge():
    set_seed(1)
    a = torch.randn(8)
    set_seed(2)
    b = torch.randn(8)
    assert not torch.equal(a, b)
