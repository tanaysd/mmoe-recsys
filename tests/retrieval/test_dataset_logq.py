"""Regression tests for the LogQ popularity correction loaded from popularity.json.

popularity.json stores probabilities (count / total) in [0, 1]. The retrieval
dataset must take log of those probabilities — not log(max(p, 1)), which would
clamp every value to log(1) = 0 and silently disable the correction.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from recsys_data.compile import compile_dataset
from recsys_data.synthetic import SyntheticConfig, generate_synthetic_data
from recsys_retrieval.dataset import RetrievalDataset


@pytest.fixture(scope="module")
def small_artifacts(tmp_path_factory):
    base = tmp_path_factory.mktemp("logq_artifacts")
    raw_dir = base / "raw"
    compiled_dir = base / "compiled"
    generate_synthetic_data(
        SyntheticConfig(
            num_users=40, num_items=80, num_interactions=400, num_categories=6, seed=7
        ),
        raw_dir,
    )
    compile_dataset(raw_dir, compiled_dir)
    return compiled_dir


def test_log_q_is_not_uniformly_zero(small_artifacts):
    ds = RetrievalDataset(small_artifacts, split="train")
    values = list(ds._item_log_q.values())
    assert len(values) > 0
    # If popularity probabilities were clamped at 1, every log_q would be 0.0.
    assert any(abs(v) > 1e-6 for v in values), "LogQ correction is uniformly zero"


def test_log_q_values_are_finite_and_negative(small_artifacts):
    ds = RetrievalDataset(small_artifacts, split="train")
    values = np.array(list(ds._item_log_q.values()))
    assert np.isfinite(values).all()
    # Probabilities in (0, 1) → log values are strictly negative.
    assert (values <= 0).all()


def test_log_q_unknown_item_uses_floor(small_artifacts):
    ds = RetrievalDataset(small_artifacts, split="train")
    # Synthesize lookup of a totally missing id by going through the same
    # getter the dataset uses internally for unseen items.
    fallback = ds._item_log_q.get("definitely_not_a_real_item_id", ds._log_q_floor)
    assert math.isclose(fallback, math.log(1e-12), rel_tol=1e-9)
    # Floor should be at least as small as any in-vocabulary value.
    assert fallback <= min(ds._item_log_q.values())
