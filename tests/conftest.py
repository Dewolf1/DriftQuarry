"""Shared synthetic fixtures for DriftQuarry tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from driftquarry.config import Config


def make_synthetic_frame(
    seed: int,
    n: int = 400,
    *,
    x1_shift: float = 0.0,
    cat_probs: tuple[float, ...] = (0.4, 0.35, 0.25),
    categories: tuple[str, ...] = ("a", "b", "c"),
    miss_rate: float = 0.02,
    flip_labels: bool = False,
    include_labels: bool = True,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(x1_shift, 1.0, size=n)
    x2 = rng.normal(10.0, 2.0, size=n)
    cat = rng.choice(list(categories), size=n, p=list(cat_probs)).astype(object)
    model_logit = 1.8 * (x1 - x1_shift) + 0.3 * (x2 - 10.0)
    true_logit = -model_logit if flip_labels else model_logit
    model_prob = 1.0 / (1.0 + np.exp(-model_logit))
    true_prob = 1.0 / (1.0 + np.exp(-true_logit))
    y = (rng.random(size=n) < true_prob).astype(int)
    pred = (model_prob >= 0.5).astype(int)

    df = pd.DataFrame({"x1": x1, "x2": x2, "cat": cat})
    if miss_rate > 0:
        df.loc[rng.random(size=n) < miss_rate, "x2"] = np.nan
    df["target"] = y if include_labels else np.nan
    df["prediction"] = pred
    df["probability"] = np.clip(model_prob, 0.0, 1.0)
    return df


@pytest.fixture()
def default_config() -> Config:
    return Config(seed=42)
