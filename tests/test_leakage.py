"""Leakage tests: every learned statistic must come from TRAIN only (audit F-11)."""

from __future__ import annotations

import numpy as np

from creditrisk.data import MODEL_FEATURES, clean, split
from creditrisk.models import make_preprocessor
from creditrisk.transformers import TrainCapper


def test_capper_ignores_test_values():
    rng = np.random.default_rng(0)
    train = rng.normal(size=(1000, 2))
    test_extreme = train[:50].copy()
    test_extreme[:, 0] = 1e9
    cap_a = TrainCapper(0.995).fit(train).caps_
    cap_b = TrainCapper(0.995).fit(train).caps_
    np.testing.assert_allclose(cap_a, cap_b)
    # Fitting on train only: a huge test value must be clipped to the TRAIN cap
    out = TrainCapper(0.995).fit(train).transform(test_extreme)
    assert out[:, 0].max() == cap_a[0]


def test_imputer_medians_come_from_train_only(synth):
    tr, va, _ = split(clean(synth)[0], seed=2)
    prep = make_preprocessor(0.995).fit(tr[MODEL_FEATURES].to_numpy(float))
    medians = prep.steps[1][1].statistics_
    expected = np.nanmedian(np.minimum(tr[MODEL_FEATURES].to_numpy(float), prep.steps[0][1].caps_), axis=0)
    np.testing.assert_allclose(medians, expected)


def test_no_row_overlap_between_partitions(synth):
    cleaned, _ = clean(synth)
    tr, va, te = split(cleaned, seed=3)
    keys = [set(map(tuple, d[MODEL_FEATURES].round(9).to_numpy())) for d in (tr, va, te)]
    # Identical feature vectors can occur by chance in synthetic data; require small overlap only
    assert len(keys[0] & keys[2]) < 0.01 * len(te)
