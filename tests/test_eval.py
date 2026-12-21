import numpy as np

from batoken.eval import (
    dead_token_fraction,
    paired_bootstrap,
    steps_stable,
    synonym_rate,
    tm_score,
    usage_entropy,
)


def test_bootstrap_detects_a_real_difference():
    rng = np.random.default_rng(0)
    b = rng.normal(1.0, 0.1, 200)
    a = b - 0.05 + rng.normal(0, 0.01, 200)
    r = paired_bootstrap(a, b, n_resamples=2000)
    assert r["diff"] < 0 and r["ci95"][1] < 0 and r["p"] < 0.01


def test_vocabulary_metrics():
    assert np.isclose(usage_entropy([0, 1, 2, 3], 4), 1.0)
    assert dead_token_fraction([0, 0, 1], 4) == 0.5
    g = [np.eye(3), np.eye(3) + 1e-3, np.eye(3) * 3]
    assert np.isclose(synonym_rate(g, 0.1), 1 / 3)
    assert steps_stable([True, True, False, True]) == 2


def test_tm_score_identity():
    x = np.random.default_rng(1).normal(size=(50, 3)) * 10
    assert np.isclose(tm_score(x, x), 1.0)
