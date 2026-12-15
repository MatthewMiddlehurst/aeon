"""Simple ClaSP test."""

__maintainer__ = []
__all__ = []

import numpy as np
import pytest

from aeon.datasets import load_gun_point_segmentation
from aeon.segmentation import ClaSPSegmenter


def test_clasp_sparse():
    """Test ClaSP sparse segmentation.

    Check if the predicted change points match.
    """
    # load the test dataset
    ts, period_size, cps = load_gun_point_segmentation()

    # compute a ClaSP segmentation
    clasp = ClaSPSegmenter(period_size, n_cps=1)
    clasp.fit(ts)
    found_cps = clasp.predict(ts)
    scores = clasp.predict_scores(ts)

    assert len(found_cps) == 1 and found_cps[0] == 893
    # one score per time point, with the maximum at the change point
    assert scores.shape == (len(ts),)
    assert np.argmax(scores) == found_cps[0]
    assert scores[found_cps[0]] > 0.74


def test_clasp_predict_profiles():
    """Test predict_profiles returns a full length profile for each change point."""
    ts, period_size, _ = load_gun_point_segmentation()

    clasp = ClaSPSegmenter(period_size, n_cps=3)
    found_cps = clasp.fit_predict(ts)
    profiles = clasp.predict_profiles(ts)

    assert len(found_cps) == 3
    assert profiles.shape == (3, len(ts))
    np.testing.assert_array_equal(np.argmax(profiles, axis=1), found_cps)
    np.testing.assert_array_equal(profiles[0], clasp.predict_scores(ts))


def test_clasp_scores_below_half():
    """Test padding does not move the maximum when the whole profile is below 0.5."""
    X = np.random.default_rng(0).normal(size=50)

    clasp = ClaSPSegmenter(10)
    found_cps = clasp.fit_predict(X)
    scores = clasp.predict_scores(X)

    assert scores.max() < 0.5
    assert np.argmax(scores) == found_cps[0]


def test_clasp_series_too_short():
    """Test output when the series is too short for the period length."""
    X = np.arange(8.0)
    clasp = ClaSPSegmenter(10).fit(X)

    with pytest.warns(UserWarning, match="Period-Length is larger"):
        assert clasp.predict(X).shape == (0,)
    with pytest.warns(UserWarning, match="Period-Length is larger"):
        assert clasp.predict_profiles(X).shape == (0, 8)
    with pytest.warns(UserWarning, match="Period-Length is larger"):
        scores = clasp.predict_scores(X)
    assert scores.shape == (8,) and np.isnan(scores).all()
