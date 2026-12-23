"""Interval extraction test code."""

import numpy as np
import pytest

from aeon.testing.data_generation import (
    make_example_3d_numpy,
    make_example_3d_numpy_list,
)
from aeon.transformations.collection import AutocorrelationFunctionTransformer
from aeon.transformations.collection.feature_based import Catch22, SevenNumberSummary
from aeon.transformations.collection.interval_based import (
    RandomIntervals,
    SupervisedIntervals,
)
from aeon.utils.numba.stats import row_mean, row_median


def test_interval_prune():
    """Test pruning of intervals by the RandomIntervals transformer."""
    X, y = make_example_3d_numpy(random_state=0, n_channels=2, n_timepoints=10)

    rit = RandomIntervals(
        features=[row_mean, row_median],
        n_intervals=10,
        random_state=0,
    )
    X_t = rit.fit_transform(X, y)

    assert X_t.shape == (10, 16)
    assert rit.transform(X).shape == (10, 16)


def test_random_interval_transformer():
    """Test the RandomIntervals transformer output."""
    X, y = make_example_3d_numpy(random_state=0, n_channels=2, n_timepoints=20)

    rit = RandomIntervals(
        features=SevenNumberSummary(),
        n_intervals=5,
        random_state=0,
    )
    X_t = rit.fit_transform(X, y)

    assert X_t.shape == (10, 35)
    assert rit.transform(X).shape == (10, 35)


def test_supervised_transformers():
    """Test the SupervisedIntervals transformer output."""
    X, y = make_example_3d_numpy(random_state=0)

    sit = SupervisedIntervals(
        features=[
            Catch22(
                features=["DN_HistogramMode_5", "SB_BinaryStats_mean_longstretch1"]
            ),
            row_mean,
        ],
        n_intervals=2,
        random_state=0,
    )
    X_t = sit.fit_transform(X, y)

    assert X_t.shape == (X.shape[0], 8)


@pytest.mark.parametrize(
    "dtype",
    ["int16", "int32", "int64", "float32", "float64"],
)
@pytest.mark.parametrize("normalise_for_search", [True, False])
def test_supervised_intervals_preserves_float_precision(dtype, normalise_for_search):
    """Check precision, selected intervals and values agree between fit paths."""
    X, y = make_example_3d_numpy(
        random_state=0,
        n_channels=2,
        n_timepoints=20,
    )
    X = X.astype(dtype)
    assert np.all(np.ptp(X, axis=2) > 0)

    expected_dtype = np.float32 if dtype == "float32" else np.float64

    sit = SupervisedIntervals(
        features=[row_mean, row_median],
        n_intervals=2,
        random_state=0,
        normalise_for_search=normalise_for_search,
    )
    sit.fit(X, y)
    Xt = sit.transform(X)

    sit_fit_transform = SupervisedIntervals(
        features=[row_mean, row_median],
        n_intervals=2,
        random_state=0,
        normalise_for_search=normalise_for_search,
    )
    Xt_fit_transform = sit_fit_transform.fit_transform(X, y)

    assert sit.intervals_ == sit_fit_transform.intervals_
    assert Xt.shape == Xt_fit_transform.shape == (X.shape[0], len(sit.intervals_))
    assert Xt.shape[1] > 0
    assert Xt.dtype == expected_dtype
    assert Xt_fit_transform.dtype == expected_dtype
    rtol = 1e-6 if dtype == "float32" else 1e-12
    np.testing.assert_allclose(Xt, Xt_fit_transform, rtol=rtol, atol=0)


@pytest.mark.parametrize("dilation", [None, 2])
def test_random_intervals_unequal_length(dilation):
    """Test intervals which do not fit in a series are NaN in both transforms."""
    X, y = make_example_3d_numpy_list(
        n_cases=10,
        n_channels=2,
        min_n_timepoints=20,
        max_n_timepoints=30,
        random_state=0,
    )
    X[0] = X[0][:, :5]

    rit = RandomIntervals(
        n_intervals=20,
        features=[SevenNumberSummary(), row_mean],
        dilation=dilation,
        random_state=0,
    )
    X_t = rit.fit_transform(X, y)
    n_timepoints = max(x.shape[1] for x in X)

    assert rit.n_timepoints_ == n_timepoints
    assert {scale for scale, _ in rit._interval_modes} == {True, False}

    n_missing = {True: 0, False: 0}
    col = 0
    for interval, (scale, _) in zip(rit.intervals_, rit._interval_modes):
        start, end, channel, feature, step = interval
        n_features = 1 if feature is row_mean else 7
        for i, x in enumerate(X):
            if scale:
                ratio = x.shape[1] / n_timepoints
                values = x[channel, round(start * ratio) : round(end * ratio) : step]
                missing = len(values) < 3
            else:
                values = x[channel, start:end:step]
                missing = len(values) == 0

            features = X_t[i, col : col + n_features]
            if missing:
                assert np.isnan(features).all()
                n_missing[scale] += 1
            else:
                assert not np.isnan(features).any()
                # padded intervals are not directly comparable
                if feature is row_mean and (scale or x.shape[1] >= end):
                    np.testing.assert_allclose(features, values.mean())
        col += n_features

    assert n_missing[True] > 0 and n_missing[False] > 0

    np.testing.assert_array_equal(X_t, rit.transform(X))
    np.testing.assert_array_equal(X_t, rit.fit(X, y).transform(X))
    # the features for a series should not depend on the rest of the collection
    np.testing.assert_allclose(X_t, np.vstack([rit.transform([x]) for x in X]))


def test_random_intervals_fit_equal_transform_unequal():
    """Test shorter and longer series are transformed after an equal length fit."""
    X, y = make_example_3d_numpy(n_cases=10, n_timepoints=20, random_state=0)
    rit = RandomIntervals(
        n_intervals=10, features=[SevenNumberSummary(), row_mean], random_state=0
    )
    X_t = rit.fit_transform(X, y)
    starts = np.repeat(
        [interval[0] for interval in rit.intervals_], [7, 1] * rit.n_intervals_
    )

    longer = np.concatenate([X[0], X[1]], axis=1)
    X_t2 = rit.transform([X[0], longer, X[0][:, :8]])

    np.testing.assert_allclose(X_t2[:2], X_t[[0, 0]])
    np.testing.assert_array_equal(np.isnan(X_t2[2]), starts >= 8)
    assert 0 < np.isnan(X_t2[2]).sum() < len(starts)

    # equal length collections which differ in length from the fit data
    np.testing.assert_allclose(rit.transform(longer[np.newaxis]), X_t[:1])
    np.testing.assert_array_equal(rit.transform(X[:1, :, :8])[0], X_t2[2])


def test_random_intervals_unequal_length_transformer_support():
    """Test unequal length is only supported if all transformer features do."""
    X, y = make_example_3d_numpy_list(n_cases=5, random_state=0)

    rit = RandomIntervals(features=[row_mean, AutocorrelationFunctionTransformer()])
    assert not rit.get_tag("capability:unequal_length")
    with pytest.raises(ValueError, match="cannot handle these characteristics"):
        rit.fit(X, y)
