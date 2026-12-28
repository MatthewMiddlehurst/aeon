"""Unit tests for the prevalidated ridge classifier."""

import numpy as np
import pytest
from sklearn.utils.validation import check_is_fitted

from aeon.classification.convolution_based import HydraClassifier
from aeon.classification.sklearn import PrevalidatedRidgeClassifier
from aeon.testing.data_generation import (
    make_example_2d_numpy_collection,
    make_example_3d_numpy,
)
from aeon.utils.validation._dependencies import _check_soft_dependencies


def test_prevalidated_ridge_classifier_lifecycle_binary():
    """Test the full estimator lifecycle on a small binary problem."""
    X = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.2, 0.1, 1.0],
            [0.9, 0.8, 1.0],
        ],
        dtype=np.float32,
    )
    y = np.array(["a", "a", "b", "b", "a", "b"])
    lambdas = np.logspace(-2, 2, 5).astype(np.float32)

    clf = PrevalidatedRidgeClassifier(lambdas=lambdas)
    result = clf.fit(X, y)

    preds = clf.predict(X)
    proba = clf.predict_proba(X)

    assert preds.shape == (X.shape[0],)
    assert proba.shape == (X.shape[0], 2)
    assert set(preds).issubset(set(y))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert np.all((proba >= 0.0) & (proba <= 1.0))
    np.testing.assert_array_equal(preds, clf.classes_[np.argmax(proba, axis=1)])
    assert result is clf
    check_is_fitted(clf)
    assert clf.lambda_ in lambdas
    assert clf.scale_.shape == ()
    assert clf.mask_.shape == (X.shape[1],)
    np.testing.assert_array_equal(clf.mask_, [False, False, True])
    assert clf.coef_.shape == (2, X.shape[1])
    np.testing.assert_array_equal(clf.coef_[:, clf.mask_], 0.0)
    assert clf.intercept_.shape == (2,)
    np.testing.assert_array_equal(clf.classes_, np.array(["a", "b"]))


def test_prevalidated_ridge_classifier_lifecycle_multiclass():
    """Test the full estimator lifecycle on a small multiclass problem."""
    X = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [2.0, 0.0],
            [2.0, 1.0],
        ],
        dtype=np.float32,
    )
    y = np.array([0, 1, 2, 0, 1, 2])

    clf = PrevalidatedRidgeClassifier(lambdas=np.logspace(-2, 2, 5).astype(np.float32))
    clf.fit(X, y)

    preds = clf.predict(X)
    proba = clf.predict_proba(X)

    assert preds.shape == (X.shape[0],)
    assert proba.shape == (X.shape[0], 3)
    assert set(preds).issubset(set(y))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert np.all((proba >= 0.0) & (proba <= 1.0))
    np.testing.assert_array_equal(preds, clf.classes_[np.argmax(proba, axis=1)])
    assert clf.coef_.shape == (3, X.shape[1])
    assert clf.intercept_.shape == (3,)
    np.testing.assert_array_equal(clf.classes_, np.array([0, 1, 2]))


def test_prevalidated_ridge_classifier_n_lt_p_with_low_variance_columns():
    """Test the high-dimensional path and removal of low-variance columns."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 10)).astype(np.float32)
    X[:, 0] = 1.0
    X[:, 1] = np.linspace(0.0, 1e-7, X.shape[0], dtype=np.float32)
    y = np.array([0, 1, 0, 1, 0, 1])

    clf = PrevalidatedRidgeClassifier(lambdas=np.array([0.1, 1.0], dtype=np.float32))
    clf.fit(X, y)

    proba = clf.predict_proba(X)
    np.testing.assert_array_equal(
        clf.predict(X), clf.classes_[np.argmax(proba, axis=1)]
    )
    np.testing.assert_array_equal(clf.mask_[:2], [True, True])
    assert not np.any(clf.mask_[2:])
    assert clf.n_cases_ == X.shape[0]
    assert clf.n_atts_ == X.shape[1]
    assert clf.coef_.shape == (2, X.shape[1])
    np.testing.assert_array_equal(clf.coef_[:, clf.mask_], 0.0)
    assert clf.intercept_.shape == (2,)


def test_prevalidated_ridge_classifier_public_coefficients_reproduce_proba():
    """Test that sklearn-style fitted attributes reproduce probabilities."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(12, 5)).astype(np.float32)
    X[:, 2] = 3.0
    y = np.array([0, 1, 2] * 4)

    clf = PrevalidatedRidgeClassifier(lambdas=np.array([0.1, 1.0])).fit(X, y)

    logits = X @ clf.coef_.T + clf.intercept_
    log_eps = np.log(np.finfo(np.float32).eps)
    exp_logits = np.exp(logits.clip(log_eps, -log_eps))
    expected = exp_logits / exp_logits.sum(axis=1, keepdims=True)

    np.testing.assert_allclose(clf.predict_proba(X), expected, atol=1e-6)


@pytest.mark.parametrize(
    "X",
    [
        [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [2, 1]],
        np.zeros((6, 2)),
    ],
)
def test_prevalidated_ridge_classifier_uninformative_features(X):
    """Test class proportions are predicted if the features do not help the loss."""
    clf = PrevalidatedRidgeClassifier().fit(X, [0, 1, 2, 0, 1, 2])

    assert clf.scale_ >= 0
    np.testing.assert_allclose(clf.best_loss_, 6 * np.log(3), rtol=1e-5)
    np.testing.assert_allclose(clf.predict_proba(X), 1 / 3, rtol=1e-5)


@pytest.mark.parametrize("n_atts", [5, 60])
def test_prevalidated_ridge_classifier_shift_invariant(n_atts):
    """Test adding a constant to the features does not change the predictions."""
    rng = np.random.default_rng(0)
    y = np.arange(40) % 2
    X = rng.normal(size=(40, n_atts)) + y[:, None]

    proba = PrevalidatedRidgeClassifier().fit(X, y).predict_proba(X)
    shifted = PrevalidatedRidgeClassifier().fit(X + 10, y).predict_proba(X + 10)

    np.testing.assert_allclose(shifted, proba, atol=1e-3)


@pytest.mark.parametrize("lambdas", [[], [0.0, 1.0], [-1.0, 1.0], [1.0, np.inf]])
def test_prevalidated_ridge_classifier_invalid_lambdas(lambdas):
    """Test invalid lambda grids are rejected early."""
    X = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]], dtype=np.float32)
    y = np.array(["a", "a", "b", "b"])

    with pytest.raises(ValueError, match="lambdas must contain"):
        PrevalidatedRidgeClassifier(lambdas=lambdas).fit(X, y)


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("n_atts, lambda_", [(4, 1.0), (1000, 1e-3)])
def test_prevalidated_ridge_classifier_against_leave_one_out(
    n_classes, n_atts, lambda_
):
    """Test the fitted model and best_loss_ against refitting without each case."""
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(n_classes), [30, 15, 5][:n_classes])
    X = rng.normal(size=(len(y), n_atts)) + 0.3 * y[:, None] + 2
    X[1] = X[0]

    clf = PrevalidatedRidgeClassifier(lambdas=[lambda_]).fit(X, y)

    Y = 2.0 * (y[:, None] == np.arange(n_classes)) - 1.0

    def _ridge_features(train, test):
        """Ridge prediction without the intercept, centred on the train cases."""
        X_mean = X[train].mean(0)
        Xc = X[train] - X_mean
        W = np.linalg.solve(
            Xc.T @ Xc + lambda_ * np.eye(n_atts),
            Xc.T @ (Y[train] - Y[train].mean(0)),
        )
        return (X[test] - X_mean) @ W

    def _log_proba(features):
        Z = float(clf.scale_) * features + Y.mean(0)
        return Z - np.log(np.exp(Z).sum(1, keepdims=True))

    cases = np.arange(len(y))
    loo = np.array([_ridge_features(np.delete(cases, i), i) for i in cases])
    expected_loss = -_log_proba(loo)[cases, y].sum()
    expected_proba = np.exp(_log_proba(_ridge_features(cases, cases)))

    assert clf.scale_ > 0
    np.testing.assert_allclose(clf.best_loss_, expected_loss, rtol=1e-3)
    np.testing.assert_allclose(clf.predict_proba(X), expected_proba, atol=1e-3)


@pytest.mark.parametrize(
    "X, match",
    [
        (np.eye(4) * 1e19, "overflows float32"),
        (np.eye(4) * 1e39, "infinity"),
        (np.ones((4, 2, 4)), "not a time series classifier"),
    ],
)
def test_prevalidated_ridge_classifier_invalid_X(X, match):
    """Test values too large for float32 and multivariate 3D input are rejected."""
    with pytest.raises(ValueError, match=match):
        PrevalidatedRidgeClassifier().fit(X, [0, 1, 0, 1])


def test_prevalidated_ridge_classifier_univariate_3d():
    """Test univariate 3D collections are treated as 2D tabular data."""
    X, y = make_example_2d_numpy_collection(n_cases=10, n_timepoints=8, random_state=0)

    clf = PrevalidatedRidgeClassifier().fit(X[:, np.newaxis, :], y)
    expected = PrevalidatedRidgeClassifier().fit(X, y).predict_proba(X)

    np.testing.assert_array_equal(clf.predict_proba(X[:, np.newaxis, :]), expected)


@pytest.mark.skipif(
    not _check_soft_dependencies("torch", severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_prevalidated_ridge_classifier_hydra_estimator():
    """Test use as the Hydra estimator, which passes 2D torch tensors."""
    X, y = make_example_3d_numpy(n_cases=10, n_timepoints=20, random_state=0)

    clf = HydraClassifier(
        n_groups=4, random_state=0, estimator=PrevalidatedRidgeClassifier()
    ).fit(X, y)

    assert clf.predict_proba(X).shape == (10, 2)
