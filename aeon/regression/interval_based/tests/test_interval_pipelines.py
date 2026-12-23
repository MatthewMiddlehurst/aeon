"""Test interval pipelines."""

import numpy as np
import pytest
from sklearn.svm import SVR

from aeon.regression.interval_based import RandomIntervalRegressor
from aeon.testing.testing_data import (
    EQUAL_LENGTH_UNIVARIATE_REGRESSION,
    UNEQUAL_LENGTH_UNIVARIATE_REGRESSION,
)
from aeon.testing.utils.estimator_checks import _assert_predict_labels


@pytest.mark.parametrize("cls", [RandomIntervalRegressor])
def test_interval_pipeline_classifiers(cls):
    """Test the random interval regressors."""
    X_train, y_train = EQUAL_LENGTH_UNIVARIATE_REGRESSION["numpy3D"]["train"]
    X_test, y_test = EQUAL_LENGTH_UNIVARIATE_REGRESSION["numpy3D"]["test"]

    params = cls._get_test_params()
    if isinstance(params, list):
        params = params[0]
    params.update({"estimator": SVR()})

    reg = cls(**params)
    reg.fit(X_train, y_train)
    pred = reg.predict(X_test)
    _assert_predict_labels(pred, X_test)


def test_random_interval_regressor_fit_equal_predict_unequal():
    """Test the default estimator predicts unequal length after an equal length fit."""
    X_train, y_train = EQUAL_LENGTH_UNIVARIATE_REGRESSION["numpy3D"]["train"]
    X_test, _ = UNEQUAL_LENGTH_UNIVARIATE_REGRESSION["np-list"]["test"]
    X_test = [X_test[0][:, :4], np.tile(X_test[1], 3)] + X_test[2:]

    reg = RandomIntervalRegressor(n_intervals=5, random_state=0)
    reg.fit(X_train, y_train)
    assert np.isnan(reg._transformer.transform(X_test)[0]).any()
    _assert_predict_labels(reg.predict(X_test), X_test)
