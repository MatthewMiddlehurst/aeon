"""Test the multi-comparison-matrix visualisation."""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from aeon.utils.validation._dependencies import _check_soft_dependencies
from aeon.visualisation.results._mcm import (
    _re_order_comparates,
    create_multi_comparison_matrix,
)


@pytest.mark.skipif(
    not _check_soft_dependencies("matplotlib", severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_mcm():
    """Test the multi-comparison-matrix visualisation."""
    import matplotlib.pyplot as plt

    df = pd.DataFrame(
        np.random.rand(10, 3),  # 10 rows, 3 columns of random numbers
        columns=["Classifier1", "Classifier2", "Classifier3"],
    )
    fig = create_multi_comparison_matrix(df)
    assert isinstance(fig, plt.Figure)


@pytest.mark.skipif(
    not _check_soft_dependencies("matplotlib", severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_mcm_original_pvalue():
    """Test the multi-comparison-matrix visualisation."""
    import matplotlib.pyplot as plt

    df = pd.DataFrame(
        np.random.rand(10, 3),  # 10 rows, 3 columns of random numbers
        columns=["Classifier1", "Classifier2", "Classifier3"],
    )
    fig = create_multi_comparison_matrix(
        df, pvalue_test_params={"zero_method": "pratt", "alternative": "two-sided"}
    )
    assert isinstance(fig, plt.Figure)


@pytest.mark.skipif(
    not _check_soft_dependencies("matplotlib", severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_mcm_file_save():
    """Test file save  in different formats."""
    import matplotlib.pyplot as plt

    df = pd.DataFrame(
        np.random.rand(10, 3),  # 10 rows, 3 columns of random numbers
        columns=["Classifier1", "Classifier2", "Classifier3"],
    )
    with tempfile.TemporaryDirectory() as tmp:
        prefix = os.path.join(tmp, "test")
        fig = create_multi_comparison_matrix(
            df,
            save_path=prefix,
            formats=("pdf", "png", "csv", "json", "tex"),
            pvalue_correction="Holm",
        )
        assert isinstance(fig, plt.Figure)


@pytest.mark.skipif(
    not _check_soft_dependencies("matplotlib", severity="none"),
    reason="skip test if required soft dependency not available",
)
@pytest.mark.parametrize(
    "order_stats",
    ["average-statistic", "average-rank", "max-wins", "amean-amean", "pvalue"],
)
def test_mcm_order_stats(order_stats):
    """Test every order_stats option."""
    import matplotlib.pyplot as plt

    df = pd.DataFrame(
        np.random.rand(10, 3),  # 10 rows, 3 columns of random numbers
        columns=["Classifier1", "Classifier2", "Classifier3"],
    )
    fig = create_multi_comparison_matrix(df, order_stats=order_stats)
    assert isinstance(fig, plt.Figure)


@pytest.mark.parametrize("higher_stat_better", [True, False])
def test_mcm_average_rank_order(higher_stat_better):
    """Test average-rank puts the best comparate first for both metric directions."""
    accuracy = pd.DataFrame(
        [[0.9, 0.8, 0.7], [0.8, 0.9, 0.7], [0.6, 0.5, 0.5]],
        columns=["A", "B", "C"],
    )
    df = accuracy if higher_stat_better else 1 - accuracy
    analysis = {
        "order-stats": "average-rank",
        "order_stats_increasing": True,
        "higher_stat_better": higher_stat_better,
        "comparate-names": ["C", "B", "A"],
        "n-comparates": 3,
        "n-datasets": 3,
    }
    _re_order_comparates(df[["C", "B", "A"]], analysis)
    assert analysis["ordered-comparate-names"] == ["A", "B", "C"]
