"""Regression tests for segmentation estimator checks."""

import pytest

from aeon.testing.estimator_checking._yield_segmentation_checks import (
    check_segmenter_base_functionality,
)
from aeon.testing.mock_estimators import MockSegmenter, MockSegmenterWithScores


def test_segmenter_fit_is_empty_contract(monkeypatch):
    """Reject a segmenter that declares an implemented fit method empty."""
    check_segmenter_base_functionality(MockSegmenter)
    monkeypatch.setitem(MockSegmenter._tags, "fit_is_empty", True)
    with pytest.raises(AssertionError, match="fit_is_empty"):
        check_segmenter_base_functionality(MockSegmenter)


def test_segmenter_predict_scores_requires_mixin(monkeypatch):
    """Reject a segmenter with _predict_scores but not SegmenterScoresMixin."""
    check_segmenter_base_functionality(MockSegmenter)
    monkeypatch.setattr(
        MockSegmenter, "_predict_scores", lambda self, X: X, raising=False
    )
    with pytest.raises(AssertionError, match="SegmenterScoresMixin"):
        check_segmenter_base_functionality(MockSegmenter)


def test_segmenter_predict_scores_not_overridden(monkeypatch):
    """Reject a segmenter that overrides the final predict_scores."""
    check_segmenter_base_functionality(MockSegmenterWithScores)
    monkeypatch.setattr(MockSegmenterWithScores, "predict_scores", lambda self, X: X)
    with pytest.raises(AssertionError):
        check_segmenter_base_functionality(MockSegmenterWithScores)
