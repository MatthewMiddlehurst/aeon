"""ClaSP (Classification Score Profile) Segmentation."""

import warnings

__maintainer__ = []
__all__ = ["ClaSPSegmenter", "find_dominant_window_sizes"]
from queue import PriorityQueue

import numpy as np
import pandas as pd

from aeon.segmentation.base import BaseSegmenter, SegmenterScoresMixin
from aeon.transformations.series import ClaSPTransformer
from aeon.utils.validation import check_n_jobs


def find_dominant_window_sizes(X, offset: float = 0.05):
    """Determine the Window-Size using dominant FFT-frequencies.

    Parameters
    ----------
    X : array-like, shape=[n]
        a single univariate time series of length n
    offset : float
        Exclusion Radius

    Returns
    -------
    trivial_match: bool
        If the candidate change point is a trivial match
    """
    fourier = np.absolute(np.fft.fft(X))
    freqs = np.fft.fftfreq(X.shape[0], 1)

    coefs = []
    window_sizes = []

    for coef, freq in zip(fourier, freqs):
        if coef and freq > 0:
            coefs.append(coef)
            window_sizes.append(1 / freq)

    coefs = np.array(coefs)
    window_sizes = np.asarray(window_sizes, dtype=np.int64)

    idx = np.argsort(coefs)[::-1]
    return next(
        (
            int(window_size / 2)
            for window_size in window_sizes[idx]
            if window_size in range(20, int(X.shape[0] * offset))
        ),
        window_sizes[idx[0]],
    )


def _is_trivial_match(
    candidate: int, change_points, n_timepoints: int, exclusion_radius: float = 0.05
):
    """Check if a candidate change point is in close proximity to other change points.

    Parameters
    ----------
    candidate : int
        A single candidate change point. Will be chosen if non-trivial match based
        on exclusion_radius.
    change_points : list, dtype=int
        List of change points chosen so far
    n_timepoints : int
        Total length
    exclusion_radius : float
        Exclusion Radius for change points to be non-trivial matches

    Returns
    -------
    trivial_match: bool
        If the 'candidate' change point is a trivial match to the ones in change_points
    """
    change_points = [0] + change_points + [n_timepoints]
    exclusion_zone = np.int64(n_timepoints * exclusion_radius)

    for change_point in change_points:
        left_begin = max(0, change_point - exclusion_zone)
        right_end = min(n_timepoints, change_point + exclusion_zone)
        if candidate in range(left_begin, right_end):
            return True

    return False


def _pad_profile(profile, n_timepoints):
    """Extend a profile of subsequences to one value for each time point.

    Repeats the last value, as ``ClaSPTransformer`` does for the exclusion zone at the
    end of the profile. This never moves the maximum, whereas 0.5 would if the whole
    profile is below it, and NaN always would.
    """
    return np.pad(profile, (0, n_timepoints - len(profile)), mode="edge")


def _segmentation(
    X, clasp, n_change_points: int | None = None, exclusion_radius: float = 0.05
):
    """Segments the time series by extracting change points.

    Parameters
    ----------
    X : array-like, shape=[n]
        the univariate time series of length n to be segmented
    clasp :
        the transformer
    n_change_points : int
        the number of change points to find
    exclusion_radius : float
        the exclusion zone

    Returns
    -------
    Tuple (array-like, array-like):
        (predicted_change_points, clasp_profiles)
    """
    period_size = clasp.window_length
    queue = PriorityQueue()

    # compute global clasp
    profile = clasp.transform(X)
    queue.put(
        (
            -np.max(profile),
            [
                np.arange(X.shape[0]).tolist(),
                np.argmax(profile),
                _pad_profile(profile, X.shape[0]),
            ],
        )
    )

    profiles = []
    change_points = []

    for idx in range(n_change_points):
        # should not happen ... safety first
        if queue.empty() is True:
            break

        # get profile with highest change point score
        _, (profile_range, change_point, full_profile) = queue.get()

        change_points.append(change_point)
        profiles.append(full_profile)

        if idx == n_change_points - 1:
            break

        # create left and right local range
        left_range = np.arange(profile_range[0], change_point).tolist()
        right_range = np.arange(change_point, profile_range[-1]).tolist()

        for ranges in [left_range, right_range]:
            # create and enqueue left local profile
            exclusion_zone = np.int64(len(ranges) * exclusion_radius)
            if len(ranges) - period_size > 2 * exclusion_zone:
                profile = clasp.transform(X[ranges])
                change_point = np.argmax(profile)
                score = profile[change_point]

                full_profile = np.zeros(len(X))
                full_profile.fill(0.5)
                np.copyto(
                    full_profile[ranges[0] : ranges[0] + len(profile)],
                    profile,
                )

                global_change_point = ranges[0] + change_point

                if not _is_trivial_match(
                    global_change_point,
                    change_points,
                    X.shape[0],
                    exclusion_radius=exclusion_radius,
                ):
                    queue.put((-score, [ranges, global_change_point, full_profile]))

    return np.array(change_points), np.array(profiles)


class ClaSPSegmenter(SegmenterScoresMixin, BaseSegmenter):
    """ClaSP (Classification Score Profile) Segmentation.

    Using ClaSP [1]_, [2]_ for the CPD problem is straightforward: We first compute the
    profile and then choose its global maximum as the change point. The following CPDs
    are obtained using a bespoke recursive split segmentation algorithm.

    ``predict_scores`` returns the profile of the whole series, where higher scores
    indicate a more likely change point. It does not depend on ``n_cps``, and its
    maximum is the first change point found. ``predict_profiles`` returns the profile of
    every split. A profile has one value for each window of length ``period_length``, so
    the last ``period_length - 1`` time points repeat the last value. If the series is
    too short for ``period_length``, no change points are found and the scores are NaN.

    Parameters
    ----------
    period_length : int, default = 10
        Size of window for sliding, based on the period length of the data.
    n_cps : int, default = 1
        The number of change points to search.
    exclusion_radius : float
        Exclusion Radius for change points to be non-trivial matches.
    n_jobs : int, default=1
        Number of jobs to be used.

    References
    ----------
    .. [1] Schafer, Patrick and Ermshaus, Arik and Leser, Ulf. "ClaSP - Time Series
    Segmentation", CIKM, 2021.
    .. [2] Ermshaus, Arik, Sch"afer, Patrick and Leser, Ulf. ClaSP: parameter-free
    time series segmentation. Data Mining and Knowledge Discovery, 37, 2023.

    Examples
    --------
    >>> from aeon.segmentation import ClaSPSegmenter
    >>> from aeon.segmentation import find_dominant_window_sizes
    >>> from aeon.datasets import load_gun_point_segmentation
    >>> X, true_period_size, cps = load_gun_point_segmentation()
    >>> dominant_period_size = find_dominant_window_sizes(X)
    >>> clasp = ClaSPSegmenter(dominant_period_size, n_cps=1)
    >>> found_cps = clasp.fit_predict(X)
    >>> scores = clasp.predict_scores(X)
    >>> profiles = clasp.predict_profiles(X)
    """

    _tags = {"capability:multithreading": True, "fit_is_empty": True}

    def __init__(
        self,
        period_length: int = 10,
        n_cps: int = 1,
        exclusion_radius: float = 0.05,
        n_jobs: int = 1,
    ):
        self.period_length = int(period_length)
        self.n_cps = n_cps
        self.exclusion_radius = exclusion_radius
        self.n_jobs = n_jobs
        super().__init__(axis=1, n_segments=n_cps + 1)

    def _predict(self, X: np.ndarray):
        """Create annotations on test/deployment data.

        Parameters
        ----------
        X : np.ndarray
            1D time series to be segmented.

        Returns
        -------
        np.ndarray
            Change points found in X, in the order they were found.
        """
        found_cps, _ = self._run_clasp(X.squeeze())
        return found_cps

    def _predict_scores(self, X: np.ndarray) -> np.ndarray:
        """Return the ClaSP of the whole series.

        Parameters
        ----------
        X : np.ndarray
            1D time series to be segmented.

        Returns
        -------
        np.ndarray
            1D array of length ``n_timepoints``.
        """
        X = X.squeeze()
        if self._is_too_short(X):
            return np.full(len(X), np.nan)
        return _pad_profile(self._get_transformer().fit_transform(X), len(X))

    def predict_profiles(self, X, axis=1):
        """Return the ClaSP of each split made to find the change points of X.

        Parameters
        ----------
        X : One of ``VALID_SERIES_INPUT_TYPES``
            Input time series.
        axis : int or None, default = 1
            Axis of the time points if X is 2D, see ``predict``.

        Returns
        -------
        np.ndarray
            2D array of shape ``(n_found_cps, n_timepoints)``, with one profile for
            each change point returned by ``predict`` and in the same order. The first
            is the profile of the whole series, as returned by ``predict_scores``. The
            others cover only the segment being split, and are 0.5 elsewhere.
        """
        if axis is None:
            axis = self.axis
        X = self._preprocess_series(X, axis, False)
        _, profiles = self._run_clasp(X.squeeze())
        return profiles

    def _is_too_short(self, X):
        """Check if X is too short for the period length, and warn if it is."""
        too_short = len(X) - self.period_length < 2 * self.exclusion_radius * len(X)
        if too_short:
            warnings.warn(
                "Period-Length is larger than size of the time series", stacklevel=1
            )
        return too_short

    def _get_transformer(self):
        return ClaSPTransformer(
            window_length=self.period_length,
            exclusion_radius=self.exclusion_radius,
            n_jobs=check_n_jobs(self.n_jobs),
        )

    def _run_clasp(self, X):
        if self._is_too_short(X):
            return np.empty(0, dtype=np.int64), np.empty((0, len(X)))

        return _segmentation(
            X,
            self._get_transformer().fit(X),
            n_change_points=self.n_cps,
            exclusion_radius=self.exclusion_radius,
        )

    def _get_interval_series(self, X, found_cps):
        """Get the segmentation results based on the found change points.

        Parameters
        ----------
        X :         array-like, shape = [n]
        Univariate time-series data to be segmented.
        found_cps : array-like, shape = [n_cps] The found change points found

        Returns
        -------
        IntervalIndex:
            Segmentation based on found change points

        """
        cps = np.array(found_cps)
        start = np.insert(cps, 0, 0)
        end = np.append(cps, len(X))
        return pd.IntervalIndex.from_arrays(start, end)

    @classmethod
    def _get_test_params(cls, parameter_set: str = "default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return `"default"` set.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            `MyClass(**params)` or `MyClass(**params[i])` creates a valid test instance.
        """
        return {"period_length": 5, "n_cps": 1}
