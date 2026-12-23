"""Random interval features.

A transformer for the extraction of features on randomly selected intervals.
"""

__maintainer__ = []
__all__ = ["RandomIntervals"]

import numpy as np
from joblib import delayed
from sklearn.utils import check_random_state

from aeon.base._base import _clone_estimator
from aeon.transformations.base import BaseTransformer
from aeon.transformations.collection.base import BaseCollectionTransformer
from aeon.transformations.collection.interval_based._interval_features import (
    _fit_feature,
    _fit_transform_feature,
    _transform_feature,
)
from aeon.utils._parallel import _run_jobs
from aeon.utils.numba.stats import (
    row_mean,
    row_median,
    row_numba_max,
    row_numba_min,
    row_quantile25,
    row_quantile75,
    row_std,
)
from aeon.utils.validation import check_n_jobs
from aeon.utils.validation.collection import is_equal_length


class RandomIntervals(BaseCollectionTransformer):
    """Random interval feature transformer.

    Extracts intervals with random length, position and channel from series in fit.
    Transforms each interval subseries using the given transformer(s)/features and
    concatenates them into a feature vector in transform.

    Identical intervals are pruned at the end of fit, as such the number of features may
    be less than expected from n_intervals.

    The output type is a 2D numpy array where rows are input cases and columns are
    the concatenated interval features.

    For unequal length series, interval positions are selected using the length of the
    longest series seen in fit. Each interval randomly uses one of two approaches to
    handle differing lengths, as described in [1]_:
        - Scale the interval start and end by the length of each series.
        - Use the same start and end for all series. Series which end inside the
          interval are padded with low amplitude noise.
    Features are NaN for series where the scaled interval is shorter than
    min_interval_length, or which end before the start of the unscaled interval.
    Intervals are always unscaled if the series seen in fit are equal length.

    Parameters
    ----------
    n_intervals : int, default=100,
        The number of intervals of random length, position and channel to be
        extracted.
    min_interval_length : int, default=3
        The minimum length of extracted intervals. Minimum value of 3.
    max_interval_length : int, default=3
        The maximum length of extracted intervals. Minimum value of min_interval_length.
    features : aeon transformer, a function taking a 2d numpy array parameter, or list
            of said transformers and functions, default=None
        Transformers and functions used to extract features from selected intervals.
        If None, defaults to [mean, median, min, max, std, 25% quantile, 75% quantile]
        Transformers must support unequal length series for the RandomIntervals to
        support them.
    dilation : int, list or None, default=None
        Add dilation to extracted intervals. No dilation is added if None or 1. If a
        list of ints, a random dilation value is selected from the list for each
        interval.

        The dilation value is selected after the interval star and end points. If the
        number of values in the dilated interval is less than the min_interval_length,
        the amount of dilation applied is reduced.
    random_state : None, int or instance of RandomState, default=None
        Seed or RandomState object used for random number generation.
        If random_state is None, use the RandomState singleton used by np.random.
        If random_state is an int, use a new RandomState instance seeded with seed.
    n_jobs : int, default=1
        The number of jobs to run in parallel for both `fit` and `transform` functions.
        `-1` means using all processors.
    parallel_backend : str, ParallelBackendBase instance or None, default=None
        Specify the parallelisation backend implementation in joblib, if None a 'prefer'
        value of "threads" is used by default.
        Valid options are "loky", "multiprocessing", "threading" or a custom backend.
        See the joblib Parallel documentation for more details.

    Attributes
    ----------
    n_cases_ : int
        The number of train cases.
    n_channels_ : int
        The number of channels per case.
    n_timepoints_ : int
        The length of each series, or of the longest series if unequal length.
    n_intervals_ : int
        The number of intervals extracted after pruning identical intervals.
    intervals_ : list of tuples
        Contains information for each feature extracted in fit. Each tuple contains the
        interval start, interval end, interval channel, the feature(s) extracted and
        the dilation.
        Length will be n_intervals*len(features).

    See Also
    --------
    SupervisedIntervals

    References
    ----------
    .. [1] Matthew Middlehurst and Anthony Bagnall. "Classifying unequal length time
       series with HIVE-COTE 2.0." 11th International Conference on Big Data Analytics
       (ICBDA), 2026. DOI: 10.1109/ICBDA69616.2026.11762848

    Examples
    --------
    >>> from aeon.transformations.collection.interval_based import RandomIntervals
    >>> from aeon.testing.data_generation import make_example_3d_numpy
    >>> X = make_example_3d_numpy(n_cases=4, n_channels=1, n_timepoints=8,
    ...                           return_y=False, random_state=0)
    >>> tnf = RandomIntervals(n_intervals=2, random_state=0)
    >>> tnf.fit(X)
    RandomIntervals(...)
    >>> print(tnf.transform(X)[0])
    [1.04753424 0.14925939 0.8473096  1.20552675 1.08976637 0.96853798
     1.14764656 1.07628806 0.18170775 0.8473096  1.29178823 1.08976637
     0.96853798 1.1907773 ]
    """

    _tags = {
        "output_data_type": "Tabular",
        "capability:multivariate": True,
        "capability:multithreading": True,
        "capability:unequal_length": True,
        "X_inner_type": ["np-list", "numpy3D"],
        "fit_is_empty": False,
        "algorithm_type": "interval",
    }

    def __init__(
        self,
        n_intervals=100,
        min_interval_length=3,
        max_interval_length=np.inf,
        features=None,
        dilation=None,
        random_state=None,
        n_jobs=1,
        parallel_backend=None,
    ):
        self.n_intervals = n_intervals
        self.min_interval_length = min_interval_length
        self.max_interval_length = max_interval_length
        self.features = features
        self.dilation = dilation
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.parallel_backend = parallel_backend

        super().__init__()

        features = features if isinstance(features, list) else [features]
        if any(
            isinstance(f, BaseTransformer)
            and not f.get_tag("capability:unequal_length", raise_error=False)
            for f in features
        ):
            self.set_tags(**{"capability:unequal_length": False})

    transformer_feature_skip = ["transform_features_", "_transform_features"]

    def _fit_transform(self, X, y=None):
        X, rng = self._fit_setup(X)

        # this transform is invoked once per representation per tree inside the
        # interval forests, always with n_jobs=1, so the sequential shortcut in
        # _run_jobs matters here
        fit = _run_jobs(
            [
                delayed(self._generate_interval)(
                    X,
                    y,
                    rng.randint(np.iinfo(np.int32).max),
                    True,
                )
                for _ in range(self.n_intervals)
            ],
            self._n_jobs,
            backend=self.parallel_backend,
            prefer="threads",
        )

        (
            intervals,
            modes,
            transformed_intervals,
        ) = zip(*fit)

        current = []
        kept_parts = []
        self.n_intervals_ = 0
        for i, interval in enumerate(intervals):
            new_interval = (
                interval[0][0],
                interval[0][1],
                interval[0][2],
                interval[0][4],
                modes[i][0],
            )
            if new_interval not in current:
                current.append(new_interval)
                self.intervals_.extend(interval)
                self._interval_modes.extend([modes[i]] * len(interval))
                self.n_intervals_ += 1
                kept_parts.append(transformed_intervals[i])

        # Concatenate once rather than growing Xt with a fresh copy per interval.
        return np.hstack(kept_parts)

    def _fit(self, X, y=None):
        X, rng = self._fit_setup(X)

        fit = _run_jobs(
            [
                delayed(self._generate_interval)(
                    X,
                    y,
                    rng.randint(np.iinfo(np.int32).max),
                    False,
                )
                for _ in range(self.n_intervals)
            ],
            self._n_jobs,
            backend=self.parallel_backend,
            prefer="threads",
        )

        (
            intervals,
            modes,
            _,
        ) = zip(*fit)

        current = []
        self.n_intervals_ = 0
        for i, mode in zip(intervals, modes):
            interval = (i[0][0], i[0][1], i[0][2], i[0][4], mode[0])
            if interval not in current:
                current.append(interval)
                self.intervals_.extend(i)
                self._interval_modes.extend([mode] * len(i))
                self.n_intervals_ += 1

        return self

    def _transform(self, X, y=None):
        if isinstance(X, list) and is_equal_length(X):
            X = np.asarray(X)

        if self._transform_features is None:
            transform_features = [None] * len(self.intervals_)
        else:
            count = 0
            transform_features = []
            for _ in range(self.n_intervals_):
                for feature in self._features:
                    if isinstance(feature, BaseTransformer):
                        nf = feature.n_transformed_features
                        transform_features.append(
                            self._transform_features[count : count + nf]
                        )
                        count += nf
                    else:
                        transform_features.append(self._transform_features[count])
                        count += 1

        transform = _run_jobs(
            [
                delayed(self._transform_interval)(
                    X,
                    i,
                    transform_features[i],
                )
                for i in range(len(self.intervals_))
            ],
            self._n_jobs,
            backend=self.parallel_backend,
            prefer="threads",
        )

        # Concatenate once rather than growing Xt with a fresh copy per interval.
        return np.hstack(transform)

    def _fit_setup(self, X):
        self.intervals_ = []
        # whether each interval is scaled to the series length and its padding seed
        self._interval_modes = []
        self._transform_features = None

        self._unequal_length = not is_equal_length(X)
        if isinstance(X, list) and not self._unequal_length:
            X = np.asarray(X)

        self.n_cases_ = len(X)
        self.n_channels_ = X[0].shape[0]
        self.n_timepoints_ = (
            max(x.shape[1] for x in X) if self._unequal_length else X.shape[2]
        )
        self._n_jobs = check_n_jobs(self.n_jobs)

        self._min_interval_length = self.min_interval_length
        if self.min_interval_length < 3:
            self._min_interval_length = 3

        self._max_interval_length = self.max_interval_length
        if self.max_interval_length < self._min_interval_length:
            self._max_interval_length = self._min_interval_length
        elif self.max_interval_length > self.n_timepoints_:
            self._max_interval_length = self.n_timepoints_

        self._features = self.features
        if self.features is None:
            self._features = [
                row_mean,
                row_std,
                row_numba_min,
                row_numba_max,
                row_median,
                row_quantile25,
                row_quantile75,
            ]
        elif not isinstance(self.features, list):
            self._features = [self.features]

        li = []
        for feature in self._features:
            if isinstance(feature, BaseTransformer):
                li.append(
                    _clone_estimator(
                        feature,
                        self.random_state,
                    )
                )
            elif callable(feature):
                li.append(feature)
            else:
                raise ValueError(
                    "Input features must be a list of callables or aeon transformers."
                )
        self._features = li

        if self.dilation is None:
            self._dilation = [1]
        elif isinstance(self.dilation, list):
            self._dilation = self.dilation
        else:
            self._dilation = [self.dilation]

        rng = check_random_state(self.random_state)

        return X, rng

    def _generate_interval(self, X, y, seed, transform):
        rng = check_random_state(seed)

        dim = rng.randint(self.n_channels_)

        if rng.random() < 0.5:
            interval_start = (
                rng.randint(0, self.n_timepoints_ + 1 - self._min_interval_length)
                if self.n_timepoints_ > self._min_interval_length
                else 0
            )
            len_range = min(
                self.n_timepoints_ + 1 - interval_start,
                self._max_interval_length,
            )
            length = (
                rng.randint(0, len_range - self._min_interval_length)
                + self._min_interval_length
                if len_range > self._min_interval_length
                else self._min_interval_length
            )
            interval_end = interval_start + length
        else:
            interval_end = (
                rng.randint(0, self.n_timepoints_ + 1 - self._min_interval_length)
                + self._min_interval_length
                if self.n_timepoints_ > self._min_interval_length
                else self._min_interval_length
            )
            len_range = min(interval_end, self._max_interval_length)
            length = (
                rng.randint(0, len_range - self._min_interval_length)
                + self._min_interval_length
                if len_range > self._min_interval_length
                else self._min_interval_length
            )
            interval_start = interval_end - length

        interval_length = interval_end - interval_start
        dilation = rng.choice(self._dilation)
        while interval_length / dilation < self._min_interval_length:
            dilation -= 1

        scale = self._unequal_length and rng.random() < 0.5

        Xt_parts = [] if transform else None
        intervals = []

        interval, valid = self._extract_interval(
            X, interval_start, interval_end, dim, dilation, scale, seed
        )

        for feature in self._features:
            if isinstance(feature, BaseTransformer):
                # X was validated by the top-level fit, so a slice of it is
                # already in the numpy3D inner type once expanded; the helpers
                # skip the redundant per-slice checks for collection
                # transformers.
                if transform:
                    feature = _clone_estimator(
                        feature,
                        seed,
                    )

                    t = _fit_transform_feature(feature, interval, y)

                    if t.ndim == 3 and t.shape[1] == 1:
                        t = t.reshape((t.shape[0], t.shape[2]))

                    Xt_parts.append(_mask_invalid(t, valid))
                else:
                    _fit_feature(feature, interval, y)
            elif transform:
                t = _apply_function(feature, interval)
                Xt_parts.append(_mask_invalid(t, valid))

            intervals.append((interval_start, interval_end, dim, feature, dilation))

        # concatenate once rather than growing Xt with a fresh copy per feature
        Xt = None
        if transform:
            Xt = np.hstack(Xt_parts) if Xt_parts else np.empty((self.n_cases_, 0))

        return intervals, (scale, seed), Xt

    def _extract_interval(self, X, start, end, dim, dilation, scale, seed):
        """Extract an interval from each series.

        Returns a 2D array if the extracted interval is the same length for all series,
        else a list of 2D arrays with a single channel. The second output is a mask of
        the series the interval could be extracted from, or None if this is all series.
        """
        if isinstance(X, np.ndarray) and X.shape[2] == self.n_timepoints_:
            return X[:, dim, start:end:dilation], None

        # All series share the noise, so the output for a series does not depend on the
        # others in X.
        noise = check_random_state(seed).uniform(
            0, 0.001, size=len(range(start, end, dilation))
        )
        if X[0].dtype == np.float32:
            noise = noise.astype(np.float32)

        if scale:
            interval = []
            for x in X:
                ratio = x.shape[1] / self.n_timepoints_
                s, e = round(start * ratio), round(end * ratio)
                interval.append(x[dim : dim + 1, s:e:dilation])
            valid = np.array(
                [i.shape[1] >= self._min_interval_length for i in interval]
            )
            # placeholder for series without an interval, the output is set to NaN
            interval = [i if v else noise[np.newaxis] for i, v in zip(interval, valid)]
        else:
            interval = np.tile(noise, (len(X), 1))
            for i, x in enumerate(X):
                values = x[dim, start:end:dilation]
                interval[i, : len(values)] = values
            valid = np.array([x.shape[1] > start for x in X])

        return interval, valid

    def _transform_interval(self, X, idx, keep_transform):
        interval_start, interval_end, dim, feature, dilation = self.intervals_[idx]
        scale, seed = self._interval_modes[idx]

        if keep_transform is not None:
            if isinstance(feature, BaseTransformer):
                for n in self.transformer_feature_skip:
                    if hasattr(feature, n):
                        setattr(feature, n, keep_transform)
                        break
            elif not keep_transform:
                return np.zeros((len(X), 1))

        interval, valid = self._extract_interval(
            X, interval_start, interval_end, dim, dilation, scale, seed
        )

        if isinstance(feature, BaseTransformer):
            # See _generate_interval: private path skips redundant per-slice checks.
            Xt = _transform_feature(feature, interval)

            if Xt.ndim == 3:
                Xt = Xt.reshape((Xt.shape[0], Xt.shape[2]))
        else:
            Xt = _apply_function(feature, interval)

        return _mask_invalid(Xt, valid)

    def set_features_to_transform(self, arr, raise_error=True):
        """Set transform_features to the given array.

        Each index in the list corresponds to the index of an interval, True intervals
        are included in the transform, False intervals skipped and are set to 0.

        If any transformers are in features, they must also have a "transform_features"
        or "_transform_features" attribute as well as a "n_transformed_features"
        attribute. The input array should contain an item for each of the transformers
        "n_transformed_features" output features.

        Parameters
        ----------
        arr : list of bools
             A list of intervals to skip.
        raise_error : bool, default=True
             Whether to raise and error or return None if input or transformers are
             invalid.

        Returns
        -------
        completed: bool
            Whether the operation was successful.
        """
        length = 0
        for feature in self._features:
            if isinstance(feature, BaseTransformer):
                if not any(
                    hasattr(feature, n) for n in self.transformer_feature_skip
                ) or not hasattr(feature, "n_transformed_features"):
                    if raise_error:
                        raise ValueError(
                            "Transformer must have one of "
                            f"{self.transformer_feature_skip} as an attribute and a "
                            "n_transformed_features attribute."
                        )
                    else:
                        return False

                length += feature.n_transformed_features
            else:
                length += 1

        if len(arr) != length * self.n_intervals_ or not all(
            isinstance(b, bool) for b in arr
        ):
            if raise_error:
                raise ValueError(
                    "Input must be a list bools, matching the length of the transform "
                    "output."
                )
            else:
                return False

        self._transform_features = arr

        return True

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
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
        if parameter_set == "results_comparison":
            return {"n_intervals": 3}
        else:
            return {"n_intervals": 2}


def _apply_function(feature, interval):
    """Apply a function taking a 2D array to an interval of any output type."""
    if isinstance(interval, list):
        Xt = np.array([feature(i)[0] for i in interval])
    else:
        Xt = np.asarray(feature(interval))
    return Xt.reshape(-1, 1)


def _mask_invalid(Xt, valid):
    """Set features to NaN for series which the interval was not extracted from."""
    if valid is None or valid.all():
        return Xt
    return np.where(valid[:, np.newaxis], Xt, np.nan)
