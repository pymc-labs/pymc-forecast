"""Probabilistic forecast metrics, dim-aware.

Each ``eval_*`` metric takes forecast samples and ground truth and reduces them
to a single float, except :func:`eval_log_score`, which reduces the log density
of the truth under each sample; :func:`crps_empirical` returns
elementwise scores, :func:`pit` returns elementwise probability integral
transform (PIT) values for checking calibration, and :func:`make_mase` builds
a metric from training data.

Inputs may be labeled (``xarray.DataArray``) or raw numpy:

- **DataArray predictions** carry their sample dimensions by name — ``chain`` /
  ``draw`` (as produced by the forecast drivers) or an already-stacked
  ``sample`` dim. Labeled truth is transposed to the prediction's dim order
  and reordered to matching coordinates. Different or duplicate labels are
  rejected. Unlabeled inputs are positional and must match the value shape
  exactly; implicit broadcasting is rejected.
- **numpy predictions** follow the classical convention: sample axis first.

Scores by named dims: every ``eval_*`` metric, the metric :func:`make_mase`
returns and :func:`evaluate_forecast` take ``by``, a value dim name of a
labeled prediction or a sequence of them, such as ``by="time_future"`` or
``by=["series", "time_future"]``. The prediction and the truth are then split
at each combination of the ``by`` coordinates and the metric is called on each
slice, so each score equals the metric on that slice. The one exception is
MASE with labeled training data, which divides the MAE of each slice by the
scale of the matching part of the training data (see :func:`make_mase`). A
metric returns a ``DataArray`` over the ``by`` dims, in the order given and
with the prediction's coordinates. :func:`evaluate_forecast` returns a
``Dataset`` with one variable per metric: it calls a metric that has a ``by``
keyword once with ``by``, and splits the data itself for any other metric, so
a user's own ``(pred, truth) -> float`` metric works there unchanged.

Ported from numpyro_forecast (itself porting ``pyro.ops.stats.crps_empirical``)
with the JAX kernels replaced by NumPy.
"""

import inspect
from collections.abc import Callable, Mapping, Sequence
from functools import partial

import numpy as np
import xarray as xr

from pymc_forecast.data import SAMPLE_DIMS, TIME_DIM, _truth_reordered_to

__all__ = [
    "DEFAULT_METRICS",
    "crps_empirical",
    "eval_coverage",
    "eval_crps",
    "eval_interval_score",
    "eval_log_score",
    "eval_mae",
    "eval_pinball",
    "eval_rmse",
    "evaluate_forecast",
    "make_mase",
    "pit",
]

_SAMPLE_DIMS = (*SAMPLE_DIMS, "sample")
"""Dim names recognized as sample dimensions of labeled predictions."""

Metric = Callable[..., float | xr.DataArray]
"""A metric: ``(pred, truth) -> float`` with the sample axis first (numpy) or
labeled sample dims (DataArray). A metric may also take a keyword ``by`` and
then return a ``DataArray`` over the ``by`` dims, as the built-in metrics do.
With ``by``, :func:`evaluate_forecast` calls such a metric once as
``fn(pred, truth, by=by)``, and splits the data and calls any other metric on
each slice as ``fn(pred_slice, truth_slice)``."""


def _value_dims(pred: xr.DataArray) -> tuple[str, ...]:
    """The value dims of a labeled prediction: its dims that are not sample dims, in order."""
    return tuple(dim for dim in pred.dims if dim not in _SAMPLE_DIMS)


def _coords_on_dims(array: xr.DataArray, dims: Sequence[str]) -> dict[str, xr.DataArray]:
    """The coordinates of ``array`` whose dims are all in ``dims``, scalar coordinates included.

    A scalar coordinate, such as ``series`` after ``pred.sel(series="a")``, has
    no dims and so is kept, as ``pred.mean(("chain", "draw"))`` keeps it.
    """
    return {name: coord for name, coord in array.coords.items() if set(coord.dims) <= set(dims)}


def _dim_names(by: str | Sequence[str]) -> tuple[str, ...]:
    """``by`` as a tuple of dim names; a single name becomes a tuple of one."""
    return (by,) if isinstance(by, str) else tuple(by)


def _flatten_samples(array, called: str) -> np.ndarray:
    """``array`` as numpy with one sample axis first.

    A labeled ``array`` has its sample dims stacked into that axis, ahead of
    its value dims in their order; other input is taken as it is. ``called``
    is how the message names ``array``.

    Raises
    ------
    ValueError
        If a labeled ``array`` has no sample dim.
    """
    if not isinstance(array, xr.DataArray):
        return np.asarray(array)
    sample_dims = [dim for dim in array.dims if dim in _SAMPLE_DIMS]
    if not sample_dims:
        msg = (
            f"a labeled {called} needs a sample dimension (one of {_SAMPLE_DIMS}); "
            f"got dims {array.dims}"
        )
        raise ValueError(msg)
    values = array.transpose(*sample_dims, *_value_dims(array)).values
    return values.reshape(-1, *values.shape[len(sample_dims) :])


def _as_sample_first(pred, truth) -> tuple[np.ndarray, np.ndarray]:
    """Normalize (pred, truth) to numpy with a flattened sample axis first."""
    pred_np = _flatten_samples(pred, "prediction")
    if isinstance(pred, xr.DataArray) and isinstance(truth, xr.DataArray):
        value_dims = _value_dims(pred)
        missing = [dim for dim in value_dims if dim not in truth.dims]
        if missing:
            msg = f"truth is missing prediction dims {missing}"
            raise ValueError(msg)
        truth = truth.transpose(*value_dims)
        for dim in value_dims:
            if pred.sizes[dim] != truth.sizes[dim]:
                msg = f"prediction and truth sizes must match along '{dim}'"
                raise ValueError(msg)
            if dim in pred.coords and dim in truth.coords:
                truth = _truth_reordered_to(truth, dim, pred.get_index(dim), called="prediction")
    truth_np = np.asarray(truth.values if isinstance(truth, xr.DataArray) else truth)
    if pred_np.ndim < 1 or pred_np.shape[1:] != truth_np.shape:
        msg = "truth shape must equal prediction shape without the sample axis"
        raise ValueError(msg)
    if pred_np.shape[0] == 0:
        msg = "predictions must contain at least one sample"
        raise ValueError(msg)
    return pred_np, truth_np


def _check_by(pred, by: str | Sequence[str], *, called: str = "prediction") -> tuple[str, ...]:
    """Return ``by`` as a tuple of the value dims of ``pred``, or raise ``ValueError``.

    ``called`` is how the messages name ``pred``: ``"prediction"`` for the
    forecast samples of a metric, ``"forecast_logp"`` for the log score.
    """
    if not isinstance(pred, xr.DataArray):
        msg = (
            f"by={by!r} needs a labeled {called} (xarray.DataArray); the {called} "
            f"is a {type(pred).__name__} and has no named value dims"
        )
        raise ValueError(msg)
    value_dims = _value_dims(pred)
    names = _dim_names(by)
    if not names or len(set(names)) < len(names) or not set(names) <= set(value_dims):
        msg = (
            f"by={by!r} must name one or more of the {called}'s value dims {value_dims}, each once"
        )
        raise ValueError(msg)
    return names


def _score_by(metric: Metric, pred: xr.DataArray, truth, by: tuple[str, ...]) -> xr.DataArray:
    """Score ``(pred, truth)`` with a scalar ``metric`` at each combination of ``by``.

    ``by`` is the tuple of value dims that :func:`_check_by` returns. The
    prediction and the truth are split at every combination of ``by``
    coordinates and ``metric`` is called on each slice, so each score equals
    the metric on that slice and any ``(pred, truth) -> float`` metric works.
    The result has the ``by`` dims in the order given and the prediction's
    coordinates on them.
    """
    value_dims = _value_dims(pred)
    # Align the truth to the prediction once; its slices then match by position.
    _, truth_np = _as_sample_first(pred, truth)
    if isinstance(truth, xr.DataArray):
        aligned_truth = xr.DataArray(
            truth_np, dims=value_dims, coords=_coords_on_dims(pred, value_dims)
        )

        def truth_slice(position):
            return aligned_truth.isel(position)

    else:

        def truth_slice(position):
            return truth_np[tuple(position.get(dim, slice(None)) for dim in value_dims)]

    shape = tuple(pred.sizes[dim] for dim in by)
    scores = np.empty(shape, dtype=np.float64)
    # shortcut: one Python metric call per slice (~0.2 ms each), so by over ~100k slices
    # takes minutes per window; vectorise the built-in metrics when a wide panel needs it.
    for index in np.ndindex(shape):
        position = dict(zip(by, index, strict=True))
        scores[index] = float(metric(pred.isel(position), truth_slice(position)))
    return xr.DataArray(scores, dims=by, coords=_coords_on_dims(pred, by))


def _has_by_keyword(metric) -> bool:
    """Whether ``metric`` takes a keyword ``by``; ``False`` when its signature cannot be read.

    ``inspect.signature`` reads through ``functools.partial``, so a built-in
    metric with bound parameters still counts. ``**kwargs`` alone does not.
    """
    try:
        parameter = inspect.signature(metric).parameters.get("by")
    except (TypeError, ValueError):
        return False
    return parameter is not None and parameter.kind in (
        parameter.POSITIONAL_OR_KEYWORD,
        parameter.KEYWORD_ONLY,
    )


def crps_empirical(pred, truth) -> np.ndarray:
    r"""Elementwise empirical Continuous Ranked Probability Score.

    .. math::

        \mathrm{CRPS}(F, y) = \mathbb{E}|X - y| - \tfrac{1}{2}\,\mathbb{E}|X - X'|

    estimated from the forecast samples with the sorted-sample
    :math:`O(n \log n)` identity.

    Parameters
    ----------
    pred : xarray.DataArray or array_like
        Forecast samples: a DataArray with sample dims named ``chain``, ``draw``
        or ``sample``, or an array with the sample axis first. At least 2
        samples are required.
    truth : xarray.DataArray or array_like
        Ground-truth values with the prediction's shape without the sample
        axis. When ``pred`` is labeled, labeled truth is aligned by dim name
        and coordinates; otherwise it is used positionally.

    Returns
    -------
    numpy.ndarray
        Elementwise CRPS as an unlabeled float64 array, one value per data
        location (value dims in the prediction's dim order).

    Raises
    ------
    ValueError
        If there are fewer than 2 samples, a labeled ``pred`` has no sample
        dim, or ``pred`` and ``truth`` disagree on dims, sizes, coordinates or
        shape.
    """
    pred, truth = _as_sample_first(pred, truth)
    # Integer counts and low-precision forecasts must not overflow in pairwise
    # differences or the quadratic sample weights.
    pred = pred.astype(np.float64, copy=False)
    truth = truth.astype(np.float64, copy=False)
    num_samples = pred.shape[0]
    if num_samples < 2:
        msg = f"crps_empirical needs at least 2 samples, got {num_samples}"
        raise ValueError(msg)
    pred_sorted = np.sort(pred, axis=0)
    diff = pred_sorted[1:] - pred_sorted[:-1]
    lower = np.arange(1, num_samples, dtype=pred.dtype)
    upper = np.arange(num_samples - 1, 0, -1, dtype=pred.dtype)
    weight = (lower * upper).reshape((num_samples - 1,) + (1,) * (diff.ndim - 1))
    absolute_error = np.abs(pred - truth).mean(axis=0)
    return absolute_error - (diff * weight).sum(axis=0) / float(num_samples) ** 2


def pit(pred, truth, *, random_seed=None) -> np.ndarray | xr.DataArray:
    r"""Probability integral transform (PIT) value of each truth element.

    For each element of the truth, with :math:`n` forecast samples,

    .. math::

        \mathrm{PIT} = \frac{\#\{\text{samples} < y\} + U\,(\#\{\text{samples} = y\} + 1)}{n + 1},

    where :math:`y` is the truth and :math:`U` is drawn uniform on [0, 1] for
    each element. The truth is counted as one more draw: the value is the rank
    of the truth among the :math:`n + 1` values, 0 for the lowest and with ties
    between the truth and the samples broken at random, plus a uniform draw on
    [0, 1], all divided by :math:`n + 1`. For a calibrated forecast the truth
    and the samples come from the same distribution, so every rank is equally
    likely, and the values are uniform on [0, 1] for any number of samples,
    with or without ties, so also for a forecast of counts. Without the truth
    counted, divided by :math:`n`, values without ties could only be multiples
    of :math:`1/n`, which are not uniform when :math:`n` is small. Only the
    samples are used, so the forecast can come from any model or fitting method.

    In a histogram of the values, more mass in the outer bins than in the inner ones means
    the forecast is too narrow, more mass in the inner bins means it is too
    wide, and more mass near 0 (near 1) means the samples tend to lie above
    (below) the truth.

    Parameters
    ----------
    pred : xarray.DataArray or array_like
        Forecast samples: a DataArray with sample dims named ``chain``, ``draw``
        or ``sample``, or an array with the sample axis first. An element
        whose samples include a missing (NaN) value gets a missing PIT value.
    truth : xarray.DataArray or array_like
        Ground-truth values with the prediction's shape without the sample
        axis. When ``pred`` is labeled, labeled truth is aligned by dim name
        and coordinates; otherwise it is used positionally. A missing (NaN)
        truth gives a missing PIT value.
    random_seed : int, numpy.random.Generator or None, optional
        Seed for the uniform draw :math:`U` of each element, passed to
        ``numpy.random.default_rng``. The same integer, or a Generator in the
        same state, gives the same values; ``None`` draws fresh entropy.

    Returns
    -------
    numpy.ndarray or xarray.DataArray
        One PIT value in [0, 1] per truth element. A labeled ``pred`` gives a
        DataArray on its value dims, in its dim order and with its
        coordinates; a NumPy ``pred`` gives a float64 array of the truth's
        shape.

    Raises
    ------
    ValueError
        If ``pred`` has no samples, a labeled ``pred`` has no sample dim, or
        ``pred`` and ``truth`` disagree on dims, sizes, coordinates or shape.
    """
    samples, truth_np = _as_sample_first(pred, truth)
    below = (samples < truth_np).sum(axis=0)
    equal = (samples == truth_np).sum(axis=0)
    uniform_draw = np.random.default_rng(random_seed).uniform(size=truth_np.shape)
    # The truth counts as one more draw, which ties with itself.
    values = (below + uniform_draw * (equal + 1)) / (samples.shape[0] + 1)
    # NaN compares False with everything, so a missing truth would count no
    # sample as below or equal, and a missing sample would count in n but
    # never as below or equal.
    missing = np.isnan(truth_np) | np.isnan(samples).any(axis=0)
    values = np.where(missing, np.nan, values)
    if not isinstance(pred, xr.DataArray):
        return values
    value_dims = _value_dims(pred)
    return xr.DataArray(values, dims=value_dims, coords=_coords_on_dims(pred, value_dims))


def eval_mae(pred, truth, *, by: str | Sequence[str] | None = None) -> float | xr.DataArray:
    """Mean absolute error of the forecast sample median.

    Parameters
    ----------
    pred : xarray.DataArray or array_like
        Forecast samples: a DataArray with sample dims named ``chain``, ``draw``
        or ``sample``, or an array with the sample axis first.
    truth : xarray.DataArray or array_like
        Ground-truth values with the prediction's shape without the sample
        axis. When ``pred`` is labeled, labeled truth is aligned by dim name
        and coordinates; otherwise it is used positionally.
    by : str or sequence of str, optional
        Value dims of a labeled ``pred`` to keep. ``None`` (the default)
        scores the whole forecast. Otherwise ``pred`` and ``truth`` are split
        at each combination of the ``by`` coordinates and each slice is
        scored on its own.

    Returns
    -------
    float or xarray.DataArray
        The absolute error averaged over every value element. With ``by``, a
        DataArray over the ``by`` dims, in the order given and with the
        prediction's coordinates, holding the score of each slice.

    Raises
    ------
    ValueError
        If ``pred`` has no samples, a labeled ``pred`` has no sample dim, or
        ``pred`` and ``truth`` disagree on dims, sizes, coordinates or shape;
        or if ``by`` is set with an unlabeled ``pred``, is empty, or names a
        sample dim (``chain``, ``draw``, ``sample``) or a name that is not a
        dim of ``pred``, or names a dim twice.
    """
    if by is not None:
        return _score_by(eval_mae, pred, truth, _check_by(pred, by))
    pred, truth = _as_sample_first(pred, truth)
    return float(np.abs(np.median(pred, axis=0) - truth).mean())


def eval_rmse(pred, truth, *, by: str | Sequence[str] | None = None) -> float | xr.DataArray:
    """Root mean squared error of the forecast sample mean.

    Parameters
    ----------
    pred : xarray.DataArray or array_like
        Forecast samples: a DataArray with sample dims named ``chain``, ``draw``
        or ``sample``, or an array with the sample axis first.
    truth : xarray.DataArray or array_like
        Ground-truth values with the prediction's shape without the sample
        axis. When ``pred`` is labeled, labeled truth is aligned by dim name
        and coordinates; otherwise it is used positionally.
    by : str or sequence of str, optional
        Value dims of a labeled ``pred`` to keep. ``None`` (the default)
        scores the whole forecast. Otherwise ``pred`` and ``truth`` are split
        at each combination of the ``by`` coordinates and each slice is
        scored on its own.

    Returns
    -------
    float or xarray.DataArray
        The root of the squared error averaged over every value element. With
        ``by``, a DataArray over the ``by`` dims, in the order given and with
        the prediction's coordinates, holding the score of each slice.

    Raises
    ------
    ValueError
        If ``pred`` has no samples, a labeled ``pred`` has no sample dim, or
        ``pred`` and ``truth`` disagree on dims, sizes, coordinates or shape;
        or if ``by`` is set with an unlabeled ``pred``, is empty, or names a
        sample dim (``chain``, ``draw``, ``sample``) or a name that is not a
        dim of ``pred``, or names a dim twice.
    """
    if by is not None:
        return _score_by(eval_rmse, pred, truth, _check_by(pred, by))
    pred, truth = _as_sample_first(pred, truth)
    return float(np.sqrt(np.square(pred.mean(axis=0) - truth).mean()))


def eval_crps(pred, truth, *, by: str | Sequence[str] | None = None) -> float | xr.DataArray:
    """Mean empirical CRPS over all data elements (see :func:`crps_empirical`).

    Parameters
    ----------
    pred : xarray.DataArray or array_like
        Forecast samples: a DataArray with sample dims named ``chain``, ``draw``
        or ``sample``, or an array with the sample axis first. At least 2
        samples are required.
    truth : xarray.DataArray or array_like
        Ground-truth values with the prediction's shape without the sample
        axis. When ``pred`` is labeled, labeled truth is aligned by dim name
        and coordinates; otherwise it is used positionally.
    by : str or sequence of str, optional
        Value dims of a labeled ``pred`` to keep. ``None`` (the default)
        scores the whole forecast. Otherwise ``pred`` and ``truth`` are split
        at each combination of the ``by`` coordinates and each slice is
        scored on its own.

    Returns
    -------
    float or xarray.DataArray
        The elementwise CRPS averaged over every value element. With ``by``,
        a DataArray over the ``by`` dims, in the order given and with the
        prediction's coordinates, holding the score of each slice.

    Raises
    ------
    ValueError
        If there are fewer than 2 samples, a labeled ``pred`` has no sample
        dim, or ``pred`` and ``truth`` disagree on dims, sizes, coordinates or
        shape; or if ``by`` is set with an unlabeled ``pred``, is empty, or
        names a sample dim (``chain``, ``draw``, ``sample``) or a name that is
        not a dim of ``pred``, or names a dim twice.
    """
    if by is not None:
        return _score_by(eval_crps, pred, truth, _check_by(pred, by))
    return float(crps_empirical(pred, truth).mean())


def eval_coverage(
    pred, truth, *, alpha: float = 0.9, by: str | Sequence[str] | None = None
) -> float | xr.DataArray:
    """Empirical coverage of the central ``alpha`` prediction interval.

    A well-calibrated forecast has coverage close to ``alpha``. Bind a
    non-default level with ``functools.partial(eval_coverage, alpha=0.8)``.

    Parameters
    ----------
    pred : xarray.DataArray or array_like
        Forecast samples: a DataArray with sample dims named ``chain``, ``draw``
        or ``sample``, or an array with the sample axis first.
    truth : xarray.DataArray or array_like
        Ground-truth values with the prediction's shape without the sample
        axis. When ``pred`` is labeled, labeled truth is aligned by dim name
        and coordinates; otherwise it is used positionally.
    alpha : float, default 0.9
        Nominal interval probability, in the open interval (0, 1). The bounds
        are the ``(1 - alpha) / 2`` and ``1 - (1 - alpha) / 2`` sample
        quantiles and are inclusive.
    by : str or sequence of str, optional
        Value dims of a labeled ``pred`` to keep. ``None`` (the default)
        scores the whole forecast. Otherwise ``pred`` and ``truth`` are split
        at each combination of the ``by`` coordinates and each slice is
        scored on its own.

    Returns
    -------
    float or xarray.DataArray
        Fraction of value elements whose truth lies inside the interval. With
        ``by``, a DataArray over the ``by`` dims, in the order given and with
        the prediction's coordinates, holding the coverage of each slice.

    Raises
    ------
    ValueError
        If ``alpha`` is not in (0, 1), ``pred`` has no samples, a labeled
        ``pred`` has no sample dim, or ``pred`` and ``truth`` disagree on dims,
        sizes, coordinates or shape; or if ``by`` is set with an unlabeled
        ``pred``, is empty, or names a sample dim (``chain``, ``draw``,
        ``sample``) or a name that is not a dim of ``pred``, or
        names a dim twice.
    """
    if by is not None:
        return _score_by(partial(eval_coverage, alpha=alpha), pred, truth, _check_by(pred, by))
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must be in (0, 1), got {alpha}"
        raise ValueError(msg)
    pred, truth = _as_sample_first(pred, truth)
    tail = (1.0 - alpha) / 2.0
    lo = np.quantile(pred, tail, axis=0)
    hi = np.quantile(pred, 1.0 - tail, axis=0)
    return float(((truth >= lo) & (truth <= hi)).mean())


def eval_pinball(
    pred, truth, *, quantile: float = 0.5, by: str | Sequence[str] | None = None
) -> float | xr.DataArray:
    """Mean pinball (quantile) loss of the forecast ``quantile``.

    At ``quantile=0.5`` this is half the mean absolute error.

    Parameters
    ----------
    pred : xarray.DataArray or array_like
        Forecast samples: a DataArray with sample dims named ``chain``, ``draw``
        or ``sample``, or an array with the sample axis first.
    truth : xarray.DataArray or array_like
        Ground-truth values with the prediction's shape without the sample
        axis. When ``pred`` is labeled, labeled truth is aligned by dim name
        and coordinates; otherwise it is used positionally.
    quantile : float, default 0.5
        Quantile level, in the open interval (0, 1); the point estimate is the
        corresponding sample quantile.
    by : str or sequence of str, optional
        Value dims of a labeled ``pred`` to keep. ``None`` (the default)
        scores the whole forecast. Otherwise ``pred`` and ``truth`` are split
        at each combination of the ``by`` coordinates and each slice is
        scored on its own.

    Returns
    -------
    float or xarray.DataArray
        The pinball loss averaged over every value element. With ``by``, a
        DataArray over the ``by`` dims, in the order given and with the
        prediction's coordinates, holding the score of each slice.

    Raises
    ------
    ValueError
        If ``quantile`` is not in (0, 1), ``pred`` has no samples, a labeled
        ``pred`` has no sample dim, or ``pred`` and ``truth`` disagree on dims,
        sizes, coordinates or shape; or if ``by`` is set with an unlabeled
        ``pred``, is empty, or names a sample dim (``chain``, ``draw``,
        ``sample``) or a name that is not a dim of ``pred``, or
        names a dim twice.
    """
    if by is not None:
        return _score_by(partial(eval_pinball, quantile=quantile), pred, truth, _check_by(pred, by))
    if not 0.0 < quantile < 1.0:
        msg = f"quantile must be in (0, 1), got {quantile}"
        raise ValueError(msg)
    pred, truth = _as_sample_first(pred, truth)
    estimate = np.quantile(pred, quantile, axis=0)
    diff = truth - estimate
    return float(np.maximum(quantile * diff, (quantile - 1.0) * diff).mean())


def eval_interval_score(
    pred, truth, *, alpha: float = 0.9, by: str | Sequence[str] | None = None
) -> float | xr.DataArray:
    """Mean Winkler interval score of the central ``alpha`` interval.

    Rewards narrow intervals, penalizes truth falling outside; lower is better.

    Parameters
    ----------
    pred : xarray.DataArray or array_like
        Forecast samples: a DataArray with sample dims named ``chain``, ``draw``
        or ``sample``, or an array with the sample axis first.
    truth : xarray.DataArray or array_like
        Ground-truth values with the prediction's shape without the sample
        axis. When ``pred`` is labeled, labeled truth is aligned by dim name
        and coordinates; otherwise it is used positionally.
    alpha : float, default 0.9
        Nominal interval probability, in the open interval (0, 1). The bounds
        are the ``(1 - alpha) / 2`` and ``1 - (1 - alpha) / 2`` sample
        quantiles.
    by : str or sequence of str, optional
        Value dims of a labeled ``pred`` to keep. ``None`` (the default)
        scores the whole forecast. Otherwise ``pred`` and ``truth`` are split
        at each combination of the ``by`` coordinates and each slice is
        scored on its own.

    Returns
    -------
    float or xarray.DataArray
        The interval score averaged over every value element. With ``by``, a
        DataArray over the ``by`` dims, in the order given and with the
        prediction's coordinates, holding the score of each slice.

    Raises
    ------
    ValueError
        If ``alpha`` is not in (0, 1), ``pred`` has no samples, a labeled
        ``pred`` has no sample dim, or ``pred`` and ``truth`` disagree on dims,
        sizes, coordinates or shape; or if ``by`` is set with an unlabeled
        ``pred``, is empty, or names a sample dim (``chain``, ``draw``,
        ``sample``) or a name that is not a dim of ``pred``, or
        names a dim twice.
    """
    if by is not None:
        return _score_by(
            partial(eval_interval_score, alpha=alpha), pred, truth, _check_by(pred, by)
        )
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must be in (0, 1), got {alpha}"
        raise ValueError(msg)
    pred, truth = _as_sample_first(pred, truth)
    tail = (1.0 - alpha) / 2.0
    lo = np.quantile(pred, tail, axis=0)
    hi = np.quantile(pred, 1.0 - tail, axis=0)
    penalty = 2.0 / (1.0 - alpha)
    below = penalty * (lo - truth) * (truth < lo)
    above = penalty * (truth - hi) * (truth > hi)
    return float((hi - lo + below + above).mean())


def eval_log_score(forecast_logp, *, by: str | Sequence[str] | None = None) -> float | xr.DataArray:
    r"""Log score: the mean log predictive density of the truth.

    For each value element :math:`i`, the predictive density of the truth is
    estimated as the mean over the :math:`S` samples of the density under
    each sample, and the log score is the mean of its log over the :math:`N`
    elements:

    .. math::

        \text{log score} = \frac{1}{N} \sum_{i=1}^{N}
            \log\Big(\frac{1}{S} \sum_{s=1}^{S} \exp \ell_{s,i}\Big),

    where :math:`\ell_{s,i}` is ``forecast_logp`` at sample :math:`s` and
    element :math:`i`. The inner log-mean-exp is computed stably. The score
    is in nats per element and is not negated: higher is better.

    Parameters
    ----------
    forecast_logp : xarray.DataArray or array_like
        Log density of the truth under each sample, such as the
        ``forecast_logp`` variable of a forecast made with ``truth``: a
        DataArray with sample dims named ``chain``, ``draw`` or ``sample``, or
        an array with the sample axis first.
    by : str or sequence of str, optional
        Value dims of a labeled ``forecast_logp`` to keep. ``None`` (the
        default) averages over every element. Otherwise the score at each
        combination of the ``by`` coordinates is the log score of that slice
        of ``forecast_logp`` alone: the mean over the other value dims only.

    Returns
    -------
    float or xarray.DataArray
        The log score over every value element. With ``by``, a DataArray over
        the ``by`` dims, in the order given and with the coordinates of
        ``forecast_logp``, holding the score of each slice. A missing value
        in ``forecast_logp`` gives a missing score for every slice that holds
        it. An element whose log density is minus infinity under every
        sample, a truth to which the model gives no density, gives a score of
        minus infinity for every slice that holds it and no missing value.

    Raises
    ------
    ValueError
        If ``forecast_logp`` has no samples or a labeled ``forecast_logp`` has
        no sample dim; or if ``by`` is set with an unlabeled
        ``forecast_logp``, is empty, or names a sample dim (``chain``,
        ``draw``, ``sample``) or a name that is not a dim of
        ``forecast_logp``, or names a dim twice.

    Warnings
    --------
    - The score is a Monte Carlo average over the samples, and is noisy with
      few samples.
    - For a model with latents on the forecast horizon (``{name}_future``
      variables), each sample's density depends on the future latents drawn
      for it, so the score varies with the random seed and with
      ``batch_size``.
    - A hurdle model mixes probability mass at zero with density above zero:
      a zero contributes a log probability and a positive value a log
      density, which depends on the unit of the data, so the two are not on
      the same scale.
    """
    if by is not None:
        by = _check_by(forecast_logp, by, called="forecast_logp")
    values = _flatten_samples(forecast_logp, "forecast_logp")
    if values.ndim < 1 or values.shape[0] == 0:
        msg = (
            "forecast_logp must contain at least one sample, on a labeled sample dim "
            f"or the first axis; got shape {values.shape}"
        )
        raise ValueError(msg)
    values = values.astype(np.float64, copy=False)
    peak = values.max(axis=0)
    shift = np.where(np.isfinite(peak), peak, 0.0)
    with np.errstate(divide="ignore"):
        log_mean_density = shift + np.log(np.exp(values - shift).mean(axis=0))
    if by is None:
        return float(log_mean_density.mean())
    # The score of a slice is the mean of its elements, so one mean over the dims
    # that by does not keep scores every slice; skipna=False keeps a missing value.
    value_dims = _value_dims(forecast_logp)
    elementwise = xr.DataArray(
        log_mean_density, dims=value_dims, coords=_coords_on_dims(forecast_logp, value_dims)
    )
    averaged_dims = [dim for dim in value_dims if dim not in by]
    return elementwise.mean(averaged_dims, skipna=False).transpose(*by)


def _scale_matched_to(scale: xr.DataArray, mae: xr.DataArray) -> xr.Variable:
    """The MASE ``scale`` of each slice, matched to the scores ``mae`` of the slices.

    Every dim of ``scale`` is a dim of ``mae``. Labels are matched in the order
    of ``mae``; on a dim without coordinates on either side, the sizes must
    match and the match is by position. The result has no coordinates, so
    ``mae`` divided by it keeps the coordinates of ``mae``. A zero scale (a
    constant training series) becomes NaN, so its score is missing.
    """
    for dim in scale.dims:
        if dim not in scale.coords or dim not in mae.coords:
            if scale.sizes[dim] != mae.sizes[dim]:
                msg = (
                    f"MASE by {dim!r}: the training data has {scale.sizes[dim]} elements "
                    f"along {dim!r} and the scores have {mae.sizes[dim]}"
                )
                raise ValueError(msg)
            continue
        scale_index, mae_index = scale.get_index(dim), mae.get_index(dim)
        if scale_index.equals(mae_index):
            continue
        same_labels = (
            scale_index.is_unique
            and mae_index.is_unique
            and len(scale_index) == len(mae_index)
            and (scale_index.get_indexer(mae_index) >= 0).all()
        )
        if not same_labels:
            msg = (
                f"MASE by {dim!r}: the training data and the prediction have different "
                f"labels along {dim!r}, so each slice has no scale of its own"
            )
            raise ValueError(msg)
        scale = scale.isel({dim: scale_index.get_indexer(mae_index)})
    values = scale.values
    return xr.Variable(scale.dims, np.where(values == 0.0, np.nan, values))


def make_mase(train_data, *, seasonality: int = 1) -> Metric:
    """Build a Mean Absolute Scaled Error metric scaled by ``train_data``.

    MASE divides the forecast MAE (sample-median point estimate) by the
    in-sample MAE of the seasonal-naive forecast on ``train_data``. The scale
    is computed once at factory time as a single scalar pooled over every
    element of ``train_data``. Lag differences are accumulated in float64 so
    integer and low-precision training data do not wrap.

    With ``by`` and a labeled ``train_data``, the MAE of each slice is divided
    by a scale of its own instead: the mean of the seasonal-naive absolute
    errors over ``time`` and over every other dim of ``train_data`` that the
    ``by`` result does not have. ``by="series"`` therefore divides each
    series' MAE by that series' own scale, which makes the scores free of
    each series' units, and ``by="time_future"`` divides by the pooled scale.
    The scale of each slice is matched to it by label, or by position on a
    dim without coordinates. A series whose own scale is zero (a constant
    training series) gets a missing value (NaN). With ``by`` and NumPy
    ``train_data``, the MAE of every slice is divided by the pooled scale.

    Parameters
    ----------
    train_data : xarray.DataArray or array_like
        Training data — a DataArray with a ``"time"`` dim, or an array with
        time on axis 0.
    seasonality : int, default 1
        Seasonal period (``>= 1``); ``1`` is the random-walk naive baseline.

    Returns
    -------
    callable
        A metric ``mase(pred, truth, *, by=None) -> float | DataArray``
        equal to :func:`eval_mae` divided by the training scale; it accepts
        the same ``pred``/``truth``/``by`` inputs and raises the same errors
        as :func:`eval_mae`. With ``by`` it returns a DataArray over the
        ``by`` dims, in the order given and with the prediction's
        coordinates. The pooled scale is exposed as ``mase.scale``. With
        ``by`` and a labeled ``train_data``, the metric also raises
        ``ValueError`` naming the dim when ``train_data`` and the prediction
        have different labels along a dim they share, or different sizes
        along one without coordinates.

    Raises
    ------
    ValueError
        If ``seasonality < 1``, ``train_data`` is not longer than
        ``seasonality`` along time, or the pooled seasonal-naive scale is zero
        (constant training data) or not finite (NaN or infinity in
        ``train_data``).
    """
    if seasonality < 1:
        msg = f"seasonality must be >= 1, got {seasonality}"
        raise ValueError(msg)
    labeled = train_data.transpose(TIME_DIM, ...) if isinstance(train_data, xr.DataArray) else None
    train_values = np.asarray(train_data if labeled is None else labeled.values)
    if train_values.shape[0] <= seasonality:
        msg = (
            "train_data must be longer than seasonality along time "
            f"(got length {train_values.shape[0]}, seasonality {seasonality})"
        )
        raise ValueError(msg)
    # Integer counts and low-precision series wrap in the training dtype
    # (uint8 subtraction, abs of the int16 minimum). Accumulate in float64,
    # matching crps_empirical. copy=False leaves float64 input bitwise unchanged.
    lagged = train_values.astype(np.float64, copy=False)
    absolute_errors = np.abs(lagged[seasonality:] - lagged[:-seasonality])
    scale = float(absolute_errors.mean())
    if not np.isfinite(scale):
        msg = (
            "seasonal-naive scale is not finite (NaN or inf in train_data); MASE is "
            "undefined. Fill or drop missing training values first."
        )
        raise ValueError(msg)
    if scale == 0.0:
        msg = (
            "seasonal-naive scale is zero (constant training series); MASE is "
            "undefined. Use a different metric or seasonality."
        )
        raise ValueError(msg)
    # Labeled training data keeps its seasonal-naive errors on their dims, so that a
    # score by series can be divided by the scale of each series.
    naive_errors = None
    if labeled is not None:
        naive_errors = xr.DataArray(
            absolute_errors,
            dims=labeled.dims,
            coords={
                dim: labeled[dim].values
                for dim in labeled.dims
                if dim != TIME_DIM and dim in labeled.coords
            },
        )

    def mase(pred, truth, *, by: str | Sequence[str] | None = None) -> float | xr.DataArray:
        mae = eval_mae(pred, truth, by=by)
        if by is None or naive_errors is None:
            return mae / scale
        pooled_dims = [dim for dim in naive_errors.dims if dim == TIME_DIM or dim not in mae.dims]
        if len(pooled_dims) == naive_errors.ndim:
            # Every dim is pooled: the stored float is that scale, bit for bit, where
            # a mean over the DataArray could differ in the last bits.
            return mae / scale
        slice_scale = naive_errors.mean(pooled_dims, skipna=False)
        return mae / _scale_matched_to(slice_scale, mae)

    mase.scale = scale
    return mase


DEFAULT_METRICS: dict[str, Metric] = {
    "mae": eval_mae,
    "rmse": eval_rmse,
    "crps": eval_crps,
    "coverage": eval_coverage,
}
"""Default metrics used by :func:`evaluate_forecast` and ``backtest``."""


def evaluate_forecast(
    pred,
    truth,
    *,
    metrics: Mapping[str, Metric] | None = None,
    by: str | Sequence[str] | None = None,
) -> dict | xr.Dataset:
    """Apply several metrics to the same forecast samples and ground truth.

    Parameters
    ----------
    pred : xarray.DataArray or array_like
        Forecast samples, passed unchanged to every metric (labeled with
        sample dims, or an array with the sample axis first).
    truth : xarray.DataArray or array_like
        Ground-truth values, passed unchanged to every metric.
    metrics : mapping, optional
        Mapping of name to metric ``fn(pred, truth)``; ``None`` uses
        :data:`DEFAULT_METRICS`. Bind metric parameters with
        ``functools.partial``.
    by : str or sequence of str, optional
        Value dims of a labeled ``pred`` to keep. ``None`` (the default)
        scores the whole forecast. Otherwise a metric whose signature has a
        ``by`` keyword, as every built-in metric's does (also through
        ``functools.partial``), is called once as ``fn(pred, truth, by=by)``.
        Any other metric is called on each slice as
        ``fn(pred_slice, truth_slice)``, where ``pred`` and ``truth`` are split
        at each combination of the ``by`` coordinates, so a metric needs no
        ``by`` parameter of its own. Through its ``by`` keyword, the metric
        :func:`make_mase` returns divides each slice by its own training scale
        when the training data is labeled.

    Returns
    -------
    dict or xarray.Dataset
        Without ``by``, a dict that maps each metric name (``str``) to its
        value (``float``, cast with ``float``), in the mapping's iteration
        order. With ``by``, a Dataset with one variable per metric, in the
        same order, each over the ``by`` dims in the order given and with the
        prediction's coordinates.

    Raises
    ------
    ValueError
        If a metric rejects the inputs (see the individual metrics), or if
        ``by`` is set with an unlabeled ``pred``, is empty, or names a sample
        dim (``chain``, ``draw``, ``sample``) or a name that is not a dim of
        ``pred``, or names a dim twice.
    """
    metrics = DEFAULT_METRICS if metrics is None else metrics
    if by is None:
        return {name: float(fn(pred, truth)) for name, fn in metrics.items()}
    by = _check_by(pred, by)
    return xr.Dataset(
        {
            name: fn(pred, truth, by=by) if _has_by_keyword(fn) else _score_by(fn, pred, truth, by)
            for name, fn in metrics.items()
        }
    )
