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
slice, so each score equals the metric on that slice. A metric returns a
``DataArray`` over the ``by`` dims, in the order given and with the
prediction's coordinates; :func:`evaluate_forecast` returns a ``Dataset`` with
one variable per metric, and a user's own ``(pred, truth) -> float`` metric
works there unchanged.

Ported from numpyro_forecast (itself porting ``pyro.ops.stats.crps_empirical``)
with the JAX kernels replaced by NumPy.
"""

import inspect
from collections.abc import Callable, Mapping, Sequence
from functools import partial, wraps

import numpy as np
import xarray as xr

from pymc_forecast.data import SAMPLE_DIMS, _truth_reordered_to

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

Metric = Callable[..., float]
"""A metric: ``(pred, truth) -> float`` with the sample axis first (numpy) or
labeled sample dims (DataArray)."""


def _value_dims(pred: xr.DataArray) -> tuple[str, ...]:
    """The value dims of a labeled prediction: its dims that are not sample dims, in order."""
    return tuple(dim for dim in pred.dims if dim not in _SAMPLE_DIMS)


def _coords_on_dims(array: xr.DataArray, dims: Sequence[str]) -> dict[str, xr.DataArray]:
    """The coordinates of ``array`` that lie on ``dims``: each has dims, and all are in ``dims``."""
    return {
        name: coord
        for name, coord in array.coords.items()
        if coord.dims and set(coord.dims) <= set(dims)
    }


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
    if not names:
        msg = (
            f"by={by!r} is empty; pass None or one or more of the {called}'s "
            f"value dims {value_dims}"
        )
        raise ValueError(msg)
    for name in names:
        if names.count(name) > 1:
            msg = (
                f"by names {name!r} more than once; name each of the {called}'s "
                f"value dims {value_dims} at most once"
            )
            raise ValueError(msg)
        if name in _SAMPLE_DIMS:
            msg = (
                f"by names the sample dim {name!r}; scores reduce over the samples, so by "
                f"can only name the {called}'s value dims {value_dims}"
            )
            raise ValueError(msg)
        if name not in value_dims:
            msg = (
                f"by names {name!r}, which is not a dim of the {called}; the "
                f"{called}'s value dims are {value_dims}"
            )
            raise ValueError(msg)
    return names


def _score_each_slice(
    score_slice: Callable[[dict[str, int]], float], array: xr.DataArray, by: tuple[str, ...]
) -> xr.DataArray:
    """``score_slice(position)`` at each combination of the ``by`` coordinates of ``array``.

    ``by`` is the tuple of value dims that :func:`_check_by` returns, and
    ``position`` maps each ``by`` dim to the index of one slice on it. The
    result has the ``by`` dims in the order given and the coordinates of
    ``array`` on them.
    """
    shape = tuple(array.sizes[dim] for dim in by)
    scores = np.empty(shape, dtype=np.float64)
    # shortcut: one Python metric call per slice (~0.2 ms each), so by over ~100k slices
    # takes minutes per window; vectorise the built-in metrics when a wide panel needs it.
    for index in np.ndindex(shape):
        scores[index] = float(score_slice(dict(zip(by, index, strict=True))))
    return xr.DataArray(scores, dims=by, coords=_coords_on_dims(array, by))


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

    return _score_each_slice(
        lambda position: metric(pred.isel(position), truth_slice(position)), pred, by
    )


def _with_by(metric: Callable[..., float]) -> Metric:
    """Give a scalar metric ``metric(pred, truth, **params) -> float`` the keyword-only ``by``.

    With ``by=None`` the returned metric returns ``metric``'s float. Otherwise
    it checks ``by`` once and returns the score of each slice from
    :func:`_score_by`. Its signature is the signature of ``metric`` with
    ``by`` added last, so the rendered documentation shows ``by`` as
    keyword-only.
    """

    @wraps(metric)
    def metric_with_by(pred, truth, *, by=None, **params):
        if by is None:
            return metric(pred, truth, **params)
        return _score_by(partial(metric, **params), pred, truth, _check_by(pred, by))

    signature = inspect.signature(metric)
    by_parameter = inspect.Parameter(
        "by", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=str | Sequence[str] | None
    )
    metric_with_by.__signature__ = signature.replace(
        parameters=[*signature.parameters.values(), by_parameter],
        return_annotation=float | xr.DataArray,
    )
    return metric_with_by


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

        \mathrm{PIT} = \frac{\#\{\text{samples} < y\} + U\,\#\{\text{samples} = y\}}{n},

    where :math:`y` is the truth and :math:`U` is drawn uniform on [0, 1] for
    each element. Ties between the truth and the samples are always randomised,
    so a calibrated forecast of counts still gives uniform values. Only the
    samples are used, so the forecast can come from any model or fitting method.

    For a calibrated forecast the values are uniform on [0, 1]. In a histogram
    of the values, more mass in the outer bins than in the inner ones means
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
        Seed for the uniform tie-breaks, passed to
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
    tie_break = np.random.default_rng(random_seed).uniform(size=truth_np.shape)
    values = (below + tie_break * equal) / samples.shape[0]
    # NaN compares False with everything, so a missing truth would read as 0
    # and a missing sample would count in n but never as below or equal.
    missing = np.isnan(truth_np) | np.isnan(samples).any(axis=0)
    values = np.where(missing, np.nan, values)
    if not isinstance(pred, xr.DataArray):
        return values
    value_dims = _value_dims(pred)
    return xr.DataArray(values, dims=value_dims, coords=_coords_on_dims(pred, value_dims))


@_with_by
def eval_mae(pred, truth) -> float:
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
    pred, truth = _as_sample_first(pred, truth)
    return float(np.abs(np.median(pred, axis=0) - truth).mean())


@_with_by
def eval_rmse(pred, truth) -> float:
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
    pred, truth = _as_sample_first(pred, truth)
    return float(np.sqrt(np.square(pred.mean(axis=0) - truth).mean()))


@_with_by
def eval_crps(pred, truth) -> float:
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
    return float(crps_empirical(pred, truth).mean())


@_with_by
def eval_coverage(pred, truth, *, alpha: float = 0.9) -> float:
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
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must be in (0, 1), got {alpha}"
        raise ValueError(msg)
    pred, truth = _as_sample_first(pred, truth)
    tail = (1.0 - alpha) / 2.0
    lo = np.quantile(pred, tail, axis=0)
    hi = np.quantile(pred, 1.0 - tail, axis=0)
    return float(((truth >= lo) & (truth <= hi)).mean())


@_with_by
def eval_pinball(pred, truth, *, quantile: float = 0.5) -> float:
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
    if not 0.0 < quantile < 1.0:
        msg = f"quantile must be in (0, 1), got {quantile}"
        raise ValueError(msg)
    pred, truth = _as_sample_first(pred, truth)
    estimate = np.quantile(pred, quantile, axis=0)
    diff = truth - estimate
    return float(np.maximum(quantile * diff, (quantile - 1.0) * diff).mean())


@_with_by
def eval_interval_score(pred, truth, *, alpha: float = 0.9) -> float:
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
        default) averages over every element. Otherwise ``forecast_logp`` is
        split at each combination of the ``by`` coordinates and each slice is
        scored on its own.

    Returns
    -------
    float or xarray.DataArray
        The log score over every value element. With ``by``, a DataArray over
        the ``by`` dims, in the order given and with the coordinates of
        ``forecast_logp``, holding the score of each slice. A missing value
        in ``forecast_logp`` gives a missing score for every slice that holds
        it.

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
        return _score_each_slice(
            lambda position: eval_log_score(forecast_logp.isel(position)), forecast_logp, by
        )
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
    return float(log_mean_density.mean())


def make_mase(train_data, *, seasonality: int = 1) -> Metric:
    """Build a Mean Absolute Scaled Error metric scaled by ``train_data``.

    MASE divides the forecast MAE (sample-median point estimate) by the
    in-sample MAE of the seasonal-naive forecast on ``train_data``. The scale
    is computed once at factory time as a single scalar pooled over every
    element of ``train_data`` (not per series). Lag differences are accumulated
    in float64 so integer and low-precision training data do not wrap.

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
        A metric ``mase(pred, truth, *, by=None) -> float`` equal to
        :func:`eval_mae` divided by the training scale; it accepts the same
        ``pred``/``truth``/``by`` inputs and raises the same errors as
        :func:`eval_mae`. With ``by`` it returns a DataArray of the score of
        each slice: the MAE of each slice divided by the same pooled scale. The scale
        is exposed as ``mase.scale``.

    Raises
    ------
    ValueError
        If ``seasonality < 1``, ``train_data`` is not longer than
        ``seasonality`` along time, or the seasonal-naive scale is zero
        (constant training series) or not finite (NaN or infinity in
        ``train_data``).
    """
    if seasonality < 1:
        msg = f"seasonality must be >= 1, got {seasonality}"
        raise ValueError(msg)
    if isinstance(train_data, xr.DataArray):
        train_data = train_data.transpose("time", ...).values
    train_data = np.asarray(train_data)
    if train_data.shape[0] <= seasonality:
        msg = (
            "train_data must be longer than seasonality along time "
            f"(got length {train_data.shape[0]}, seasonality {seasonality})"
        )
        raise ValueError(msg)
    # Integer counts and low-precision series wrap in the training dtype
    # (uint8 subtraction, abs of the int16 minimum). Accumulate in float64,
    # matching crps_empirical. copy=False leaves float64 input bitwise unchanged.
    lagged = train_data.astype(np.float64, copy=False)
    scale = float(np.abs(lagged[seasonality:] - lagged[:-seasonality]).mean())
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

    @_with_by
    def mase(pred, truth) -> float:
        return eval_mae(pred, truth) / scale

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
        scores the whole forecast. Otherwise ``pred`` and ``truth`` are split
        at each combination of the ``by`` coordinates and every metric is
        called on each slice as ``fn(pred_slice, truth_slice)``, so a metric
        needs no ``by`` parameter of its own.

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
    if by is not None:
        by = _check_by(pred, by)
        return xr.Dataset({name: _score_by(fn, pred, truth, by) for name, fn in metrics.items()})
    return {name: float(fn(pred, truth)) for name, fn in metrics.items()}
