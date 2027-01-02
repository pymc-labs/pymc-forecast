r"""Model stacking: weights for a mixture of forecast distributions.

Stacking combines the forecasts of :math:`K` models into one forecast
distribution :math:`\sum_k w_k p_k`, with weights :math:`w` on the simplex
(not negative, with sum one) that are learned from the cells of a backtest. A
cell is one value of the truth: one test window, one forecast step and one
element of every other dim of the data, such as a series.

:func:`stacking_cells` stacks the results of several backtests into one
``xarray.Dataset``: the truth, the forecast draws and the log densities of
every cell. It is the only function of this module that reads
:class:`~pymc_forecast.evaluate.BacktestResult`.

There are two routes to the weights:

- From forecast draws: :func:`mixture_crps_terms` reduces the draws and the
  truth to the two terms of the CRPS of a mixture,
  :func:`crps_stacking_weights` minimizes that CRPS, and :func:`mixture_crps`
  scores any weights on held-out cells. This route works for every model that
  returns forecast draws.
- From log densities of the truth: :func:`stacking_weights` maximizes the log
  score of the mixture, and :func:`log_score` scores any weights on held-out
  cells. This route needs ``backtest(log_score=True)``, so it works for the
  models whose ``forecast`` has a density (see
  :func:`~pymc_forecast.prediction.forecast`).

:func:`stack_forecasts` then draws sample paths from the mixture. The weights
of the first route, from the cells of a backtest::

    from pymc_forecast.stacking import (
        crps_stacking_weights,
        mixture_crps,
        mixture_crps_terms,
        stack_forecasts,
        stacking_cells,
    )

    cells = stacking_cells(results)  # dims: sample, window, step, model
    terms = mixture_crps_terms(cells["draws"], cells["truth"])  # Dataset: a, b
    fit, held_out = terms.isel(window=slice(0, 10)), terms.isel(window=slice(10, None))
    mean = fit.mean(["window", "step"])
    weights = crps_stacking_weights(mean["a"], mean["b"])["weights"]
    score = mixture_crps(held_out["a"], held_out["b"], weights).mean()
    paths = stack_forecasts(cells["draws"], weights, random_seed=0)

Every function takes and returns labeled arrays and finds the dims by name:
``model``, the sample dims (``chain`` and ``draw``, or ``sample``) and, in the
second term of the CRPS, ``model_other``. Every other dim is a cell dim. Two
inputs that differ on the coordinates of a shared dim raise ``ValueError``,
so the terms of some windows do not combine with the weights of other
windows. To keep some models, select them along ``model``
(``terms.sel(model=names)``); ``model_other`` follows. Weights may have dims
that the cells do not have, such as a ``forecast`` dim with one weight vector
per candidate forecast: :func:`mixture_crps` and :func:`log_score` then
return one score per entry. The dims, coordinates and variables that these
functions add have fixed names, the attributes of
:class:`~pymc_forecast.names.Stacking`.

Learn the weights on some windows and score them on other windows, and report
the score of equal weights next to the result.

Ported from numpyro_forecast, with the JAX solvers replaced by NumPy loops.

References
----------
Yuling Yao, Aki Vehtari, Daniel Simpson, Andrew Gelman (2018). "Using Stacking
to Average Bayesian Predictive Distributions". *Bayesian Analysis*.
"""

from collections.abc import Mapping, Sequence
from itertools import pairwise

import numpy as np
import xarray as xr

from pymc_forecast.data import FUTURE_DIM
from pymc_forecast.evaluate import BacktestResult
from pymc_forecast.metrics import crps_empirical, eval_log_score
from pymc_forecast.names import RECOGNIZED_SAMPLE_DIMS, Stacking, flatten_samples, value_dims

__all__ = [
    "crps_stacking_weights",
    "log_score",
    "mixture_crps",
    "mixture_crps_terms",
    "stack_forecasts",
    "stacking_cells",
    "stacking_weights",
]


def _labeled(array, called: str, *dims: str) -> xr.DataArray:
    """``array`` when it is a ``DataArray`` with the dims ``dims``; raise otherwise."""
    if not isinstance(array, xr.DataArray):
        msg = f"{called} must be an xarray.DataArray, got {type(array).__name__}"
        raise TypeError(msg)
    missing = [dim for dim in dims if dim not in array.dims]
    if missing:
        msg = f"{called} needs the dims {missing}, but it has the dims {array.dims}"
        raise ValueError(msg)
    return array


def _simplex_weights(weights) -> xr.DataArray:
    """Labeled ``weights`` as floats, after a check that they are on the simplex.

    The sum along ``model`` may differ from one by the square root of the
    machine epsilon of the weights' dtype (``1.5e-8`` for ``float64``).
    """
    weights = _labeled(weights, "weights", Stacking.MODEL)
    if not np.issubdtype(weights.dtype, np.floating):
        weights = weights.astype(float)  # a one-hot boolean or integer mask
    tolerance = float(np.sqrt(np.finfo(weights.dtype).eps))
    total = weights.sum(Stacking.MODEL).values
    # A missing or infinite weight fails one of the two comparisons.
    if not ((weights.values >= 0).all() and (np.abs(total - 1.0) <= tolerance).all()):
        msg = (
            f"weights must be finite, not negative, and sum to one along '{Stacking.MODEL}' "
            f"within {tolerance:.1e}; divide them by their sum"
        )
        raise ValueError(msg)
    return weights


def _follow_model(b) -> xr.DataArray:
    """The term ``b`` with ``model_other`` in the order of ``model``.

    ``terms.sel(model=names)`` selects along ``model`` only. The two dims
    name the same models, so the second one follows the first.
    """
    b = _labeled(b, "b", Stacking.MODEL, Stacking.MODEL_OTHER)
    if Stacking.MODEL in b.indexes and Stacking.MODEL_OTHER in b.indexes:
        b = b.sel({Stacking.MODEL_OTHER: b.indexes[Stacking.MODEL]})
    return b


def _on_cells(array: xr.DataArray, template: xr.DataArray, called: str) -> np.ndarray:
    """The values of ``array`` on every cell of ``template``, in its dim order."""
    extra = [dim for dim in array.dims if dim not in template.dims]
    if extra:
        msg = f"{called} has the dims {extra}, which are not among the dims {template.dims}"
        raise ValueError(msg)
    xr.align(template, array, join="exact")
    return array.broadcast_like(template).transpose(*template.dims).values


def _draws_matching_truth(draws, truth) -> xr.DataArray:
    """``draws`` with model labels, on the sample dims, the dims of ``truth`` and ``model``.

    The dims come back in that order. Raise if ``draws`` has other dims.
    """
    draws = _labeled(draws, "draws", Stacking.MODEL)
    cells = _labeled(truth, "truth").dims
    if set(value_dims(draws)) != {*cells, Stacking.MODEL}:
        msg = (
            f"draws must have sample dims, '{Stacking.MODEL}' and the dims {cells} of truth; "
            f"got the dims {draws.dims}"
        )
        raise ValueError(msg)
    if Stacking.MODEL not in draws.indexes:
        # Positions as labels: a later selection along model must reach model_other too.
        draws = draws.assign_coords({Stacking.MODEL: np.arange(draws.sizes[Stacking.MODEL])})
    return draws.transpose(..., *cells, Stacking.MODEL)


def _half_mean_difference(z: np.ndarray) -> np.ndarray:
    """Half the mean of ``|z[i] - z[j]|`` over all pairs of draws (axis 0), from one sort."""
    center = z.mean(axis=0)
    return np.abs(z - center).mean(axis=0) - crps_empirical(z, center)


def _absolute_error_term(samples: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """The term ``a``: the mean of ``|x_k[i] - y|`` over the draws, for each cell and model."""
    return np.abs(samples - truth[..., None]).mean(axis=0)


def _cross_mean_distance(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The mean of ``|first_k[i] - second_l[j]|`` over all pairs of draws, for each model pair.

    It is four times the half mean difference of the two sets pooled, minus
    that of each set.
    """
    spread_first, spread_second = _half_mean_difference(first), _half_mean_difference(second)
    num_models = first.shape[-1]
    cross = np.empty((*spread_first.shape, num_models))
    for k in range(num_models):
        for other in range(num_models):
            pooled = np.concatenate([first[..., k], second[..., other]])
            cross[..., k, other] = (
                4.0 * _half_mean_difference(pooled)
                - spread_first[..., k]
                - spread_second[..., other]
            )
    return cross


def _model_distance_term(samples: np.ndarray) -> np.ndarray:
    """The term ``b``, between the two halves of the draws and symmetric in the two models."""
    half = samples.shape[0] // 2
    cross = _cross_mean_distance(samples[:half], samples[half : 2 * half])
    return 0.5 * (cross + np.swapaxes(cross, -1, -2))


def _terms_dataset(template: xr.DataArray, a: np.ndarray, b: np.ndarray) -> xr.Dataset:
    """Label the two terms: ``a`` as ``template``, ``b`` with ``model_other`` as its last dim."""
    return xr.Dataset(
        {
            Stacking.A: template.copy(data=a),
            Stacking.B: xr.DataArray(
                b,
                dims=(*template.dims, Stacking.MODEL_OTHER),
                coords={**template.coords, Stacking.MODEL_OTHER: template[Stacking.MODEL].values},
            ),
        }
    )


def mixture_crps_terms(draws, truth) -> xr.Dataset:
    r"""Reduce forecast draws to the two terms of the CRPS of a mixture.

    For draws :math:`X_k` of model :math:`k` and the truth :math:`y` of one
    cell, the CRPS of the mixture :math:`F_w = \sum_k w_k F_k` is

    .. math::

        \mathrm{CRPS}(F_w, y) = \sum_k w_k a_k - \tfrac{1}{2} \sum_{k,l} w_k w_l b_{kl},

    .. math::

        a_k = \mathbb{E}|X_k - y|, \qquad b_{kl} = \mathbb{E}|X_k - X_l|,

    with :math:`X_k` and :math:`X_l` independent, also for :math:`k = l`. The
    diagonal :math:`b_{kk}` is the spread of model :math:`k` and is not zero.

    :math:`a_k` is the mean of :math:`|x_k[i] - y|` over all draws.
    :math:`b` pairs draws from the two halves of the sample axis. With
    :math:`h = \lfloor S / 2 \rfloor`, :math:`u_k` the first :math:`h` draws
    of model :math:`k` and :math:`v_k` the next :math:`h`,

    .. math::

        b_{kl} = \tfrac{1}{2} \big( \mathrm{cross}(u_k, v_l) + \mathrm{cross}(u_l, v_k) \big),

    where :math:`\mathrm{cross}(u, v)` is the mean of :math:`|u[i] - v[j]|`
    over all :math:`h^2` pairs. So a draw is never paired with itself, and
    never with the draw of another model at the same index (backtests that
    share one seed give draws that are correlated across models at the same
    index). With all :math:`S^2` pairs the objective favors mixtures by a
    term of order :math:`1 / S`.

    The cost is :math:`K^2` sorts of :math:`2h` draws per cell.

    Parameters
    ----------
    draws : xarray.DataArray
        Forecast draws with the dim ``model``, sample dims named ``chain``,
        ``draw`` or ``sample`` (at least 4 draws) and the dims of ``truth``,
        such as the variable ``draws`` of :func:`stacking_cells`. An odd
        number of draws drops the last draw from ``b`` only.
    truth : xarray.DataArray
        The truth of each cell, on the scale of ``draws``. Its dims are the
        cell dims.

    Returns
    -------
    xarray.Dataset
        The variables ``a``, on the cell dims and ``model``, and ``b``, on
        the cell dims, ``model`` and ``model_other``. ``b`` is symmetric. The
        CRPS is linear in both, so their mean over cells is all that
        :func:`crps_stacking_weights` needs. A cell whose truth is missing
        (NaN), or where a draw of any model is missing, is missing in ``a``
        and in ``b`` for every model, so the ``mean`` of xarray leaves it out
        for all the models alike. Draws without ``model`` labels get the
        positions ``0, 1, ...`` as labels of both model dims.

    Raises
    ------
    TypeError
        If ``draws`` or ``truth`` is not a ``DataArray``.
    ValueError
        If ``draws`` has no ``model`` dim, no sample dim or fewer than 4
        draws; if its other dims are not the dims of ``truth``; or if the
        two differ on the coordinates of a shared dim.
    """
    draws = _draws_matching_truth(draws, truth)
    samples = flatten_samples(draws, "draws").astype(np.float64, copy=False)
    template = draws.isel(
        {dim: 0 for dim in draws.dims if dim in RECOGNIZED_SAMPLE_DIMS}, drop=True
    )
    xr.align(template, truth, join="exact")
    num_draws = samples.shape[0]
    if num_draws < 4:
        msg = f"mixture_crps_terms needs at least 4 draws, got {num_draws}: each half needs 2"
        raise ValueError(msg)

    a = _absolute_error_term(samples, truth.values)
    b = _model_distance_term(samples)
    # A missing truth or a missing draw of one model: the cell is missing for every model.
    missing = np.isnan(a).any(axis=-1)
    a[missing] = np.nan
    b[missing] = np.nan
    return _terms_dataset(template, a, b)


def mixture_crps(a, b, weights) -> xr.DataArray:
    r"""CRPS of a mixture of forecasts, for each cell.

    With the terms of :func:`mixture_crps_terms`, the score of the weights
    :math:`w` is

    .. math::

        \mathrm{CRPS}(F_w, y) = \sum_k w_k a_k - \tfrac{1}{2} \sum_{k,l} w_k w_l b_{kl}.

    One-hot weights give the CRPS of one model, :math:`a_k - b_{kk} / 2`.
    This is the score to compare candidates with, single models included: it
    is the held-out score of a weight vector. The CRPS in the ``metrics`` of
    a :class:`~pymc_forecast.evaluate.BacktestResult` comes from
    :func:`~pymc_forecast.metrics.crps_empirical`, which counts all pairs of
    draws and is higher by a term of order :math:`1 / S` that depends on the
    spread of the model. Do not subtract a number of one from a number of the
    other.

    Parameters
    ----------
    a : xarray.DataArray
        First term, with the dim ``model``.
    b : xarray.DataArray
        Second term, with the dims ``model`` and ``model_other``.
    weights : xarray.DataArray
        Model weights with the dim ``model``: finite, not negative, with sum
        one along ``model``. A boolean or integer one-hot mask counts. Their
        other dims are matched by name: a cell dim applies the weights per
        cell, and a new dim, such as one entry per candidate forecast or the
        draws of a posterior of the weights, becomes a dim of the result.

    Returns
    -------
    xarray.DataArray
        The CRPS of the mixture for each cell (and each entry of a new dim of
        the weights). Lower is better.

    Raises
    ------
    TypeError
        If an argument is not a ``DataArray``.
    ValueError
        If ``a`` or ``weights`` has no ``model`` dim or ``b`` lacks ``model``
        or ``model_other``; if the weights are not on the simplex; or if two
        arguments differ on the coordinates of a shared dim.
    """
    a = _labeled(a, "a", Stacking.MODEL)
    b = _follow_model(b)
    weights = _simplex_weights(weights)
    other = weights.rename({Stacking.MODEL: Stacking.MODEL_OTHER})
    with xr.set_options(arithmetic_join="exact"):
        spread = xr.dot(weights, b, other, dim=[Stacking.MODEL, Stacking.MODEL_OTHER])
        return xr.dot(a, weights, dim=Stacking.MODEL) - 0.5 * spread


def _solve_crps_weights(
    a: np.ndarray, b: np.ndarray, tol: float, max_iter: int
) -> tuple[np.ndarray, float]:
    """Run the loop of :func:`crps_stacking_weights` on ``(models,)`` and ``(models, models)``."""
    scale = (a - 0.5 * np.diagonal(b)).min()
    # Near-exact forecasts give a scale that rounds to zero or below it: keep the unit then.
    if not scale > np.finfo(float).eps * a.min():
        scale = 1.0
    a, b = a / scale, b / scale
    weights = np.full(a.shape, 1.0 / a.size)
    for iteration in range(max(max_iter, 0) + 1):
        gradient = a - b @ weights
        gap = gradient @ weights - gradient.min()
        if not gap > tol or iteration == max_iter:  # a NaN gap stops the loop too
            break
        # Move weight from the model with the largest gradient among the models that
        # have weight to the model with the smallest gradient, by the exact minimizer
        # along that pair.
        lowest = gradient.argmin()
        highest = np.where(weights > 0, gradient, -np.inf).argmax()
        curvature = 2.0 * b[highest, lowest] - b[highest, highest] - b[lowest, lowest]
        amount = weights[highest]
        if curvature > 0:
            amount = min(amount, (gradient[highest] - gradient[lowest]) / curvature)
        weights[lowest] += amount
        weights[highest] -= amount
    if not np.isfinite(gap):
        return np.full(a.shape, np.nan), gap
    return weights / weights.sum(), gap


def crps_stacking_weights(a, b, *, tol: float = 1e-6, max_iter: int = 10_000) -> xr.Dataset:
    r"""Weights that minimize the CRPS of a mixture of forecasts.

    The function minimizes, over the weights :math:`w` on the simplex,

    .. math::

        f(w) = \sum_k w_k a_k - \tfrac{1}{2} \sum_{k,l} w_k w_l b_{kl},

    with exact steps along pairs of models. The objective is linear in the
    terms, so the solver takes their mean over the cells, and the caller
    chooses the mean: ``terms.mean(["window", "step"])`` for equal cell
    weights, or a weighted mean over ``window`` for recency weights.

    The terms are divided by the CRPS of the best single model, so ``tol`` is
    a fraction of that CRPS and does not depend on the unit of the data. A
    step moves weight from the model with the largest gradient among the
    models that have weight to the model with the smallest gradient. The loop
    stops when

    .. math::

        \mathrm{gap}(w) = \nabla f(w)^\top w - \min_k \nabla f(w)_k

    is at most ``tol``. A small gap says that the point is stationary. It
    bounds :math:`f(w) - \min f` only when the estimated objective is convex.
    The exact objective is convex, but the estimate can lose convexity along
    a direction where two candidates are statistically the same, more often
    with few draws: use 50 draws or more.

    The weights are not regularized. With few windows they can be worse than
    equal weights on held-out windows, so always report equal weights next to
    the result.

    Parameters
    ----------
    a : xarray.DataArray
        First term of :func:`mixture_crps_terms`, averaged over the cells:
        the one dim ``model``.
    b : xarray.DataArray
        Second term, averaged over the cells: the dims ``model`` and
        ``model_other``.
    tol : float, default 1e-6
        Largest gap at which the loop stops, as a fraction of the CRPS of the
        best single model.
    max_iter : int, default 10_000
        Largest number of steps.

    Returns
    -------
    xarray.Dataset
        The variables ``weights``, on ``model``, and ``gap``, the gap that
        the loop tested. A missing value (NaN) in the terms gives missing
        weights.

    Raises
    ------
    TypeError
        If ``a`` or ``b`` is not a ``DataArray``.
    ValueError
        If ``a`` has another dim than ``model`` or ``b`` another dim than
        ``model`` and ``model_other`` (take the mean of the terms over the
        cell dims first), or if the two differ on the ``model`` labels.
    """
    a = _labeled(a, "a", Stacking.MODEL)
    b = _follow_model(b)
    if a.dims != (Stacking.MODEL,) or set(b.dims) != {Stacking.MODEL, Stacking.MODEL_OTHER}:
        msg = (
            f"a must have the one dim '{Stacking.MODEL}' and b the dims '{Stacking.MODEL}' and "
            f"'{Stacking.MODEL_OTHER}', but a has {a.dims} and b has {b.dims}: take the mean of "
            'the terms over the cell dims first, for example terms.mean(["window", "step"])'
        )
        raise ValueError(msg)
    xr.align(a, b, join="exact")
    weights, gap = _solve_crps_weights(
        a.values.astype(float),
        b.transpose(Stacking.MODEL, Stacking.MODEL_OTHER).values.astype(float),
        tol,
        max_iter,
    )
    return xr.Dataset({Stacking.WEIGHTS: a.copy(data=weights), Stacking.GAP: gap})


def stack_forecasts(draws, weights, *, random_seed=None) -> xr.DataArray:
    r"""Draw sample paths from a mixture of forecasts.

    Every sample path gets one number :math:`u` in :math:`[0, 1)` and takes,
    at each cell, the draw of the first model whose cumulative weight is
    above :math:`u`. The numbers are stratified: one in each interval of
    length :math:`1 / S`, in random order. So:

    - Every cell has the exact mixture marginal, and the cumulative share of
      the models among the :math:`S` paths is within :math:`1 / S` of the
      cumulative weight.
    - With one weight vector, every sample path comes from one model, also
      across the series of a panel.
    - With weights that change by cell, a path changes model only where the
      cumulative weights cross its :math:`u`, and it has a jump there.

    A mixture of calibrated forecasts is overdispersed: its coverage is above
    nominal (Gneiting and Ranjan 2013).

    Parameters
    ----------
    draws : xarray.DataArray
        Forecast draws with the dim ``model`` and sample dims named
        ``chain``, ``draw`` or ``sample``, such as the variable ``draws`` of
        :func:`stacking_cells`. Every other dim is a cell dim.
    weights : xarray.DataArray
        Model weights with the dim ``model`` and any of the cell dims of
        ``draws``, and no other dim: finite, not negative, with sum one along
        ``model``.
    random_seed : int, numpy.random.Generator or None, optional
        Seed for the numbers :math:`u`, passed to
        ``numpy.random.default_rng``.

    Returns
    -------
    xarray.DataArray
        One draw of the mixture per sample path and cell: the dims of
        ``draws`` without ``model``, sample dims first, with the dtype of
        ``draws``.

    Raises
    ------
    TypeError
        If ``draws`` or ``weights`` is not a ``DataArray``.
    ValueError
        If ``draws`` has no ``model`` dim or no sample dim; if ``weights``
        has no ``model`` dim or a dim that ``draws`` does not have; if the
        weights are not on the simplex; or if the two differ on the
        coordinates of a shared dim.

    References
    ----------
    Tilmann Gneiting, Roopesh Ranjan (2013). "Combining predictive
    distributions". *Electronic Journal of Statistics*.
    """
    draws = _labeled(draws, "draws", Stacking.MODEL)
    weights = _simplex_weights(weights)
    sample_dims = [dim for dim in draws.dims if dim in RECOGNIZED_SAMPLE_DIMS]
    if not sample_dims:
        msg = (
            f"draws need a sample dim (one of {RECOGNIZED_SAMPLE_DIMS}); got the dims {draws.dims}"
        )
        raise ValueError(msg)
    draws = draws.transpose(*sample_dims, ..., Stacking.MODEL)
    template = draws.isel({dim: 0 for dim in sample_dims}, drop=True)
    cumulative = np.cumsum(_on_cells(weights, template, "weights"), axis=-1)
    values = draws.values.reshape(-1, *cumulative.shape)
    num_paths = values.shape[0]
    rng = np.random.default_rng(random_seed)
    u = (rng.permutation(num_paths) + rng.uniform(size=num_paths)) / num_paths
    u = u.reshape(num_paths, *[1] * cumulative.ndim)
    # The second condition skips a model only while weight is left to its right, so a u
    # that rounds to 1.0 never selects a last model of weight zero.
    skipped = (u >= cumulative[..., :-1]) & (cumulative[..., :-1] < cumulative[..., -1:])
    paths = np.take_along_axis(values, skipped.sum(axis=-1, keepdims=True), axis=-1)
    stacked = draws.isel({Stacking.MODEL: 0}, drop=True)
    return stacked.copy(data=paths.reshape(stacked.shape))


def log_score(log_density, weights) -> xr.DataArray:
    r"""Log density of a mixture of forecasts, for each cell.

    With :math:`L_{ck}` the log density of the truth of cell :math:`c` under
    model :math:`k`, the result is

    .. math::

        \log \sum_k w_k \exp L_{ck},

    computed in log space. Its mean over the cells is the objective of
    :func:`stacking_weights`, so it is the held-out score of a weight vector.

    Parameters
    ----------
    log_density : xarray.DataArray
        Log densities with the dim ``model``, such as the variable
        ``log_density`` of :func:`stacking_cells`.
    weights : xarray.DataArray
        Model weights, with the rules of the ``weights`` of
        :func:`mixture_crps`.

    Returns
    -------
    xarray.DataArray
        The log score of the mixture for each cell (and each entry of a new
        dim of the weights), in nats. Higher is better. A model of weight
        zero does not count, so a cell is minus infinity only when every
        model with weight gives its truth no density.

    Raises
    ------
    TypeError
        If ``log_density`` or ``weights`` is not a ``DataArray``.
    ValueError
        If an argument has no ``model`` dim; if the weights are not on the
        simplex; or if the two differ on the coordinates of a shared dim.
    """
    log_density = _labeled(log_density, "log_density", Stacking.MODEL)
    weights = _simplex_weights(weights)
    # The log of a weight of zero is minus infinity, and a missing log density stays missing.
    with xr.set_options(arithmetic_join="exact"), np.errstate(divide="ignore", invalid="ignore"):
        return (log_density + np.log(weights)).reduce(np.logaddexp.reduce, dim=Stacking.MODEL)


def _score_and_gradient(
    log_p: np.ndarray, pi: np.ndarray, weights: np.ndarray
) -> tuple[float, np.ndarray]:
    """Weighted mean log score of a mixture and its gradient in the weights.

    ``log_p`` is ``(cells, models)`` and the cell weights ``pi`` sum to one.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        mixture = np.logaddexp.reduce(log_p + np.log(weights), axis=-1)
    return pi @ mixture, pi @ np.exp(log_p - mixture[:, None])


def _squarem_step(
    weights: np.ndarray, score: float, gradient: np.ndarray, log_p: np.ndarray, pi: np.ndarray
) -> tuple[np.ndarray, float, np.ndarray]:
    """One iteration of the solver of :func:`stacking_weights`.

    Two fixed-point updates ``w <- w * gradient`` and a SQUAREM extrapolation
    from them (Varadhan and Roland 2008). The extrapolated point is kept only
    on the simplex and with a score that is not lower; the last resort is the
    first update, which never lowers the score.
    """
    once = weights * gradient
    once_score, once_gradient = _score_and_gradient(log_p, pi, once)
    twice = once * once_gradient
    r = once - weights
    v = (twice - once) - r
    with np.errstate(divide="ignore", invalid="ignore"):
        # NaN when the two updates do not move; the test below catches it.
        alpha = np.minimum(-np.sqrt((r @ r) / (v @ v)), -1.0)
        jump = weights - 2.0 * alpha * r + alpha**2 * v
        jump = jump / jump.sum()
    # On the simplex: finite, not negative, and zero only where the weight already is zero.
    on_simplex = np.isfinite(jump).all() and ((jump > 0) | ((jump == 0) & (weights == 0))).all()
    candidate = jump if on_simplex else twice
    candidate_score, candidate_gradient = _score_and_gradient(log_p, pi, candidate)
    if candidate_score >= score:
        return candidate, candidate_score, candidate_gradient
    return once, once_score, once_gradient


def _solve_log_score_weights(
    log_density: np.ndarray, cell_weights: np.ndarray, tol: float, max_iter: int
) -> tuple[np.ndarray, float]:
    """Run the loop of :func:`stacking_weights` on ``(cells, models)`` and ``(cells,)`` arrays."""
    num_models = log_density.shape[-1]
    pi = np.where(cell_weights >= 0, cell_weights, np.nan)
    with np.errstate(invalid="ignore"):
        # A shift of a cell changes no weight. With the largest log density of each cell
        # taken off, the score stays near zero and the comparison of two scores keeps its
        # digits. A cell of weight zero is replaced by zeros.
        shifted = log_density - log_density.max(axis=-1, keepdims=True)
        log_p = np.where(pi[:, None] > 0, shifted, 0.0)
        total = pi.sum()
        pi = pi / total
    weights = np.full(num_models, 1.0 / num_models)
    score, gradient = _score_and_gradient(log_p, pi, weights)
    gap = gradient.max() - 1.0
    iteration = 0
    while gap > tol and iteration < max_iter:
        weights, score, gradient = _squarem_step(weights, score, gradient, log_p, pi)
        gap = gradient.max() - 1.0
        iteration += 1
    # No cell at all has a total of zero and a gap of minus one: it has no answer either.
    if not total > 0 or not np.isfinite(gap):
        return np.full(num_models, np.nan), np.nan
    return weights / weights.sum(), gap


def stacking_weights(
    log_density, *, cell_weights=None, tol: float = 1e-6, max_iter: int = 10_000
) -> xr.Dataset:
    r"""Weights that maximize the log score of a mixture of forecasts.

    With :math:`L_{ck}` the log density of the truth of cell :math:`c` under
    model :math:`k`, :math:`p_{ck} = \exp L_{ck}` and cell weights
    :math:`\pi_c`, the function maximizes, over the weights :math:`w` on the
    simplex,

    .. math::

        f(w) = \frac{\sum_c \pi_c \log \sum_k w_k p_{ck}}{\sum_c \pi_c}.

    This is complete-pooling stacking: one weight vector for all cells (Yao
    et al. 2018). The solver starts from the fixed-point update for mixture
    weights (Cover 1984), which is also the EM step for mixture proportions
    with known components:

    .. math::

        g_k(w) = \frac{1}{\sum_c \pi_c} \sum_c \pi_c \frac{p_{ck}}{\sum_l w_l p_{cl}},
        \qquad w_k \leftarrow w_k g_k(w).

    This update keeps the weights on the simplex and never lowers the score,
    but it needs thousands of steps when one model takes almost all the
    weight. So each iteration extrapolates from two updates with the squared
    iterative method SQUAREM (Varadhan and Roland 2008). The loop keeps the
    extrapolated point only when it is on the simplex and its score is not
    below the score of the current point, and takes plain updates otherwise.
    :math:`g` is the gradient of :math:`f` and :math:`f` is concave, so

    .. math::

        \max_w f - f(w) \le \mathrm{gap}(w) = \max_k g_k(w) - 1,

    and the loop stops when the gap is at most ``tol``. With ``max_iter``
    reached, the weights are still a valid point and the gap is its bound.

    A shift of the log densities of a cell by a constant changes no weight,
    and a cell with weight zero is left out. So ``cell_weights`` of zero
    leave out a cell with a missing truth or with no finite density.

    Stacking weights are not posterior model probabilities, and a model with
    weight zero is not thereby wrong: the other models already cover what it
    predicts. The weights are not regularized. With few windows they can be
    worse than equal weights on held-out windows, so always report equal
    weights next to the result.

    Parameters
    ----------
    log_density : xarray.DataArray
        Log densities with the dim ``model``, such as the variable
        ``log_density`` of :func:`stacking_cells`. Every other dim is a cell
        dim.
    cell_weights : xarray.DataArray, optional
        Weights of the cells, not negative, with any of the cell dims of
        ``log_density``: one weight per window has the one dim ``window``.
        All one by default. A boolean mask counts. Use them for recency
        weights along ``window``.
    tol : float, default 1e-6
        Largest gap at which the loop stops, in nats per cell.
    max_iter : int, default 10_000
        Largest number of iterations, with two passes over the cells each.

    Returns
    -------
    xarray.Dataset
        The variables ``weights``, on ``model``, and ``gap``, the gap that
        the loop tested. Both are missing (NaN) when a cell with positive
        weight has a missing value or has a density of zero under every
        model, when a cell weight is negative or missing, and when the cell
        weights are all zero or there is no cell.

    Raises
    ------
    TypeError
        If ``log_density`` or ``cell_weights`` is not a ``DataArray``.
    ValueError
        If ``log_density`` has no ``model`` dim; if ``cell_weights`` has a
        dim that ``log_density`` does not have; or if the two differ on the
        coordinates of a shared dim.

    References
    ----------
    Thomas M. Cover (1984). "An algorithm for maximizing expected log
    investment return". *IEEE Transactions on Information Theory*.

    Ravi Varadhan, Christophe Roland (2008). "Simple and Globally Convergent
    Methods for Accelerating the Convergence of Any EM Algorithm".
    *Scandinavian Journal of Statistics*.

    Yuling Yao, Aki Vehtari, Daniel Simpson, Andrew Gelman (2018). "Using
    Stacking to Average Bayesian Predictive Distributions". *Bayesian
    Analysis*.
    """
    log_density = _labeled(log_density, "log_density", Stacking.MODEL).transpose(
        ..., Stacking.MODEL
    )
    template = log_density.isel({Stacking.MODEL: 0}, drop=True)
    if cell_weights is None:
        pi = np.ones(template.shape)
    else:
        pi = _on_cells(_labeled(cell_weights, "cell_weights"), template, "cell_weights")
    num_models = log_density.sizes[Stacking.MODEL]
    weights, gap = _solve_log_score_weights(
        log_density.values.reshape(-1, num_models).astype(float),
        pi.ravel().astype(float),
        tol,
        max_iter,
    )
    weights = xr.DataArray(weights, dims=Stacking.MODEL, coords=log_density[Stacking.MODEL].coords)
    return xr.Dataset({Stacking.WEIGHTS: weights, Stacking.GAP: gap})


def _describe(name, window: int, result: BacktestResult) -> str:
    """Name one window of one model in an error message."""
    return f"model {name!r}, window {window} (t1={result.t1}, t2={result.t2})"


def _require_same_blocks(blocks: Mapping[str, Sequence[tuple[int, int]]]) -> None:
    """Raise unless every model has the ``(t1, t2)`` test blocks of the first model."""
    first_name, first = next(iter(blocks.items()))
    for name, model_blocks in blocks.items():
        if not model_blocks:
            msg = f"model {name!r} has no window"
            raise ValueError(msg)
        if len(model_blocks) != len(first):
            msg = (
                f"model {name!r} has {len(model_blocks)} windows, but model {first_name!r} has "
                f"{len(first)}: the models must score the same (t1, t2) test blocks"
            )
            raise ValueError(msg)
        for window, (block, first_block) in enumerate(zip(model_blocks, first, strict=True)):
            if block != first_block:
                msg = (
                    f"model {name!r}, window {window}: the test block (t1, t2) is {block}, but "
                    f"model {first_name!r} scored {first_block}; the models must score the "
                    "same test blocks"
                )
                raise ValueError(msg)


def _require_equal_block_lengths(blocks: Sequence[tuple[int, int]]) -> None:
    """Raise unless every test block has the length of the first one."""
    length = blocks[0][1] - blocks[0][0]
    for window, (t1, t2) in enumerate(blocks):
        if t2 - t1 != length:
            msg = (
                f"window {window}: the test block (t1, t2) = ({t1}, {t2}) has {t2 - t1} steps, "
                f"but window 0 has {length}; run the backtest with min_test_window=test_window, "
                "or drop the short window, for example results[name][:-1]"
            )
            raise ValueError(msg)


def _require_disjoint_blocks(blocks: Sequence[tuple[int, int]]) -> None:
    """Raise if two test blocks overlap, whatever the order of the windows."""
    order = sorted(range(len(blocks)), key=blocks.__getitem__)
    for before, after in pairwise(order):
        if blocks[after][0] < blocks[before][1]:
            msg = (
                f"the test blocks of windows {before} and {after} overlap, (t1, t2) = "
                f"{blocks[before]} and {blocks[after]}; run the backtest with stride >= "
                "test_window, or keep every h-th window, for example results[name][::h]"
            )
            raise ValueError(msg)


def _require_stackable_blocks(windows: Mapping[str, Sequence[BacktestResult]]) -> None:
    """Raise ``ValueError`` unless the test blocks of the backtests can be stacked.

    Every model must have the ``(t1, t2)`` test blocks of the first model,
    and those blocks must have one length and must not overlap, so that each
    cell counts once. The training start ``t0`` is not part of a block.
    """
    if not windows:
        msg = "results is empty: pass the backtest results of at least one model"
        raise ValueError(msg)
    blocks = {name: [(r.t1, r.t2) for r in rows] for name, rows in windows.items()}
    _require_same_blocks(blocks)
    first = next(iter(blocks.values()))
    _require_equal_block_lengths(first)
    _require_disjoint_blocks(first)


def _require_kept_predictions(windows: Mapping[str, Sequence[BacktestResult]]) -> None:
    """Raise unless every result kept its prediction and its truth."""
    for name, rows in windows.items():
        for window, result in enumerate(rows):
            if result.prediction is None or result.truth is None:
                msg = (
                    f"{_describe(name, window, result)} has no prediction: run the backtest "
                    "with keep_predictions=True"
                )
                raise ValueError(msg)


def _require_same_truth(windows: Mapping[str, Sequence[BacktestResult]]) -> None:
    """Raise unless every model was scored on the truth of the first model."""
    first_name, reference = next(iter(windows.items()))
    for name, rows in windows.items():
        for window, (result, first) in enumerate(zip(rows, reference, strict=True)):
            if not result.truth.equals(first.truth):
                msg = (
                    f"{_describe(name, window, result)}: the truth is not the truth of model "
                    f"{first_name!r}, so the two models were scored on different values (for "
                    "example with different transform functions)"
                )
                raise ValueError(msg)


def _require_unreserved_dims(truth: xr.DataArray) -> None:
    """Raise if a dim of the truth has a name that the cells add."""
    reserved = {Stacking.SAMPLE, Stacking.WINDOW, Stacking.MODEL, Stacking.STEP}
    taken = reserved & set(truth.dims)
    if taken:
        msg = f"the truth has the dims {sorted(taken)}, which the cells add: rename them"
        raise ValueError(msg)


def _require_same_layout(truths: Sequence[xr.DataArray]) -> None:
    """Raise unless the truth of every window has the dims and the shape of window 0."""
    template = truths[0]
    for window, truth in enumerate(truths):
        if truth.dims != template.dims or truth.shape != template.shape:
            msg = (
                f"window {window}: the truth has the dims {truth.dims} and the shape "
                f"{truth.shape}, but window 0 has {template.dims} and {template.shape}"
            )
            raise ValueError(msg)


def _aligned(array: xr.DataArray, truth: xr.DataArray) -> xr.DataArray:
    """``array`` on the labels of ``truth``, with the dims of ``truth`` last and in its order."""
    labels = {
        dim: truth.indexes[dim]
        for dim in truth.dims
        if dim in array.indexes and dim in truth.indexes
    }
    return array.sel(labels).transpose(..., *truth.dims)


def _log_predictive_density(forecast_logp: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    r"""Reduce the log density of each draw to the log density of each cell and its ESS.

    With :math:`L_s` the log density of a cell under draw :math:`s` of
    :math:`S`, the two results are :math:`\log \frac{1}{S} \sum_s \exp L_s`
    and :math:`(\sum_s \exp L_s)^2 / \sum_s \exp 2 L_s`, the number of draws
    that carry the mean. The second is zero where no draw gives the truth any
    density and is clipped at :math:`S`, which rounding would otherwise pass.
    """
    dims = value_dims(forecast_logp)
    log_density = eval_log_score(forecast_logp, by=dims).values
    num_draws = forecast_logp.size // log_density.size
    with np.errstate(invalid="ignore"):
        ess = num_draws * np.exp(
            2.0 * log_density - eval_log_score(2.0 * forecast_logp, by=dims).values
        )
    return log_density, np.where(np.isneginf(log_density), 0.0, np.minimum(ess, num_draws))


def _window_draws(name, window: int, result: BacktestResult) -> np.ndarray:
    """The draws of one window on the cells of its truth, draws first; raise on other dims."""
    truth = result.truth
    if set(value_dims(result.prediction)) != set(truth.dims):
        msg = (
            f"{_describe(name, window, result)}: the prediction has the value dims "
            f"{value_dims(result.prediction)}, but its truth has {truth.dims}"
        )
        raise ValueError(msg)
    return flatten_samples(_aligned(result.prediction, truth), "prediction")


def _stack_draws(windows: Mapping[str, Sequence[BacktestResult]]) -> np.ndarray:
    """The draws of every model and window in one array: draws, windows, cells, models.

    The array is allocated once and filled one window at a time, so there is
    no second copy of the draws. Raise if the draws of a window do not have
    the sample count of the first window or the shape of the truth.
    """
    names = list(windows)
    reference = windows[names[0]]
    cells = reference[0].truth.shape
    dtype = np.result_type(*(r.prediction.dtype for rows in windows.values() for r in rows))
    draws = None
    for model, (name, rows) in enumerate(windows.items()):
        for window, result in enumerate(rows):
            values = _window_draws(name, window, result)
            if draws is None:
                draws = np.empty((values.shape[0], len(reference), *cells, len(names)), dtype)
            if values.shape != (draws.shape[0], *cells):
                msg = (
                    f"{_describe(name, window, result)}: the draws have the shape "
                    f"{values.shape}, but the cells need {(draws.shape[0], *cells)}: "
                    f"the sample count of window 0 of model {names[0]!r}, then the shape of "
                    "the truth"
                )
                raise ValueError(msg)
            draws[:, window, ..., model] = values
    return draws


def _stack_densities(
    windows: Mapping[str, Sequence[BacktestResult]],
) -> tuple[np.ndarray, np.ndarray]:
    """The log density and its effective sample size: windows, cells, models."""
    # One (log density, effective sample size) pair per model and window.
    pairs = [
        [_log_predictive_density(_aligned(r.forecast_logp, r.truth)) for r in rows]
        for rows in windows.values()
    ]
    log_density, ess = (
        np.stack([np.stack([pair[position] for pair in rows]) for rows in pairs], axis=-1)
        for position in range(2)
    )
    return log_density, ess


def _cell_dims(truth: xr.DataArray) -> tuple[str, ...]:
    """The dims of the truth of a window, with ``step`` in the place of ``time_future``."""
    return tuple(Stacking.STEP if dim == FUTURE_DIM else dim for dim in truth.dims)


def _cell_coords(names: Sequence, reference: Sequence[BacktestResult]) -> dict:
    """The coordinates of the cells, from the model names and the windows of the first model."""
    template = reference[0].truth
    coords = {
        dim: template.indexes[dim]
        for dim in template.dims
        if dim != FUTURE_DIM and dim in template.indexes
    }
    if FUTURE_DIM in template.dims:
        coords[Stacking.STEP] = np.arange(1, template.sizes[FUTURE_DIM] + 1)
        if FUTURE_DIM in template.indexes:
            dates = np.stack([r.truth.indexes[FUTURE_DIM].to_numpy() for r in reference])
            coords[Stacking.TIME_FUTURE] = ((Stacking.WINDOW, Stacking.STEP), dates)
    return coords | {
        Stacking.WINDOW: np.arange(len(reference)),
        Stacking.MODEL: names,
        Stacking.T1: (Stacking.WINDOW, [result.t1 for result in reference]),
        Stacking.T2: (Stacking.WINDOW, [result.t2 for result in reference]),
    }


def stacking_cells(results: Mapping[str, Sequence[BacktestResult]]) -> xr.Dataset:
    """Stack the results of several backtests into one labeled ``Dataset``.

    A cell is one value of the truth: one test window, one forecast step and
    one element of every other dim of the data. The models must have scored
    the same test blocks, and the blocks must not overlap, so that each cell
    counts once. The truth comes from the results and not from the data, so
    the draws and the truth of a cell are on the same scale when a backtest
    ran with a ``transform``. The training start ``t0`` is not compared: a
    rolling and an expanding backtest with the same test blocks stack. One
    backtest per candidate model gives the cells::

        results = {
            name: backtest(
                data,
                covariates,
                model_fn,
                min_train_window=104,
                test_window=13,
                min_test_window=13,
                stride=13,
                keep_predictions=True,
            )
            for name, model_fn in candidates.items()
        }
        cells = stacking_cells(results)
        cells["draws"].dims  # ("sample", "window", "step", "model")

    The next step is :func:`mixture_crps_terms` for the draws and
    :func:`stacking_weights` for the densities.

    Parameters
    ----------
    results : mapping of str to sequence of BacktestResult
        Model name to the list that :func:`~pymc_forecast.evaluate.backtest`
        returns for that model, run with ``keep_predictions=True`` and, for
        the densities, ``log_score=True``. The key order is the order of the
        ``model`` dim. To use a backtest whose test blocks overlap or whose
        last block is short, pass a slice of its list, such as
        ``results[name][::h]`` or ``results[name][:-1]``.

    Returns
    -------
    xarray.Dataset
        The cells:

        - ``truth``, on ``window`` and the dims of the truth of a window.
          ``time_future`` becomes ``step``, with integer coordinates from 1
          (see :data:`~pymc_forecast.data.STEP_DIM`), and the dates of each
          window stay as the coordinate ``time_future`` on ``(window,
          step)``. The other dims, such as ``series``, keep their names and
          labels.
        - ``draws``, on ``sample``, the dims of ``truth`` and ``model``. The
          sample dims of a prediction (``chain`` and ``draw``, or ``sample``)
          are flattened to ``sample``. The draws of all models have their
          joint dtype: integer draws of a count model next to a float model
          become float.
        - ``log_density`` and ``log_density_ess``, on the dims of ``truth``
          and ``model``, only when every result of every model kept its
          ``forecast_logp``. ``log_density`` is the log of the mean over the
          draws of the density of the truth, the elementwise
          :func:`~pymc_forecast.metrics.eval_log_score`.
          ``log_density_ess`` is the effective sample size of that mean: the
          number of draws that carry it, near the number of draws when every
          draw counts and near one when one draw dominates. When some models
          have no density, such as a ``forecast_fn`` closure, stack the other
          models in a second call for these two variables.

        The coordinate ``model`` holds the keys of ``results``, ``window``
        the positions ``0, 1, ...``, and ``t1`` and ``t2`` the test block of
        each window.

    Raises
    ------
    ValueError
        With the model and the window in the message: if ``results`` is empty
        or a model has no window; if the models did not score the same
        ``(t1, t2)`` test blocks; if the blocks have different lengths (run
        the backtest with ``min_test_window=test_window``) or overlap (run it
        with ``stride >= test_window``); if a result has no prediction (run
        the backtest with ``keep_predictions=True``); if the truth of a model
        is not the truth of the first model (for example after different
        ``transform`` functions); if a dim of the truth is named ``sample``,
        ``window``, ``step`` or ``model``; if the value dims of a prediction are not
        the dims of its truth; or if the shapes of the truth or the shapes or
        sample counts of the draws differ between windows or models.
    """
    windows = {name: list(rows) for name, rows in results.items()}
    _require_stackable_blocks(windows)
    _require_kept_predictions(windows)
    _require_same_truth(windows)
    reference = next(iter(windows.values()))
    truths = [result.truth for result in reference]
    _require_unreserved_dims(truths[0])
    _require_same_layout(truths)

    dims = (Stacking.WINDOW, *_cell_dims(truths[0]))
    data_vars = {
        Stacking.TRUTH: (dims, np.stack([truth.values for truth in truths])),
        Stacking.DRAWS: ((Stacking.SAMPLE, *dims, Stacking.MODEL), _stack_draws(windows)),
    }
    if all(r.forecast_logp is not None for rows in windows.values() for r in rows):
        log_density, ess = _stack_densities(windows)
        data_vars[Stacking.LOG_DENSITY] = ((*dims, Stacking.MODEL), log_density)
        data_vars[Stacking.LOG_DENSITY_ESS] = ((*dims, Stacking.MODEL), ess)
    return xr.Dataset(data_vars, coords=_cell_coords(list(windows), reference))
