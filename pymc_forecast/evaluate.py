"""Backtesting: score a forecasting model over moving train/test windows.

Each window is a pure refit: the model is fitted on the window's training
slice and forecasts the test slice, and metrics are computed on the sampled
predictions. A forecaster class (``forecaster_cls``) or a closure
(``forecast_fn``) does the fit and the forecast. Two windowing strategies are
supported — ``"expanding"`` (train from the start of history) and
``"rolling"`` (fixed training length) — with window bookkeeping ported from
numpyro_forecast / Pyro. Windows are positional (integer) slices along
``"time"``: results carry integer split points and the predictions keep their
real time coords. With ``by``, each window's scores are kept by named dims;
scores by ``time_future`` come back on a ``step`` dim, which
:data:`~pymc_forecast.data.STEP_DIM` defines. With ``log_score=True``, each
window also gets a log score from the model's own density at the window's
truth. With ``keep_predictions=True``, each result keeps its prediction and
the truth it was scored against, so probability integral transform (PIT)
values can be computed for every window and pooled.
"""

import inspect
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from time import perf_counter
from typing import Any, Literal

import numpy as np
import xarray as xr

from pymc_forecast.data import (
    FUTURE_DIM,
    STEP_DIM,
    TIME_DIM,
    as_dataarray,
    as_time_index,
    null_covariates,
    validate_alignment,
)
from pymc_forecast.exceptions import AlignmentError, BacktestWindowError
from pymc_forecast.forecaster import Forecaster
from pymc_forecast.metrics import (
    _SAMPLE_DIMS,
    DEFAULT_METRICS,
    Metric,
    _check_by,
    _dim_names,
    eval_log_score,
    evaluate_forecast,
)
from pymc_forecast.model import FORECAST_VAR, OBS_VAR
from pymc_forecast.prediction import FORECAST_LOGP_VAR

__all__ = ["BacktestResult", "WindowType", "backtest", "results_to_dataframe"]

WindowType = Literal["expanding", "rolling"]
"""Allowed ``window_type`` values of :func:`backtest`, ``"expanding"`` or ``"rolling"``."""

# Metric name of the log score that ``backtest(log_score=True)`` adds to each window.
_LOG_SCORE = "log_score"


@dataclass(frozen=True)
class BacktestResult:
    """Per-window result of a :func:`backtest` run.

    Each parameter is available as an attribute of the same name.

    Parameters
    ----------
    t0 : int
        Inclusive start of the training slice (positional index into the
        data's ``"time"`` dim); ``0`` for expanding windows.
    t1 : int
        Train/test split: exclusive end of training and inclusive start of
        the test slice.
    t2 : int
        Exclusive end of the test slice.
    num_samples : int
        Forecast samples per window: the requested ``num_samples`` with
        ``forecaster_cls``; with ``forecast_fn``, the number of draws it
        returned (the product of the sizes of its sample dims), which may
        differ from the request.
    train_walltime : float
        Wall-clock seconds to construct (build and fit) the forecaster;
        ``nan`` with ``forecast_fn``, whose fit is timed in ``test_walltime``.
    test_walltime : float
        Wall-clock seconds for the forecast call: ``forecaster.forecast``, or
        the whole ``forecast_fn`` call, fit included.
    metrics : dict
        Metric name → value on the test window: a ``float``, or with ``by`` an
        ``xarray.DataArray`` over the ``by`` dims, with ``time_future``
        replaced by ``step`` (see :data:`~pymc_forecast.data.STEP_DIM`). With
        ``log_score=True``, ``"log_score"`` follows the other metrics (see
        :func:`~pymc_forecast.metrics.eval_log_score`; higher is better).
    train_metrics : dict, optional
        Metric name → in-sample value; empty unless ``eval_train=True``.
        Defaults to an empty dict. A ``float``, or with ``by`` an
        ``xarray.DataArray`` over the ``by`` dims other than ``time_future``;
        a ``float`` when ``by`` names only ``time_future``.
    prediction : xarray.DataArray, optional
        Forecast samples for the window, after ``transform`` if one was given
        (``None`` unless ``keep_predictions=True``). With a ``transform`` its
        dims are the ones ``transform`` returns.
    forecast_logp : xarray.DataArray, optional
        Log density of the window's truth under the model for each draw, the
        ``"forecast_logp"`` variable of the forecast, with the dims of
        ``prediction`` and ``time_future`` with its dates (``None`` unless both
        ``keep_predictions=True`` and ``log_score=True``).
        :func:`~pymc_forecast.metrics.eval_log_score` on it reproduces the
        window's ``"log_score"``, and with another ``by`` rescores the window
        without a refit.
    truth : xarray.DataArray, optional
        The truth the window's ``prediction`` was scored against (``None``
        unless ``keep_predictions=True``): the test rows of ``data`` renamed to
        ``time_future``, with its dates, or with a ``transform`` the truth that
        ``transform`` returns. It is aligned with ``prediction`` by
        coordinates, so :func:`~pymc_forecast.metrics.pit` on the two gives
        the window's probability integral transform (PIT) values, which can be
        pooled over the windows.
    """

    t0: int
    t1: int
    t2: int
    num_samples: int
    train_walltime: float
    test_walltime: float
    metrics: dict[str, float | xr.DataArray]
    train_metrics: dict[str, float | xr.DataArray] = field(default_factory=dict)
    prediction: xr.DataArray | None = None
    forecast_logp: xr.DataArray | None = None
    truth: xr.DataArray | None = None


def _resolve_window_type(window_type: WindowType | None, train_window: int | None) -> WindowType:
    if window_type is None:
        return "expanding" if train_window is None else "rolling"
    if window_type == "expanding" and train_window is not None:
        msg = "window_type='expanding' and train_window are mutually exclusive"
        raise BacktestWindowError(msg)
    if window_type == "rolling" and train_window is None:
        msg = "window_type='rolling' requires train_window"
        raise BacktestWindowError(msg)
    if window_type not in ("expanding", "rolling"):
        msg = f"unknown window_type {window_type!r}"
        raise BacktestWindowError(msg)
    return window_type


def _windows(
    duration: int,
    *,
    window_type: WindowType,
    train_window: int | None,
    min_train_window: int,
    test_window: int | None,
    min_test_window: int,
    stride: int,
) -> Iterator[tuple[int, int, int]]:
    """Yield ``(t0, t1, t2)`` split points (bookkeeping ported from Pyro)."""
    for name, value in {
        "train_window": train_window,
        "min_train_window": min_train_window,
        "test_window": test_window,
        "min_test_window": min_test_window,
        "stride": stride,
    }.items():
        if value is None and name in ("train_window", "test_window"):
            continue
        if isinstance(value, bool) or not isinstance(value, Integral):
            msg = f"{name} must be an integer, got {value!r}"
            raise BacktestWindowError(msg)
    if min_train_window < 1:
        msg = f"min_train_window must be >= 1, got {min_train_window}"
        raise BacktestWindowError(msg)
    if min_test_window < 1:
        msg = f"min_test_window must be >= 1, got {min_test_window}"
        raise BacktestWindowError(msg)
    if test_window is not None and test_window < min_test_window:
        msg = f"test_window ({test_window}) must be >= min_test_window ({min_test_window})"
        raise BacktestWindowError(msg)
    if stride < 1:
        msg = f"stride must be >= 1, got {stride}"
        raise BacktestWindowError(msg)
    if train_window is not None and train_window < min_train_window:
        msg = f"train_window ({train_window}) must be >= min_train_window ({min_train_window})"
        raise BacktestWindowError(msg)
    first_t1 = min_train_window if train_window is None else train_window
    if first_t1 > duration - min_test_window:
        msg = (
            f"no valid windows: need at least {first_t1} training and "
            f"{min_test_window} test steps but the series has {duration}"
        )
        raise BacktestWindowError(msg)
    for t1 in range(first_t1, duration - min_test_window + 1, stride):
        t0 = 0 if window_type == "expanding" else t1 - train_window
        t2 = duration if test_window is None else min(duration, t1 + test_window)
        yield t0, t1, t2


def _window_seeds(random_seed, num_windows: int) -> list[np.random.SeedSequence]:
    """One child ``SeedSequence`` per window.

    A ``Generator`` or a ``SeedSequence`` spawns the children itself, which
    advances its spawn counter; any other seed goes through
    ``SeedSequence(random_seed)``.
    """
    if isinstance(random_seed, np.random.Generator):
        return [child.bit_generator.seed_seq for child in random_seed.spawn(num_windows)]
    if isinstance(random_seed, np.random.SeedSequence):
        return random_seed.spawn(num_windows)
    return np.random.SeedSequence(random_seed).spawn(num_windows)


def _reject_combination(argument: str, conflicts: Mapping[str, bool], reason: str) -> None:
    """Raise ``ValueError`` naming every key of ``conflicts`` whose value is
    ``True``: an argument that cannot be combined with ``argument``, for
    ``reason``."""
    excluded = [name for name, conflicting in conflicts.items() if conflicting]
    if excluded:
        msg = f"{argument} cannot be combined with {', '.join(excluded)}: {reason}"
        raise ValueError(msg)


def _check_drivers(
    data,
    *,
    forecaster_cls,
    forecaster_options,
    forecast_fn,
    in_sample_fn,
    var_name: str,
    transform,
    eval_train: bool,
) -> None:
    """Reject argument combinations that ``backtest`` cannot run, before any fit."""
    if forecast_fn is None:
        if in_sample_fn is not None:
            msg = (
                "in_sample_fn requires forecast_fn; forecaster_cls draws the in-sample "
                "predictive with its predict_in_sample method"
            )
            raise ValueError(msg)
        if isinstance(data, xr.Dataset):
            msg = "Dataset data requires forecast_fn: the forecaster classes take one DataArray"
            raise TypeError(msg)
    else:
        _reject_combination(
            "forecast_fn",
            {
                "forecaster_cls": forecaster_cls is not None,
                "forecaster_options": forecaster_options is not None,
                "var_name": var_name != FORECAST_VAR,
            },
            "the closure fits each window and returns the draws that are scored",
        )
        if eval_train and in_sample_fn is None:
            msg = "eval_train=True with forecast_fn requires in_sample_fn"
            raise ValueError(msg)
        if in_sample_fn is not None and not eval_train:
            msg = "in_sample_fn is only called with eval_train=True; set it or drop in_sample_fn"
            raise ValueError(msg)
    if eval_train and var_name != FORECAST_VAR:
        msg = (
            f"var_name={var_name!r} cannot be combined with eval_train=True: the "
            f"in-sample score is of {OBS_VAR!r}, which is not the in-sample "
            f"counterpart of {var_name!r}"
        )
        raise ValueError(msg)
    if isinstance(data, xr.Dataset) and transform is None:
        msg = (
            "Dataset data requires transform, which returns the truth of the target as a DataArray"
        )
        raise ValueError(msg)


def _accepts_keyword(method, keyword: str) -> bool:
    """Whether ``method`` takes the keyword ``keyword``; ``True`` when it cannot be read."""
    try:
        parameters = inspect.signature(method).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(
        param.kind is param.VAR_KEYWORD
        or (
            param.name == keyword
            and param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
        )
        for param in parameters
    )


def _method_without_keyword(
    forecaster_cls, keyword: str, method_names: Sequence[str]
) -> str | None:
    """The first method of ``method_names`` on ``forecaster_cls`` that takes no
    ``keyword``, as ``"Class.method"``; ``None`` when every one takes it.

    Reads the methods on the class. A factory without them (a function, a
    ``functools.partial``) is not checked; the first call decides.
    """
    owner = getattr(forecaster_cls, "__name__", type(forecaster_cls).__name__)
    for method_name in method_names:
        method = getattr(forecaster_cls, method_name, None)
        if method is not None and not _accepts_keyword(method, keyword):
            return f"{owner}.{method_name}"
    return None


def _check_batch_size(forecaster_cls, *, eval_train: bool) -> None:
    """Reject a ``forecaster_cls`` whose methods take no ``batch_size``, before any fit."""
    method_names = ("forecast", "predict_in_sample") if eval_train else ("forecast",)
    method = _method_without_keyword(forecaster_cls, "batch_size", method_names)
    if method is not None:
        msg = f"{method} does not accept batch_size; pass batch_size=None"
        raise TypeError(msg)


def _check_log_score(*, forecaster_cls, forecast_fn, transform, var_name: str) -> None:
    """Reject the arguments ``log_score=True`` cannot work with, before any fit.

    The log score is the density of the truth under the forecaster's own model:
    a closure returns draws without a density, a ``transform`` changes the
    draws but not the density, the density is of ``"forecast"`` alone, and
    the truth reaches the model through the ``truth`` parameter of the
    forecaster's ``forecast`` method. ``forecaster_cls=None`` is
    :class:`~pymc_forecast.forecaster.Forecaster`, which takes ``truth``.
    """
    _reject_combination(
        "log_score=True",
        {
            "forecast_fn": forecast_fn is not None,
            "transform": transform is not None,
            f"var_name={var_name!r}": var_name != FORECAST_VAR,
        },
        f"the log score is the density of the untransformed truth under {FORECAST_VAR!r}, "
        "returned by the forecast method of forecaster_cls",
    )
    method = _method_without_keyword(forecaster_cls, "truth", ("forecast",))
    if method is not None:
        msg = (
            f"log_score=True passes each window's truth to forecast, but {method} does not "
            "accept truth; pass log_score=False"
        )
        raise TypeError(msg)


def _check_closure_covariates(data_obj, cov_da: xr.DataArray) -> None:
    """Run the alignment checks of the forecasters once, for the closure path.

    The forecasters check the ``time`` labels and the shared non-time dims of
    every window; a closure gets no such check. A ``Dataset`` is checked through
    one data variable per dims tuple, each carrying the dataset coords of its
    own dims.
    """
    if isinstance(data_obj, xr.DataArray):
        validate_alignment(data_obj, cov_da)
        return
    by_dims = {var.dims: name for name, var in data_obj.data_vars.items()}
    for name in by_dims.values():
        try:
            validate_alignment(data_obj[name], cov_da)
        except AlignmentError as err:
            msg = f"Dataset data variable {name!r}: {err}"
            raise AlignmentError(msg) from err


def _as_backtest_data(data) -> xr.DataArray | xr.Dataset:
    """Normalize ``data`` with ``as_dataarray``, or check a ``Dataset`` of tables."""
    if not isinstance(data, xr.Dataset):
        return as_dataarray(data, role="data")
    if TIME_DIM not in data.dims:
        msg = f"Dataset data must have a '{TIME_DIM}' dim, got dims {tuple(data.dims)}"
        raise AlignmentError(msg)
    untimed = [name for name, var in data.data_vars.items() if TIME_DIM not in var.dims]
    if untimed:
        msg = (
            f"Dataset data variables without a '{TIME_DIM}' dim would reach the model "
            f"whole, past the forecast origin: {untimed}"
        )
        raise AlignmentError(msg)
    if TIME_DIM not in data.coords:
        data = data.assign_coords({TIME_DIM: np.arange(data.sizes[TIME_DIM])})
    return data


def _num_draws(draws, source: str) -> int:
    """Check the draws a closure returned and count them over their sample dims."""
    if not isinstance(draws, xr.DataArray):
        msg = f"{source} must return an xarray.DataArray of draws, got {type(draws).__name__}"
        raise TypeError(msg)
    sample_dims = [dim for dim in draws.dims if dim in _SAMPLE_DIMS]
    if not sample_dims:
        msg = (
            f"{source} must return draws with sample dims, 'chain' and 'draw' or a "
            f"'sample' dim stacked as by arviz.extract; got dims {draws.dims}"
        )
        raise ValueError(msg)
    return math.prod(draws.sizes[dim] for dim in sample_dims)


def _predictions_var(
    tree, var_name: str, source: str, described_as: str | None = None
) -> xr.DataArray:
    """``tree["predictions"][var_name]``, naming what is there when it is missing.

    ``described_as`` is how the message names the missing variable,
    ``var_name=...`` by default.
    """
    try:
        group = tree["predictions"]
    except KeyError as err:
        msg = f"{source} returned no 'predictions' group"
        raise KeyError(msg) from err
    try:
        return group[var_name]
    except KeyError as err:
        variables = getattr(group, "data_vars", group if isinstance(group, Mapping) else ())
        names = sorted(str(name) for name in variables)
        if described_as is None:
            described_as = f"var_name={var_name!r}"
        msg = f"{described_as} is not in the 'predictions' group of {source}, which has {names}"
        raise KeyError(msg) from err


@dataclass(frozen=True)
class _WindowForecast:
    """One window's forecast draws and timings, and its in-sample sampler.

    ``forecast_logp`` is the log density of the window's truth for each draw,
    or ``None`` when no truth was passed to the forecast.
    """

    pred: xr.DataArray
    num_samples: int
    train_walltime: float
    test_walltime: float
    in_sample: Callable[[], xr.DataArray]
    forecast_logp: xr.DataArray | None = None


def _forecaster_window(
    forecaster_cls,
    model_fn,
    train_data,
    window_cov,
    seed_seq: np.random.SeedSequence,
    *,
    options: Mapping[str, Any],
    num_samples: int,
    var_name: str,
    batch_size: int | None,
    truth: xr.DataArray | None = None,
) -> _WindowForecast:
    fit_seed, forecast_seed = (int(s) for s in seed_seq.generate_state(2))
    # Adapters written before ``batch_size`` existed take no such keyword, and
    # adapters written before ``truth`` existed take no ``truth``.
    predict_kwargs = {} if batch_size is None else {"batch_size": batch_size}
    forecast_kwargs = predict_kwargs if truth is None else {**predict_kwargs, "truth": truth}
    start = perf_counter()
    forecaster = forecaster_cls(model_fn, train_data, window_cov, random_seed=fit_seed, **options)
    train_walltime = perf_counter() - start
    start = perf_counter()
    tree = forecaster.forecast(
        window_cov, num_samples=num_samples, random_seed=forecast_seed, **forecast_kwargs
    )
    test_walltime = perf_counter() - start

    def in_sample() -> xr.DataArray:
        ppc = forecaster.predict_in_sample(
            num_samples=num_samples, random_seed=forecast_seed, **predict_kwargs
        )
        return ppc["posterior_predictive"][OBS_VAR]

    source = f"{type(forecaster).__name__}.forecast"
    pred = _predictions_var(tree, var_name, source)
    forecast_logp = None
    if truth is not None:
        described_as = f"{FORECAST_LOGP_VAR!r}, which log_score=True scores,"
        forecast_logp = _predictions_var(tree, FORECAST_LOGP_VAR, source, described_as)
    return _WindowForecast(
        pred, num_samples, train_walltime, test_walltime, in_sample, forecast_logp
    )


def _closure_window(
    forecast_fn,
    in_sample_fn,
    model_fn,
    train_data,
    window_cov,
    seed_seq: np.random.SeedSequence,
    *,
    num_samples: int,
    batch_size: int | None,
) -> _WindowForecast:
    # Separate streams, so that turning on eval_train leaves the forecasts as they are.
    forecast_seq, in_sample_seq = seed_seq.spawn(2)
    train_cov = window_cov.isel({TIME_DIM: slice(0, train_data.sizes[TIME_DIM])})
    start = perf_counter()
    pred = forecast_fn(
        np.random.default_rng(forecast_seq),
        model_fn,
        train_data,
        train_cov,
        window_cov,
        num_samples,
        batch_size=batch_size,
    )
    test_walltime = perf_counter() - start
    drawn = _num_draws(pred, "forecast_fn")

    def in_sample() -> xr.DataArray:
        train_pred = in_sample_fn(
            np.random.default_rng(in_sample_seq),
            model_fn,
            train_data,
            train_cov,
            num_samples,
            batch_size=batch_size,
        )
        _num_draws(train_pred, "in_sample_fn")
        return train_pred

    return _WindowForecast(pred, drawn, math.nan, test_walltime, in_sample)


def _window_scores(
    pred,
    truth,
    metrics: Mapping[str, Metric],
    by: str | Sequence[str] | None,
    forecast_logp: xr.DataArray | None = None,
) -> dict[str, float | xr.DataArray]:
    """Score one window, with each score by ``by`` on ``step`` instead of ``time_future``.

    The metrics see ``time_future`` with its dates; only the result is renamed
    (``STEP_DIM`` in ``pymc_forecast.data`` defines a step). Given
    ``forecast_logp``, the scores gain ``log_score`` after the metrics, by the
    same ``by``.
    """
    scores = evaluate_forecast(pred, truth, metrics=metrics, by=by)
    if forecast_logp is not None:
        scores[_LOG_SCORE] = eval_log_score(forecast_logp, by=by)
    if by is None:
        return scores
    if FUTURE_DIM in scores.dims:
        steps = np.arange(1, scores.sizes[FUTURE_DIM] + 1)
        scores = scores.rename({FUTURE_DIM: STEP_DIM}).assign_coords({STEP_DIM: steps})
    return {name: scores[name] for name in scores.data_vars}


def _by_without_time_future(by: str | Sequence[str] | None) -> tuple[str, ...] | None:
    """``by`` without ``time_future``, which in-sample draws lack; ``None`` when nothing remains."""
    if by is None:
        return None
    return tuple(name for name in _dim_names(by) if name != FUTURE_DIM) or None


def backtest(
    data,
    covariates,
    model_fn,
    *,
    forecaster_cls: type | None = None,
    forecast_fn: Callable[..., xr.DataArray] | None = None,
    in_sample_fn: Callable[..., xr.DataArray] | None = None,
    var_name: str = FORECAST_VAR,
    metrics: Mapping[str, Metric] | None = None,
    per_window_metrics: Callable[[int, int, int], Mapping[str, Metric]] | None = None,
    transform: Callable | None = None,
    window_type: WindowType | None = None,
    train_window: int | None = None,
    min_train_window: int = 1,
    test_window: int | None = None,
    min_test_window: int = 1,
    stride: int = 1,
    num_samples: int = 100,
    batch_size: int | None = None,
    forecaster_options: Mapping[str, Any]
    | Callable[[int, int, int], Mapping[str, Any]]
    | None = None,
    eval_train: bool = False,
    keep_predictions: bool = False,
    random_seed=None,
    by: str | Sequence[str] | None = None,
    log_score: bool = False,
) -> list[BacktestResult]:
    """Backtest a forecasting model on moving ``(train, test)`` windows.

    Each window is fitted and forecast in one of two ways: by a forecaster
    class (``forecaster_cls``, default
    :class:`~pymc_forecast.forecaster.Forecaster`) or by a closure
    (``forecast_fn``) that fits the window and returns the forecast draws
    itself. The closure suits models outside the forecaster classes, several
    observed tables (``data`` as a ``Dataset``), and targets other than the
    observed series.

    **Forecaster protocol.** ``backtest`` uses ``forecaster_cls`` through the
    calls below and nothing else, so any class that has them works:

    - ``forecaster_cls(model_fn, train_data, window_covariates,
      random_seed=fit_seed, **options)`` fits the window. ``train_data`` is
      rows ``t0:t1`` of ``data``, ``window_covariates`` the covariate rows
      ``t0:t2`` (training plus test span; zero-width covariates when
      ``covariates`` is ``None``) and ``fit_seed`` an ``int``.
    - ``.forecast(window_covariates, num_samples=num_samples,
      random_seed=forecast_seed)``, where ``forecast_seed`` is an ``int``.
      ``backtest`` scores ``result["predictions"][var_name]``. With
      ``log_score=True`` the call also gets ``truth=truth``, the test rows of
      ``data`` renamed to ``time_future``, and ``backtest`` reduces
      ``result["predictions"]["forecast_logp"]`` to the log score.
    - ``.predict_in_sample(num_samples=num_samples,
      random_seed=forecast_seed)``, only with ``eval_train=True``.
      ``backtest`` scores ``result["posterior_predictive"]["obs"]`` against
      ``train_data``.

    When ``batch_size`` is not ``None``, both methods also get
    ``batch_size=batch_size``. A class whose ``forecast`` (or, with
    ``eval_train``, ``predict_in_sample``) has neither a ``batch_size``
    parameter nor ``**kwargs``, such as
    :class:`~pymc_forecast.statespace.StatespaceForecaster`, is then rejected
    before the first fit with a ``TypeError``. With ``log_score=True``, a
    class whose ``forecast`` has neither a ``truth`` parameter nor
    ``**kwargs`` is rejected before the first fit with a ``TypeError`` too.
    The checks read the methods of the class; a factory function or a
    ``functools.partial`` is not checked.

    **Log score.** With ``log_score=True``, each window passes its truth to
    ``forecast``, which records ``"forecast_logp"``, the log density of the
    truth under the model for each draw (see
    :func:`~pymc_forecast.prediction.forecast`).
    :func:`~pymc_forecast.metrics.eval_log_score` reduces it to the window's
    ``"log_score"``, in nats per element, not negated: higher is better. It
    follows ``by`` like the other metrics, ``step`` included. It needs the
    model's density, so it works only with ``forecaster_cls``, without
    ``transform`` and with ``var_name="forecast"``; a forecast closure or the
    state-space forecaster cannot give it. There is no in-sample log score.

    **Closure protocol.** ``forecast_fn`` and ``in_sample_fn`` get positional
    arguments and a keyword ``batch_size``::

        forecast_fn(rng, model_fn, train_data, train_covariates,
                    full_covariates, num_samples, /, *, batch_size=None)
        in_sample_fn(rng, model_fn, train_data, train_covariates,
                     num_samples, /, *, batch_size=None)

    ``rng`` is a ``numpy.random.Generator``, a separate stream per window and
    per closure. ``model_fn`` is passed through as given. ``train_covariates``
    are the covariate rows ``t0:t1`` and ``full_covariates`` the rows
    ``t0:t2``. ``forecast_fn`` returns the forecast draws of the test rows and
    ``in_sample_fn`` the draws of the training rows, each an
    ``xarray.DataArray`` with the sample dims ``chain`` and ``draw``, or a
    ``sample`` dim stacked as by ``arviz.extract``: any of the sample dims the
    metrics accept. Without a ``transform`` the other dims must align with the
    truth (``time_future`` or ``time``, and the data dims); with one, any dims
    are allowed. The closure may return another number of draws than
    ``num_samples``; the result records what it returned.

    Each closure call must fit its own window: the functional
    :func:`~pymc_forecast.prediction.forecast` rejects a posterior fitted on
    another window. A closure that builds and fits the model also owns any
    reuse of a compiled model across windows. With ``eval_train``, each window
    calls both closures with two generators, so the model is fitted twice per
    window (as in numpyro_forecast): the test and in-sample scores come from
    two posteriors, and an MCMC closure pays for two fits. To fit once, the
    two closures can share a cache of fits keyed on the training ``time``
    coords. A ``forecast_fn`` on the functional API::

        def forecast_fn(rng, model_fn, train_data, train_covariates,
                        full_covariates, num_samples, /, *, batch_size=None):
            fit = fit_vi(model_fn, train_data, train_covariates,
                         random_seed=int(rng.integers(2**31)))
            posterior = draw_posterior(fit, num_samples, rng)
            tree = forecast(model_fn, posterior, train_data, full_covariates,
                            var_names=["forecast"], batch_size=batch_size,
                            random_seed=rng)
            return tree["predictions"]["forecast"]

    Parameters
    ----------
    data : xarray.DataArray, xarray.Dataset, pandas.Series, pandas.DataFrame or array_like
        The full series, normalized with
        :func:`~pymc_forecast.data.as_dataarray` (``"time"`` first; 2-D input
        gets a ``"series"`` dim). An ``xarray.Dataset`` holds several observed
        tables, cut at each window like an array, with the dims and dtype of
        each table kept. It requires ``forecast_fn`` and ``transform``, and
        every data variable must have a ``"time"`` dim so that no table
        reaches the closure past the forecast origin. A ``Dataset`` without
        ``"time"`` coords gets an integer range.
    covariates : xarray.DataArray, pandas.Series, pandas.DataFrame or array_like or None
        Covariates over the same span as ``data`` (normalized with
        ``as_dataarray``; 2-D input gets a ``"covariate"`` dim), sliced by
        position alongside ``data``. ``None`` for models without covariates.
        With ``forecast_fn``, the covariate ``"time"`` coords must start with
        the ones of ``data``, as the forecasters require.
    model_fn : callable, pymc_forecast.model.ForecastingModel or None
        The model body or :class:`~pymc_forecast.model.ForecastingModel`,
        passed to ``forecaster_cls`` or to the closures. May be ``None`` with
        ``forecast_fn``.
    forecaster_cls : type, optional
        Forecaster class constructed per window (see the forecaster protocol
        above). ``None`` means :class:`~pymc_forecast.forecaster.Forecaster`
        when ``forecast_fn`` is not given. Cannot be combined with
        ``forecast_fn``.
    forecast_fn : callable, optional
        Closure that fits each window and returns its forecast draws (see the
        closure protocol above).
    in_sample_fn : callable, optional
        Closure that fits each window and returns its in-sample draws (see
        the closure protocol above). It requires ``forecast_fn`` and
        ``eval_train=True``, and ``eval_train`` with ``forecast_fn`` requires
        it.
    var_name : str, default "forecast"
        Variable of the ``predictions`` group of ``forecaster_cls.forecast``
        that is scored and kept, e.g. ``"mu_future"``. The built-in
        forecasters record ``"forecast"``, every free ``*_future`` variable,
        ``"mu_future"`` and, when the model supplies it,
        ``"expected_observation_future"``; a ``pm.Deterministic`` is not
        recorded. Another name than ``"forecast"`` cannot be combined with
        ``forecast_fn``, which returns its target directly, or with
        ``eval_train``, whose in-sample score is of ``"obs"``.
    metrics : mapping, optional
        Metric name → function; defaults to
        :data:`~pymc_forecast.metrics.DEFAULT_METRICS`. Bind metric parameters
        with ``functools.partial``.
    per_window_metrics : callable, optional
        Optional ``(t0, t1, t2) -> Mapping`` producing extra metrics per
        window (e.g. a MASE scaled by that window's training slice via
        :func:`~pymc_forecast.metrics.make_mase`); entries override
        same-named ``metrics``.
    transform : callable, optional
        Optional ``(pred, truth) -> (pred, truth)`` applied before metrics
        (both labeled: ``pred`` has ``chain``/``draw`` sample dims, ``truth``
        is the test rows of ``data`` renamed to ``time_future`` so names
        align). With ``eval_train``, it is also applied to the in-sample
        samples and the training slice, which both use the ``"time"`` dim.
        Required for ``Dataset`` data: ``truth`` is then a ``Dataset``, and
        ``transform`` returns the truth of the target as a ``DataArray``.
    window_type : {"expanding", "rolling"}, optional
        ``"expanding"`` trains from the start of the series; ``"rolling"``
        uses a fixed ``train_window``. ``None`` infers ``"rolling"`` when
        ``train_window`` is set and ``"expanding"`` otherwise.
    train_window : int, optional
        Fixed training length for rolling windows; required for
        ``"rolling"`` and not allowed with ``"expanding"``.
    min_train_window : int, default 1
        Minimum training length; the first split for expanding windows.
    test_window : int, optional
        Maximum test length; ``None`` tests to the end of the series.
    min_test_window : int, default 1
        Minimum test length; splits stop once fewer than this many test steps
        would remain, so every window has at least ``min_test_window`` test
        steps.
    stride : int, default 1
        Step between successive splits.
    num_samples : int, default 100
        Forecast samples requested per window (also used for in-sample
        predictions).
    batch_size : int, optional
        Maximum posterior draws per predictive pass, passed to the closures,
        and to the ``forecast`` and ``predict_in_sample`` methods of
        ``forecaster_cls`` when not ``None``.
    forecaster_options : mapping or callable, optional
        Extra constructor kwargs for ``forecaster_cls`` — a mapping, or a
        callable ``(t0, t1, t2) -> mapping`` for per-window options. Cannot be
        combined with ``forecast_fn``.
    eval_train : bool, default False
        Also score the in-sample posterior predictive of each window.
    keep_predictions : bool, default False
        Keep each window's (transformed) forecast samples on the result, on
        ``time_future`` with its dates, also with ``by``, and the truth they
        were scored against as ``truth``, after ``transform`` and aligned with
        the prediction by coordinates, so that
        :func:`~pymc_forecast.metrics.pit` can be computed for every window.
        With ``log_score=True``, also keep each window's ``forecast_logp``.
    random_seed : int, sequence of int, SeedSequence, Generator or None, optional
        Base seed. Each window gets a child ``numpy.random.SeedSequence``,
        spawned from ``SeedSequence(random_seed)``, or by the ``spawn`` method
        of a ``SeedSequence`` or ``Generator``. ``forecaster_cls`` gets two
        ``int`` seeds per window (fit and forecast) from the child. The
        closures get one ``Generator`` each, from two children of the
        window's ``SeedSequence``, so ``eval_train`` does not change the
        forecasts. ``spawn`` advances the spawn counter of the object: two
        calls with the same ``Generator`` or ``SeedSequence`` give different
        results. Numbers drawn from a ``Generator`` do not change its
        children, so only its seed and its spawn counter matter: for the same
        integer seed, a fresh ``default_rng(seed)`` or ``SeedSequence(seed)``
        gives the same results as ``seed``.
    by : str or sequence of str, optional
        Value dims of the (transformed) prediction to keep in each window's
        scores, as in :func:`~pymc_forecast.metrics.evaluate_forecast`, such
        as ``"time_future"``, ``"series"`` or ``["time_future", "series"]``.
        ``None`` (the default) gives one ``float`` per metric. Without a
        ``transform``, ``by`` is checked against the dims of ``data``, with
        ``time_future`` in place of ``time``, before any fit. With one, each
        window applies ``transform`` and checks ``by`` against the dims of the
        prediction it returns. Each window scores on ``time_future`` with its
        dates, and then renames the scores' ``time_future`` dim to ``step``,
        with integer coordinates from 1 (see
        :data:`~pymc_forecast.data.STEP_DIM`). A metric of your own therefore
        receives ``time_future`` with real dates, never ``step``. Nothing is
        renamed unless ``by`` names ``time_future``. A shorter final window
        has fewer steps. In-sample scores
        (``eval_train=True``) use ``by`` without ``time_future``, and are
        ``float`` when nothing remains.
    log_score : bool, default False
        Pass each window's truth to ``forecaster_cls.forecast`` as ``truth``
        and add ``"log_score"`` to the window's ``metrics``, after the other
        metrics and by the same ``by`` (see the log score section above).
        With ``keep_predictions=True`` each result also keeps its
        ``forecast_logp``. Neither ``metrics`` nor the metrics that
        ``per_window_metrics`` returns may name a metric ``"log_score"``.
        ``False`` (the default) passes no ``truth`` and changes nothing.

    Returns
    -------
    list of BacktestResult
        One result per window, in time order.

    Raises
    ------
    pymc_forecast.exceptions.BacktestWindowError
        If ``window_type`` is unknown or conflicts with ``train_window``, a
        window parameter is not an integer (or is a bool), a minimum is below
        1, ``test_window < min_test_window``, ``stride < 1``,
        ``train_window < min_train_window``, or the series is too short for
        any window.
    pymc_forecast.exceptions.AlignmentError
        If ``data`` or ``covariates`` cannot be normalized, or a ``Dataset``
        data variable has no ``"time"`` dim. With ``forecast_fn``, before any
        fit, if the covariates fail the checks the forecasters run per window
        (:func:`~pymc_forecast.data.validate_alignment`): ``"time"`` coords
        that do not start with the ones of ``data``, or a shared non-time dim
        with another size or other labels. Errors raised by
        ``forecaster_cls`` or the closures (fitting/forecasting) and by the
        metrics propagate.
    ValueError
        Before any fit, if ``forecast_fn`` is combined with
        ``forecaster_cls``, ``forecaster_options`` or a ``var_name`` other
        than ``"forecast"``; ``in_sample_fn`` is given without
        ``forecast_fn`` or without ``eval_train``; ``eval_train`` is set with
        ``forecast_fn`` and no ``in_sample_fn``, or with a ``var_name`` other
        than ``"forecast"``; ``data`` is a ``Dataset`` and ``transform`` is
        not given; without a ``transform``, ``by`` is empty, names a dim
        twice, or names a sample dim or anything else that is not a dim of
        ``data`` (with ``time_future`` in place of ``time``), such as
        ``"step"``; or ``log_score=True`` is combined with ``forecast_fn``,
        ``transform`` or a ``var_name`` other than ``"forecast"``. Before the
        fit of a window, with ``log_score=True``, if
        ``metrics`` or the metrics ``per_window_metrics`` returns for that
        window name a metric ``"log_score"``. After a closure call, if its
        draws have no sample dim. With a ``transform``, the same checks of
        ``by`` against the dims of the transformed prediction, when the first
        window is scored. With ``log_score=True``, the errors of
        :func:`~pymc_forecast.prediction.forecast` for a truth or a model the
        log score cannot handle propagate (a model it cannot handle raises
        :class:`~pymc_forecast.exceptions.HorizonError`, a ``ValueError``).
    TypeError
        Before any fit, if ``data`` is a ``Dataset`` and ``forecast_fn`` is
        not given, ``batch_size`` is set and a method of ``forecaster_cls``
        does not accept it, or ``log_score=True`` and the ``forecast`` method
        of ``forecaster_cls`` does not accept ``truth``. After a closure
        call, if it returned something other than an ``xarray.DataArray``.
    KeyError
        After the first forecast, if the result of ``forecaster_cls.forecast``
        has no ``predictions`` group, no ``var_name`` variable in it, or,
        with ``log_score=True``, no ``"forecast_logp"`` variable.

    Warns
    -----
    UserWarning
        From the VI convergence check of the default ``forecaster_cls``.

    Warnings
    --------
    The log score has the caveats listed in the docstring of
    :func:`~pymc_forecast.metrics.eval_log_score`.
    """
    _check_drivers(
        data,
        forecaster_cls=forecaster_cls,
        forecaster_options=forecaster_options,
        forecast_fn=forecast_fn,
        in_sample_fn=in_sample_fn,
        var_name=var_name,
        transform=transform,
        eval_train=eval_train,
    )
    if log_score:
        _check_log_score(
            forecaster_cls=forecaster_cls,
            forecast_fn=forecast_fn,
            transform=transform,
            var_name=var_name,
        )
    data_obj = _as_backtest_data(data)
    if by is not None and transform is None:
        # Without a transform the scored prediction, whatever var_name names, has the
        # value dims of the data (the metrics reject anything else), so the data is
        # enough to check by against before any fit. Dataset data always has a
        # transform (checked above).
        _check_by(data_obj.rename({TIME_DIM: FUTURE_DIM}), by)
    if covariates is None:
        cov_da = null_covariates(as_time_index(data_obj))
    else:
        cov_da = as_dataarray(covariates, role="covariates")
        if forecast_fn is not None:
            _check_closure_covariates(data_obj, cov_da)
    if forecast_fn is None:
        if forecaster_cls is None:
            forecaster_cls = Forecaster
        if batch_size is not None:
            _check_batch_size(forecaster_cls, eval_train=eval_train)
    duration = data_obj.sizes[TIME_DIM]
    resolved_type = _resolve_window_type(window_type, train_window)
    metrics = dict(DEFAULT_METRICS if metrics is None else metrics)

    splits = list(
        _windows(
            duration,
            window_type=resolved_type,
            train_window=train_window,
            min_train_window=min_train_window,
            test_window=test_window,
            min_test_window=min_test_window,
            stride=stride,
        )
    )
    seeds = _window_seeds(random_seed, len(splits))
    in_sample_by = _by_without_time_future(by)

    results: list[BacktestResult] = []
    for (t0, t1, t2), seed_seq in zip(splits, seeds, strict=True):
        window_metrics = dict(metrics)
        if per_window_metrics is not None:
            window_metrics.update(per_window_metrics(t0, t1, t2))
        if log_score and _LOG_SCORE in window_metrics:
            # Checked on the merged metrics of each window, before its fit, so a
            # metric of that name from metrics or from per_window_metrics is
            # never replaced by the log score.
            msg = (
                f"log_score=True adds the metric {_LOG_SCORE!r}, but metrics or "
                f"per_window_metrics already has a metric named {_LOG_SCORE!r}; rename it, "
                "or pass log_score=False"
            )
            raise ValueError(msg)

        train_data = data_obj.isel({TIME_DIM: slice(t0, t1)})
        window_cov = cov_da.isel({TIME_DIM: slice(t0, t2)})
        truth = data_obj.isel({TIME_DIM: slice(t1, t2)}).rename({TIME_DIM: FUTURE_DIM})
        if forecast_fn is None:
            options = (
                forecaster_options(t0, t1, t2)
                if callable(forecaster_options)
                else (forecaster_options or {})
            )
            window = _forecaster_window(
                forecaster_cls,
                model_fn,
                train_data,
                window_cov,
                seed_seq,
                options=options,
                num_samples=num_samples,
                var_name=var_name,
                batch_size=batch_size,
                truth=truth if log_score else None,
            )
        else:
            window = _closure_window(
                forecast_fn,
                in_sample_fn,
                model_fn,
                train_data,
                window_cov,
                seed_seq,
                num_samples=num_samples,
                batch_size=batch_size,
            )

        pred = window.pred
        if transform is not None:
            pred, truth = transform(pred, truth)
        scores = _window_scores(pred, truth, window_metrics, by, window.forecast_logp)

        train_scores: dict[str, float | xr.DataArray] = {}
        if eval_train:
            train_pred = window.in_sample()
            train_truth = train_data
            if transform is not None:
                train_pred, train_truth = transform(train_pred, train_truth)
            train_scores = _window_scores(train_pred, train_truth, window_metrics, in_sample_by)

        # keep_predictions keeps all three fields; without it each stays None.
        kept = (
            {"prediction": pred, "forecast_logp": window.forecast_logp, "truth": truth}
            if keep_predictions
            else {}
        )
        results.append(
            BacktestResult(
                t0=t0,
                t1=t1,
                t2=t2,
                num_samples=window.num_samples,
                train_walltime=window.train_walltime,
                test_walltime=window.test_walltime,
                metrics=scores,
                train_metrics=train_scores,
                **kept,
            )
        )
    return results


def results_to_dataframe(results: list[BacktestResult]):
    """Flatten backtest results into a ``pandas.DataFrame``.

    One row per window: split points, walltimes, one column per metric, and
    ``train_``-prefixed columns for in-sample metrics when present. For
    results of ``backtest(by=...)``, one row per window and per combination of
    the ``by`` coordinates (``step`` in place of ``time_future``, see
    :data:`~pymc_forecast.data.STEP_DIM`); a shorter
    final window has fewer step rows, with no padding by missing values, and
    an in-sample value repeats on each step row of its window.

    Parameters
    ----------
    results : list of BacktestResult
        Results of :func:`backtest`.

    Returns
    -------
    pandas.DataFrame
        Columns ``t0``, ``t1``, ``t2``, then one per ``by`` dim in the order
        given (with ``by``), then ``num_samples``, ``train_walltime``,
        ``test_walltime``, then one per metric (``log_score`` among them with
        ``log_score=True``) and one ``train_<name>`` per in-sample metric;
        ``prediction``, ``truth`` and ``forecast_logp`` are not included.
    """
    import pandas as pd

    frames = []
    for result in results:
        scores = {
            **result.metrics,
            **{f"train_{name}": score for name, score in result.train_metrics.items()},
        }
        # Every metric of a result of backtest(by=...) is a DataArray over the by dims.
        by_dims = next(
            (
                list(score.dims)
                for score in result.metrics.values()
                if isinstance(score, xr.DataArray)
            ),
            None,
        )
        if by_dims is None:
            frame = pd.DataFrame([scores])
        else:
            # A score over fewer dims, such as an in-sample score without step,
            # repeats on each row it covers.
            dataset = xr.Dataset(scores).reset_coords(drop=True)
            frame = dataset.to_dataframe(dim_order=by_dims).reset_index()
        window = {"t0": result.t0, "t1": result.t1, "t2": result.t2}
        timing = {
            "num_samples": result.num_samples,
            "train_walltime": result.train_walltime,
            "test_walltime": result.test_walltime,
        }
        columns = [*window, *(by_dims or []), *timing, *scores]
        frames.append(frame.assign(**window, **timing)[columns])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
