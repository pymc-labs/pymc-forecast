"""Predictive drivers: forecasting and in-sample posterior prediction.

Both drivers rebuild the model via :func:`~pymc_forecast.model.build_model`
(forecasting with extended covariates, in-sample with the observed window) and
run ``pm.sample_posterior_predictive`` over a posterior. Posteriors are
accepted in any of the shapes the fitting paths produce — an
``xarray.DataTree`` or ``arviz.InferenceData`` with a ``posterior`` group, or
a bare posterior ``Dataset``.

Prediction outputs are draw-level by contract: every variable in the
``predictions`` (out-of-sample) and ``posterior_predictive`` (in-sample)
groups carries ``chain``/``draw`` dims with the full posterior-predictive
samples — nothing is reduced to means or quantiles on the default path.
:func:`prediction_samples` extracts that samples ``Dataset`` from any result
shape the drivers produce.
"""

from collections.abc import Sequence

import numpy as np
import pymc as pm
import pytensor.tensor as pt
import xarray as xr

from pymc_forecast._dist import unregistered_random_variables
from pymc_forecast.data import (
    CHAIN_DIM,
    DRAW_DIM,
    FUTURE_DIM,
    TIME_DIM,
    _single_zone,
    _truth_reordered_to,
    as_dataarray,
    as_time_index,
    null_covariates,
)
from pymc_forecast.exceptions import AlignmentError, HorizonError
from pymc_forecast.model import (
    EXPECTED_OBSERVATION_FORECAST_VAR,
    EXPECTED_OBSERVATION_VAR,
    FORECAST_VAR,
    MU_FORECAST_VAR,
    MU_VAR,
    OBS_VAR,
    build_model,
)

__all__ = [
    "FORECAST_LOGP_VAR",
    "forecast",
    "posterior_dataset",
    "predict_in_sample",
    "prediction_samples",
    "thin_draws",
]

FORECAST_LOGP_VAR = "forecast_logp"
"""Name of the log density of the truth, recorded by :func:`forecast` given ``truth``.

It holds, for each draw and each element of ``"forecast"``, the log density
of the truth under the model, with the dims and coordinates of
``"forecast"``.
"""

PREDICTIVE_GROUPS = ("predictions", "posterior_predictive")
"""Result groups holding draw-level predictive samples, in lookup order."""


def prediction_samples(result) -> xr.Dataset:
    """Extract the draw-level predictive samples from a prediction result.

    Accepts any result shape the predictive drivers produce — an
    ``xarray.DataTree`` / ``arviz.InferenceData`` with a ``predictions`` group
    (from :func:`forecast`) or a ``posterior_predictive`` group (from
    :func:`predict_in_sample`) — or a bare ``Dataset`` (returned unchanged),
    and returns the samples as an ``xarray.Dataset`` whose variables retain
    the full ``chain`` / ``draw`` dims. Point summaries are the caller's
    choice, e.g. ``prediction_samples(result)["forecast"].mean(("chain",
    "draw"))``.

    Parameters
    ----------
    result : xarray.Dataset, xarray.DataTree or arviz.InferenceData
        A prediction result; ``predictions`` is looked up before
        ``posterior_predictive``.

    Returns
    -------
    xarray.Dataset
        The draw-level predictive samples.

    Raises
    ------
    TypeError
        If ``result`` carries none of the predictive groups.
    """
    if isinstance(result, xr.Dataset):
        return result
    for group in PREDICTIVE_GROUPS:
        try:
            ds = result[group]
        except (KeyError, TypeError, IndexError):
            ds = getattr(result, group, None)
        if ds is not None:
            return ds.to_dataset() if hasattr(ds, "to_dataset") else ds
    msg = (
        f"cannot extract prediction samples from {type(result).__name__}: "
        f"no {' or '.join(repr(g) for g in PREDICTIVE_GROUPS)} group"
    )
    raise TypeError(msg)


def posterior_dataset(posterior) -> xr.Dataset:
    """Extract the posterior group as a plain ``xarray.Dataset``.

    Accepts an ``xarray.DataTree`` / ``arviz.InferenceData`` (or any object
    with a ``posterior`` item or attribute; uses its ``posterior`` group) or a
    bare ``Dataset`` (returned unchanged).

    Parameters
    ----------
    posterior : xarray.Dataset, xarray.DataTree or arviz.InferenceData
        The posterior container.

    Returns
    -------
    xarray.Dataset
        The posterior samples.

    Raises
    ------
    TypeError
        If ``posterior`` is not a Dataset and has no ``posterior`` group.
    """
    if isinstance(posterior, xr.Dataset):
        return posterior
    try:
        group = posterior["posterior"]
    except (KeyError, TypeError, IndexError):
        group = getattr(posterior, "posterior", None)
    if group is None:
        msg = f"cannot extract a posterior group from {type(posterior).__name__}"
        raise TypeError(msg)
    return group.to_dataset() if hasattr(group, "to_dataset") else group


def thin_draws(posterior, num_samples: int, random_seed=None) -> xr.Dataset:
    """Subsample a posterior to ``num_samples`` draws (chain-flattened).

    Draws are selected uniformly without replacement from the flattened
    ``(chain, draw)`` axes (with replacement only if more draws are requested
    than exist). The result is a posterior ``Dataset`` with ``chain=1``,
    directly consumable by ``pm.sample_posterior_predictive``.

    Parameters
    ----------
    posterior : xarray.Dataset, xarray.DataTree or arviz.InferenceData
        A posterior Dataset or any object with a ``posterior`` group (see
        :func:`posterior_dataset`), with ``chain`` and ``draw`` dims.
    num_samples : int
        Number of draws to keep; must be positive.
    random_seed : int or numpy.random.Generator, optional
        Seed for the draw selection (passed to ``numpy.random.default_rng``).

    Returns
    -------
    xarray.Dataset
        Posterior with dims ``(chain, draw, ...)``, ``chain`` coord ``[0]``
        and ``draw`` coord ``0 .. num_samples - 1``.

    Raises
    ------
    ValueError
        If ``num_samples`` is not positive.
    TypeError
        If ``posterior`` has no ``posterior`` group.
    """
    if num_samples <= 0:
        msg = f"num_samples must be positive, got {num_samples}"
        raise ValueError(msg)
    ds = posterior_dataset(posterior).stack(__sample__=("chain", "draw"))
    total = ds.sizes["__sample__"]
    rng = np.random.default_rng(random_seed)
    index = rng.choice(total, size=num_samples, replace=num_samples > total)
    return _aware_time_index(
        ds.isel(__sample__=index)
        .reset_index("__sample__")
        .drop_vars(["chain", "draw"], errors="ignore")
        .rename({"__sample__": "draw"})
        .assign_coords(draw=np.arange(num_samples))
        .expand_dims(chain=[0])
        .transpose("chain", "draw", ...)
    )


def _aware_time_index(ds: xr.Dataset) -> xr.Dataset:
    """Restamp an object ``time``/``time_future`` index of one-zone timestamps.

    A fitted posterior keeps tz-aware time coords as an object ``Index`` of
    ``Timestamp``s (PyMC stores model coords as tuples). Draws handed to users
    get a ``DatetimeIndex`` instead, so ``.sel`` by date string and
    ``.resample`` work. The fit ``idata`` itself is left as PyMC returns it:
    ArviZ summaries and plots reject a tz-aware ``DatetimeIndex`` coord.
    """
    import pandas as pd

    stamps = {}
    for dim in (TIME_DIM, FUTURE_DIM):
        if dim not in ds.indexes or ds.indexes[dim].dtype != object:
            continue
        index = ds.indexes[dim]
        try:
            if _single_zone(index) is None:
                continue
            stamps[dim] = pd.DatetimeIndex(list(index))
        except (AlignmentError, TypeError, ValueError):
            continue  # mixed zones or non-datetime labels: leave as is
    return ds.assign_coords(stamps) if stamps else ds


def _chunk_seeds(random_seed, num_chunks: int) -> list:
    """Derive one independent per-chunk seed from the caller's seed.

    ``None`` stays ``None`` per chunk (non-deterministic, matching the
    unbatched semantics); a ``numpy`` ``Generator`` or legacy ``RandomState``
    draws the chunk seeds off its own stream; an integer seed spawns them
    deterministically via ``SeedSequence``.
    """
    if random_seed is None:
        return [None] * num_chunks
    if isinstance(random_seed, np.random.Generator):
        return [int(s) for s in random_seed.integers(0, 2**63, size=num_chunks)]
    if isinstance(random_seed, np.random.RandomState):
        # ``SeedSequence`` cannot wrap a legacy ``RandomState``; draw the chunk
        # seeds directly (``randint`` high is bounded by ``2**31 - 1``). This
        # mirrors ``draw_posterior``'s ``RandomState`` support on the posterior
        # side so both batching knobs accept the same seed types.
        return [int(s) for s in random_seed.randint(0, 2**31 - 1, size=num_chunks)]
    children = np.random.SeedSequence(random_seed).spawn(num_chunks)
    return [int(child.generate_state(1)[0]) for child in children]


def _group_datasets(result) -> dict[str, xr.Dataset]:
    """Group-name → ``Dataset`` mapping of a predictive result (``DataTree``
    or legacy ``InferenceData``)."""
    if hasattr(result, "children"):  # xarray DataTree
        return {name: node.to_dataset() for name, node in result.children.items()}
    return {group: result[group] for group in result.groups()}


def _concat_draw_chunks(chunks: list):
    """Reassemble chunked predictive results in posterior draw order.

    Groups carrying a ``draw`` dim retain the posterior's draw coordinates;
    draw-free groups (constant data, observed data) are taken from the first
    chunk — they are identical across chunks by construction. The result has
    the same type and group structure as a single-pass call.
    """
    template = chunks[0]
    chunk_groups = [_group_datasets(chunk) for chunk in chunks]
    groups: dict[str, xr.Dataset] = {}
    for name, first in chunk_groups[0].items():
        if DRAW_DIM not in first.dims:
            groups[name] = first
            continue
        groups[name] = xr.concat([chunk[name] for chunk in chunk_groups], dim=DRAW_DIM)
    if hasattr(template, "children"):
        tree = xr.DataTree.from_dict(groups)
        tree.attrs.update(template.attrs)
        return tree
    return type(template)(**groups)


def _restore_time_index(result, model: pm.Model):
    """Restamp tz-aware ``time``/``time_future`` coords as a ``DatetimeIndex``.

    PyMC stores model coords as tuples, and a tuple of tz-aware ``Timestamp``
    objects comes back from sampling as an object-dtype ``Index``. The clock
    is right but ``.dt``, partial-string ``.sel`` and ``.resample`` fail on it.
    Rebuild the index from the model's labels. Naive datetime and non-datetime
    coords already round-trip and are left alone.
    """
    import pandas as pd

    stamps = {}
    for dim in (TIME_DIM, FUTURE_DIM):
        labels = model.coords.get(dim)
        if not labels or not all(isinstance(value, pd.Timestamp) for value in labels):
            continue
        if all(value.tzinfo is None for value in labels):
            continue
        try:
            stamps[dim] = pd.DatetimeIndex(list(labels))
        except (TypeError, ValueError):
            continue  # mixed zones: leave the object index as PyMC returned it
    if not stamps:
        return result

    def restamp(ds: xr.Dataset) -> xr.Dataset:
        present = {dim: index for dim, index in stamps.items() if dim in ds.dims}
        return ds.assign_coords(present) if present else ds

    if isinstance(result, xr.DataTree):
        return result.map_over_datasets(restamp)
    if isinstance(result, xr.Dataset):
        return restamp(result)
    groups = {name: restamp(ds) for name, ds in _group_datasets(result).items()}
    return type(result)(**groups)


def _require_posterior_coords(posterior_ds: xr.Dataset, model: pm.Model) -> None:
    """Reject a posterior whose non-sample coords differ from the model.

    ``pm.sample_posterior_predictive`` replays values in storage order and the
    result is stamped with the model's coordinates. A posterior whose
    ``series`` (or covariate, or in-sample ``time``) labels are reordered,
    renamed, duplicated, or missing would therefore be mislabeled. A dimension
    renamed so it is no longer a model coordinate is the same failure: the
    values are frozen positionally and stamped with the model's labels. Sample
    dims ``chain`` and ``draw`` are not model coordinates and are ignored.
    ``time`` is compared to the model's in-sample ``time``, never to
    ``time_future``. A model dim with a length but no labels is checked by
    length only. Labels are compared as pandas indexes: ``np.asarray`` on a
    tz-aware ``DatetimeIndex`` drops the zone and would reject a match.

    A model variable declared without ``dims`` has no labels to compare, so a
    posterior for it must not carry a model coordinate either: a posterior
    ``level`` labeled ``series=["b", "a"]`` against a ``shape=`` ``level`` would
    be replayed positionally under the model's ``series`` labels. Its default
    ``{name}_dim_{i}`` dims are accepted, and a reorder of the data behind
    such a variable cannot be detected.
    """
    import pandas as pd

    sample_dims = {CHAIN_DIM, DRAW_DIM}
    checked: set[str] = set()
    model_dims = model.named_vars_to_dims
    for name, var in posterior_ds.data_vars.items():
        if name not in model_dims:
            labeled = [dim for dim in var.dims if dim not in sample_dims and dim in model.coords]
            if name in model.named_vars and labeled:
                msg = (
                    f"posterior variable {name!r} is labeled by model coordinate(s) "
                    f"{labeled} but the model declares it without dims, so it would "
                    "be replayed positionally and stamped with the model's coordinates"
                )
                raise AlignmentError(msg)
            continue
        expected_dims = tuple(dim for dim in model_dims[name] if dim not in sample_dims)
        got_dims = tuple(dim for dim in var.dims if dim not in sample_dims)
        if got_dims != expected_dims:
            msg = (
                f"posterior variable {name!r} dims {got_dims} must match the model "
                f"dims {expected_dims} in name and order; a renamed, missing, or "
                "transposed dimension is replayed positionally and stamped with "
                "the model's coordinates"
            )
            raise AlignmentError(msg)
        for dim in expected_dims:
            if dim in checked:
                continue
            checked.add(dim)
            if dim not in model.coords:
                msg = (
                    f"posterior variable {name!r} dim {dim!r} has no model coordinate "
                    "to check against"
                )
                raise AlignmentError(msg)
            labels = model.coords[dim]
            if labels is None:
                # A dim registered with a length only (``add_coord(dim, length=n)``)
                # has no labels to compare; the posterior carries default integer
                # labels. Only the length can be checked.
                expected_length = int(model.dim_lengths[dim].eval())
                got_length = posterior_ds.sizes.get(dim)
                if got_length != expected_length:
                    msg = (
                        f"posterior dim {dim!r} has length {got_length}; the model "
                        f"registers it with length {expected_length} and no labels"
                    )
                    raise AlignmentError(msg)
                continue
            # Compare indexes, not ``np.asarray(...values)``. A tz-aware
            # ``DatetimeIndex`` becomes naive ``datetime64`` through ``.values``,
            # so it never equals the aware timestamps stored on the model.
            expected_index = pd.Index(list(labels))
            if dim not in posterior_ds.coords:
                msg = (
                    f"posterior dim {dim!r} is missing coordinates; "
                    f"the model labels it {expected_index.tolist()!r}"
                )
                raise AlignmentError(msg)
            got_index = posterior_ds.get_index(dim)
            if not got_index.is_unique:
                msg = f"posterior '{dim}' coordinates must be unique, got {got_index.tolist()!r}"
                raise AlignmentError(msg)
            if not got_index.equals(expected_index):
                msg = (
                    f"posterior '{dim}' coords must match the model "
                    f"(same labels, same order): got {got_index.tolist()!r}, "
                    f"expected {expected_index.tolist()!r}"
                )
                raise AlignmentError(msg)


def _sample_predictive(
    posterior_ds: xr.Dataset,
    model: pm.Model,
    var_names: list[str],
    *,
    predictions: bool,
    batch_size: int | None,
    random_seed,
    progressbar: bool,
):
    """Run ``pm.sample_posterior_predictive``, optionally in draw batches.

    With ``batch_size`` set, the posterior is split into consecutive blocks of
    at most ``batch_size`` draws (per chain) and the predictive runs once per
    block against the same model; block results are concatenated along
    ``draw``. This bounds the working memory of each predictive pass — the
    port of upstream ``numpyro_forecast``'s chunk-and-offload prediction
    (juanitorduz/numpyro_forecast#65) — which matters on very wide panels
    (many series) where a single pass over all draws can exhaust memory.
    """
    if batch_size is not None and batch_size < 1:
        msg = f"batch_size must be a positive integer, got {batch_size}"
        raise ValueError(msg)
    _require_posterior_coords(posterior_ds, model)
    kwargs = dict(model=model, var_names=var_names, progressbar=progressbar)
    if predictions:
        kwargs["predictions"] = True
    num_draws = posterior_ds.sizes[DRAW_DIM]
    if batch_size is None or num_draws <= batch_size:
        result = pm.sample_posterior_predictive(posterior_ds, random_seed=random_seed, **kwargs)
        return _restore_time_index(result, model)
    # Materialize implicit draw indices before slicing, otherwise PyMC starts
    # a new zero-based index in each batch of an unlabeled posterior Dataset.
    if DRAW_DIM not in posterior_ds.coords:
        posterior_ds = posterior_ds.assign_coords({DRAW_DIM: np.arange(num_draws)})
    starts = range(0, num_draws, batch_size)
    seeds = _chunk_seeds(random_seed, len(starts))
    chunks = [
        pm.sample_posterior_predictive(
            posterior_ds.isel({DRAW_DIM: slice(start, start + batch_size)}),
            random_seed=seed,
            **kwargs,
        )
        for start, seed in zip(starts, seeds, strict=True)
    ]
    return _restore_time_index(_concat_draw_chunks(chunks), model)


def _aligned_truth(truth, model: pm.Model, dims: tuple[str, ...]) -> np.ndarray:
    """The values of ``truth`` in the dim order and labels of ``"forecast"``.

    A ``pandas.Series`` or ``DataFrame`` is first converted with
    :func:`~pymc_forecast.data.as_dataarray`, its index renamed to
    ``"time_future"``, so its labels are checked like those of a
    ``DataArray``. A ``DataArray`` must have exactly the forecast's dims. It
    is transposed to their order and reordered to the model's labels on each
    dim that both label; ``pm.logp`` does no alignment of its own. NumPy
    arrays and lists are positional. Either way the result must have the
    forecast's shape: the truth covers every step and batch element, and
    nothing is broadcast.
    """
    import pandas as pd

    shape = tuple(int(model.dim_lengths[dim].eval()) for dim in dims)
    if isinstance(truth, pd.Series | pd.DataFrame):
        truth = as_dataarray(truth).rename({TIME_DIM: FUTURE_DIM})
    if isinstance(truth, xr.DataArray):
        if set(truth.dims) != set(dims):
            msg = f"truth dims {truth.dims} must be the forecast dims {dims}, in any order"
            raise ValueError(msg)
        truth = truth.transpose(*dims)
        for dim in dims:
            labels = model.coords.get(dim)
            if labels is not None and dim in truth.coords:
                labels = pd.Index(list(labels))
                truth = _truth_reordered_to(truth, dim, labels, called=FORECAST_VAR)
        truth = truth.values
    values = np.asarray(truth)
    if values.shape != shape:
        msg = (
            f"truth shape {values.shape} must equal the forecast shape {shape} over "
            f"dims {dims}; truth is not broadcast"
        )
        raise ValueError(msg)
    return values


def _forecast_log_density(model: pm.Model, rv, value: np.ndarray, dims: tuple[str, ...]):
    """The log density of ``value`` under ``rv``, the model's ``"forecast"`` variable.

    Raises ``HorizonError``, naming the rule, when it is joint over some of
    ``dims`` (the dims of ``rv``) instead of one value per element, or when
    it depends on random variables the model does not register. PyMC derives
    some densities (``Censored``, ``CustomDist(dist=...)``) from a cloned
    graph whose copies of the model's variables would be drawn afresh in
    predictive sampling instead of taken from the posterior. When PyMC has no
    density for the distribution, its own ``NotImplementedError`` propagates.
    """
    logp = pm.logp(rv, value, warn_rvs=False)
    if logp.ndim != rv.ndim:
        # A multivariate distribution's support dims are its last dims, and its
        # log density has one value for each element of the dims before them.
        msg = (
            f"the log density of '{FORECAST_VAR}' is joint over its dims {dims[logp.ndim :]} "
            "(as in predict_mvn models, which are joint over time_future), not one value per "
            "element; truth needs a density per element"
        )
        raise HorizonError(msg)
    outside = unregistered_random_variables([logp], model)
    if outside:
        names = sorted({var.name or type(var.owner.op).__name__ for var in outside})
        msg = (
            f"the log density of '{FORECAST_VAR}' depends on random variables from outside "
            f"the model ({', '.join(names)}), which predictive sampling would draw afresh "
            "instead of taking from the posterior. pm.Censored, pm.CustomDist(dist=...) and "
            "a Deterministic that wraps a random variable are not supported"
        )
        raise HorizonError(msg)
    return logp


def _add_forecast_logp(model: pm.Model, truth) -> None:
    """Register the log density of ``truth`` under ``"forecast"`` as a Deterministic.

    A model the log density cannot be built for raises ``HorizonError``; a
    ``truth`` that does not fit the forecast raises ``ValueError``.
    """
    if FORECAST_LOGP_VAR in model.named_vars:
        msg = (
            f"truth records the log density as '{FORECAST_LOGP_VAR}', but the model already "
            f"has a variable named '{FORECAST_LOGP_VAR}'; rename the model's variable"
        )
        raise HorizonError(msg)
    rv = model[FORECAST_VAR]
    if not any(rv is model_rv for model_rv in model.basic_RVs):
        msg = (
            f"truth needs '{FORECAST_VAR}' to be a random variable of the model, but it is "
            "not a random variable of the model: it is computed from other variables (as in "
            "the ssoe models), so it has no density of its own to evaluate"
        )
        raise HorizonError(msg)
    dims = model.named_vars_to_dims.get(FORECAST_VAR)
    if dims is None or None in dims:
        msg = (
            f"truth needs a name for every dim of '{FORECAST_VAR}', but it is registered "
            f"without dims (or with an unnamed dim), so truth cannot be aligned to it and "
            f"'{FORECAST_LOGP_VAR}' has no dims to take; register '{FORECAST_VAR}' with "
            "dims=('time_future', ...)"
        )
        raise HorizonError(msg)
    values = np.asarray(_aligned_truth(truth, model, dims), dtype=float)
    missing = np.isnan(values)
    whole = missing | (np.isfinite(values) & (values == np.round(values)))
    if np.issubdtype(np.dtype(rv.dtype), np.integer) and not whole.all():
        bad = values[~whole]
        msg = (
            f"truth must be whole numbers for the integer-valued '{FORECAST_VAR}', "
            f"got {bad[:3].tolist()!r}"
        )
        raise ValueError(msg)
    # A count density would read a missing value cast to an integer as a real
    # count, so the density is evaluated at a placeholder and masked instead.
    logp = _forecast_log_density(model, rv, np.where(missing, 0, values).astype(rv.dtype), dims)
    if missing.any():
        logp = pt.where(missing, np.nan, logp)
    with model:
        pm.Deterministic(FORECAST_LOGP_VAR, logp, dims=dims)


def _default_var_names(model: pm.Model) -> list[str]:
    """The forecast variable, every ``*_future`` latent, and the noise-free
    predictors registered as Deterministics, for the output."""
    names = [FORECAST_VAR]
    names += [
        rv.name for rv in model.free_RVs if rv.name.endswith("_future") and rv.name != FORECAST_VAR
    ]
    for name in (MU_FORECAST_VAR, EXPECTED_OBSERVATION_FORECAST_VAR):
        if name in model.named_vars and name not in names:
            names.append(name)
    return names


def forecast(
    model_fn,
    posterior,
    data,
    covariates,
    *,
    num_samples: int | None = None,
    var_names: Sequence[str] | None = None,
    batch_size: int | None = None,
    random_seed=None,
    progressbar: bool = False,
    truth=None,
):
    """Sample probabilistic forecasts over the covariate horizon.

    Rebuilds the model with ``covariates`` extending ``data`` along
    ``"time"``; the surplus covariate steps are the forecast horizon. The
    posterior is replayed for in-sample latents while ``*_future`` variables
    (absent from it) are drawn fresh.

    Given ``truth``, the ground-truth values over the forecast horizon, the
    ``predictions`` group also holds ``"forecast_logp"``
    (:data:`FORECAST_LOGP_VAR`): for each draw and each element of
    ``"forecast"``, the log density of the truth under the model,
    conditional on that draw's parameters and future latents. It has the
    dims and coordinates of ``"forecast"``. For a count model it is the log
    probability mass, so it is exact for counts. It is computed alongside
    the forecast from the same draws, and for the same ``random_seed`` the
    ``"forecast"`` draws with and without ``truth`` are the same up to
    floating-point rounding: PyMC compiles another graph with ``truth``,
    which can round a few values differently in the last bit.
    :func:`~pymc_forecast.metrics.eval_log_score` reduces it to a log score;
    its docstring lists the caveats of that score.

    ``truth`` needs a model whose ``"forecast"`` has a density per element
    that PyMC can compute from the model's own variables. Before any
    predictive sampling, these kinds of model are rejected with a
    :class:`~pymc_forecast.exceptions.HorizonError` (a ``ValueError``) that
    names the rule they break:

    - ``"forecast"`` is not a random variable of the model but computed from
      other variables, as in the :func:`~pymc_forecast.ssoe.ssoe` models or a
      ``pm.Deterministic`` named ``"forecast"``;
    - ``"forecast"`` is registered without dims, or with an unnamed dim, so
      the truth cannot be aligned to it (only a hand-written model can do
      this: :func:`~pymc_forecast.model.predict` always sets the dims);
    - its density depends on random variables from outside the model, as for
      ``pm.Censored``, ``pm.CustomDist(dist=...)``, or a parameter that is a
      ``pm.Deterministic`` wrapping a random variable;
    - its density is joint over some of its dims instead of one value per
      element, as in :func:`~pymc_forecast.gaussian.predict_mvn` models
      (joint over ``"time_future"``) or a multivariate Normal over
      ``"series"``; the message names the dims;
    - the model already has a variable named ``"forecast_logp"``.

    The state-space forecaster
    (:class:`~pymc_forecast.statespace.StatespaceForecaster`, whose
    ``forecast`` has no ``truth``) and forecast closures (the ``forecast_fn``
    of :func:`~pymc_forecast.evaluate.backtest`) are not supported.

    Parameters
    ----------
    model_fn : callable or pymc_forecast.model.ForecastingModel
        The model body (``(covariates, data=None) -> None`` or a
        :class:`~pymc_forecast.model.ForecastingModel`).
    posterior : xarray.Dataset, xarray.DataTree or arviz.InferenceData
        A posterior Dataset or any object with a ``posterior`` group
        (:func:`posterior_dataset`); thinned only if ``num_samples`` is given.
    data : xarray.DataArray, pandas.Series, pandas.DataFrame or array_like
        Observed series over the training window, normalized with
        :func:`~pymc_forecast.data.as_dataarray` (``"time"`` first; 2-D input
        gets a ``"series"`` dim).
    covariates : xarray.DataArray, pandas.Series, pandas.DataFrame or array_like
        Covariates on the same ``"time"`` coordinate as ``data``, spanning the
        training window plus the forecast horizon (normalized with
        ``as_dataarray``; 2-D input gets a ``"covariate"`` dim); the steps past
        ``data`` define the horizon. Required: for covariate-free models pass
        :func:`~pymc_forecast.data.null_covariates` over the full time index.
    num_samples : int, optional
        Thin ``posterior`` to this many draws first (see :func:`thin_draws`);
        ``None`` uses every draw.
    var_names : sequence of str, optional
        Variables to record (a bare string is not accepted as a single name).
        Default: ``"forecast"``, all ``*_future`` latents, and — for models
        registered through :func:`~pymc_forecast.model.predict` — the
        noise-free ``"mu_future"`` predictor plus
        ``"expected_observation_future"`` when supplied by the model, and
        ``"forecast_logp"`` when ``truth`` is given. On very wide panels,
        restricting this to ``["forecast"]`` also shrinks the result's memory
        footprint. With ``truth``, ``"forecast_logp"`` is added to a list of
        your own too.
    batch_size : int, optional
        Maximum posterior draws (per chain) per predictive pass. When set,
        the posterior is processed in consecutive blocks of at most this many
        draws and the blocks are concatenated along ``draw`` — bounding the
        working memory of each pass on very wide panels (the port of
        upstream's chunked prediction, juanitorduz/numpyro_forecast#65).
        Per-block seeds are derived from ``random_seed``, so a batched run is
        deterministic given the seed but draws different (equally valid)
        noise than an unbatched run. ``None`` runs a single pass.
    random_seed : int or numpy.random.Generator, optional
        Seed for thinning and predictive sampling.
    progressbar : bool, default False
        Show the sampling progress bar.
    truth : xarray.DataArray, pandas.Series, pandas.DataFrame or array_like, optional
        Ground-truth values over the forecast horizon, to record
        ``"forecast_logp"``. A ``DataArray`` must have exactly the dims of
        ``"forecast"`` (``"time_future"`` and the batch dims of ``data``) and,
        on each labeled dim, the same labels in any order; it is aligned to
        ``"forecast"`` by dim name and label. A ``pandas.Series`` or
        ``DataFrame`` is aligned the same way after
        :func:`~pymc_forecast.data.as_dataarray`: its index holds the
        ``"time_future"`` labels and the columns of a ``DataFrame`` become
        ``"series"``, so for a model whose batch dim has another name, pass a
        ``DataArray``. NumPy arrays and lists are positional and must have the
        shape of ``"forecast"`` without the sample dims. Nothing is
        broadcast. A missing value (``NaN``) gives a missing
        ``"forecast_logp"`` there. For an integer-valued ``"forecast"`` (a
        count model) every other value must be a whole number. ``None`` (the
        default) records no density.

    Returns
    -------
    xarray.DataTree or arviz.InferenceData
        Result of ``pm.sample_posterior_predictive`` (a DataTree with current
        PyMC/ArviZ, InferenceData with older releases), with a
        ``predictions`` group carrying ``time_future`` coords, and
        ``"forecast_logp"`` when ``truth`` is given.

    Raises
    ------
    pymc_forecast.exceptions.HorizonError
        If ``covariates`` has the same length as ``data`` along ``"time"`` (no
        forecast horizon; shorter covariates raise ``AlignmentError``), or the
        model body does not register ``"obs"``. Also, before predictive
        sampling, if ``truth`` is given for a kind of model listed above as
        rejected.
    pymc_forecast.exceptions.AlignmentError
        If ``data`` or ``covariates`` cannot be normalized or do not align.
        Also if a non-sample posterior coordinate (any dim other than
        ``"chain"`` and ``"draw"``) is missing, duplicated, or not identical
        in labels and order to the model's coordinate. ``"time"`` on the
        posterior is the training window and must match the model's in-sample
        ``"time"``, not ``"time_future"``. Models built with
        :func:`~pymc_forecast.model.predict` record ``"mu"`` over that window,
        so ``data`` must be the window the posterior was fitted on; a later
        forecast origin needs a refit. A dimension whose name is not the
        model's is rejected the same way, as is a model coordinate on a
        variable the model declares without dims. The posterior is not
        reindexed.
    ValueError
        If ``num_samples`` or ``batch_size`` is not positive. Also if
        ``truth`` does not cover every step and batch element of
        ``"forecast"`` exactly (other dims, other or duplicated labels, or
        another shape), or if it holds a value that is not a whole number for
        an integer-valued ``"forecast"``. Each is raised before predictive
        sampling starts.
    TypeError
        If ``posterior`` has no ``posterior`` group.
    NotImplementedError
        Raised by PyMC before predictive sampling, if ``truth`` is given and
        PyMC has no density for the distribution of ``"forecast"``, as for a
        ``pm.CustomDist`` given only ``random=``.
    """
    if var_names is not None:
        var_names = list(var_names)
    model = build_model(model_fn, data, covariates)
    if FORECAST_VAR not in model.named_vars:
        msg = (
            "the rebuilt model has no forecast horizon: covariates must be "
            f"longer than data along '{TIME_DIM}'"
        )
        raise HorizonError(msg)
    if var_names is None:
        var_names = _default_var_names(model)
    if truth is not None:
        _add_forecast_logp(model, truth)
        # PyMC seeds each random variable in the order a depth-first search from
        # the last listed variable finds it (pymc.pytensorf.compile). Listed
        # first, "forecast_logp" is searched last, so every other variable gets
        # the seed it gets without truth and the "forecast" draws stay the same,
        # up to floating-point rounding. This order is not public PyMC behaviour;
        # the test of the draws with and without truth guards it.
        var_names = [FORECAST_LOGP_VAR, *(name for name in var_names if name != FORECAST_LOGP_VAR)]
    if num_samples is not None:
        posterior = thin_draws(posterior, num_samples, random_seed)
    return _sample_predictive(
        posterior_dataset(posterior),
        model,
        var_names,
        predictions=True,
        batch_size=batch_size,
        random_seed=random_seed,
        progressbar=progressbar,
    )


def predict_in_sample(
    model_fn,
    posterior,
    data,
    covariates=None,
    *,
    num_samples: int | None = None,
    batch_size: int | None = None,
    random_seed=None,
    progressbar: bool = False,
):
    """Sample the in-sample posterior predictive of ``"obs"`` and registered predictors.

    The in-sample counterpart of :func:`forecast`: the model is rebuilt over
    the observed window only (no forecast horizon) and the observed variable
    is resampled given replayed latents. For models registered through
    :func:`~pymc_forecast.model.predict`, the noise-free ``"mu"`` predictor
    is recorded alongside ``"obs"``; ``"expected_observation"`` is also
    recorded when supplied by the model.

    Parameters
    ----------
    model_fn : callable or pymc_forecast.model.ForecastingModel
        The model body (``(covariates, data=None) -> None`` or a
        :class:`~pymc_forecast.model.ForecastingModel`).
    posterior : xarray.Dataset, xarray.DataTree or arviz.InferenceData
        A posterior Dataset or any object with a ``posterior`` group
        (:func:`posterior_dataset`); thinned only if ``num_samples`` is given.
    data : xarray.DataArray, pandas.Series, pandas.DataFrame or array_like
        Observed series, normalized with
        :func:`~pymc_forecast.data.as_dataarray` (``"time"`` first; 2-D input
        gets a ``"series"`` dim).
    covariates : xarray.DataArray, pandas.Series, pandas.DataFrame or array_like, optional
        Covariates on the same ``"time"`` coordinate as ``data``, covering (at
        least) the observed window (normalized with ``as_dataarray``; 2-D
        input gets a ``"covariate"`` dim); rows past ``data`` are dropped.
        ``None`` for models without covariates.
    num_samples : int, optional
        Thin ``posterior`` to this many draws first (see :func:`thin_draws`);
        ``None`` uses every draw.
    batch_size : int, optional
        Maximum posterior draws (per chain) per predictive pass; ``None`` runs
        a single pass (see :func:`forecast`).
    random_seed : int or numpy.random.Generator, optional
        Seed for thinning and predictive sampling.
    progressbar : bool, default False
        Show the sampling progress bar.

    Returns
    -------
    xarray.DataTree or arviz.InferenceData
        Result of ``pm.sample_posterior_predictive`` (a DataTree with current
        PyMC/ArviZ, InferenceData with older releases), with a
        ``posterior_predictive`` group holding ``"obs"``, plus ``"mu"`` and
        ``"expected_observation"`` when the model registers them.

    Raises
    ------
    pymc_forecast.exceptions.AlignmentError
        If ``data`` or ``covariates`` cannot be normalized or do not align.
        Also if a non-sample posterior coordinate (any dim other than
        ``"chain"`` and ``"draw"``) is missing, duplicated, or not identical
        in labels and order to the model's coordinate. A dimension whose name
        is not the model's is rejected the same way, as is a model coordinate
        on a variable the model declares without dims. The posterior is not
        reindexed.
    pymc_forecast.exceptions.HorizonError
        If the model body does not register ``"obs"``.
    ValueError
        If ``num_samples`` or ``batch_size`` is not positive.
    TypeError
        If ``posterior`` has no ``posterior`` group.
    """
    data_da = as_dataarray(data, role="data")
    if covariates is None:
        cov_da = null_covariates(as_time_index(data_da))
    else:
        cov_da = as_dataarray(covariates, role="covariates")
        cov_da = cov_da.isel({TIME_DIM: slice(None, data_da.sizes[TIME_DIM])})
    model = build_model(model_fn, data_da, cov_da)
    if num_samples is not None:
        posterior = thin_draws(posterior, num_samples, random_seed)
    var_names = [OBS_VAR]
    if MU_VAR in model.named_vars:
        var_names.append(MU_VAR)
    if EXPECTED_OBSERVATION_VAR in model.named_vars:
        var_names.append(EXPECTED_OBSERVATION_VAR)
    return _sample_predictive(
        posterior_dataset(posterior),
        model,
        var_names,
        predictions=False,
        batch_size=batch_size,
        random_seed=random_seed,
        progressbar=progressbar,
    )
