"""``truth`` on a forecast records ``forecast_logp``, the log density of the
truth under the model for each draw."""

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import pytest
import xarray as xr
from example_models import make_random_walk_data, random_walk_model
from scipy import stats

from pymc_forecast._dist import unregistered_random_variables
from pymc_forecast.data import null_covariates
from pymc_forecast.forecaster import BaseForecaster
from pymc_forecast.gaussian import predict_mvn
from pymc_forecast.model import Horizon, innovations, predict
from pymc_forecast.prediction import forecast
from pymc_forecast.ssoe import ssoe

SEED = 20261203


def _predictions(model_fn, data, covariates, posterior, **kwargs):
    """The predictions of ``forecast`` with this file's seed."""
    tree = forecast(model_fn, posterior, data, covariates, random_seed=SEED, **kwargs)
    return tree["predictions"]


def _level_model(obs):
    """Constant level and noise scale; ``obs(mu, sigma)`` returns the observation ``.dist()``."""

    def model_fn(covariates, data=None):
        h = Horizon.from_data(covariates, data)
        level = pm.Normal("level")
        sigma = pm.HalfNormal("sigma")
        predict(h, lambda mu: obs(mu, sigma), level * pt.ones(h.duration))

    return model_fn


def _level_inputs():
    """``(data, covariates, posterior, truth)`` for ``_level_model``: four observed
    and three forecast steps, one chain of three draws."""
    data = xr.DataArray([1, 2, 1, 3], dims="time", coords={"time": np.arange(4)})
    covariates = null_covariates(np.arange(7))
    posterior = xr.Dataset(
        {
            "level": (("chain", "draw"), [[0.5, 1.0, 1.5]]),
            "sigma": (("chain", "draw"), [[0.5, 0.8, 1.1]]),
        },
        coords={"chain": [0], "draw": [0, 1, 2]},
    )
    truth = xr.DataArray([0.0, 2.0, 1.0], dims="time_future", coords={"time_future": [4, 5, 6]})
    return data, covariates, posterior, truth


def _zero_inflated_poisson_log_density(level, sigma, y):
    """SciPy's log mass of a Poisson with rate ``exp(level)`` drawn with probability 0.7,
    else zero."""
    rate = np.exp(level)
    return np.where(
        y == 0,
        np.log(0.3 + 0.7 * np.exp(-rate)),
        np.log(0.7) + stats.poisson.logpmf(y, rate),
    )


def _truncated_normal_log_density(level, sigma, y):
    """SciPy's log density of a Normal truncated below at zero."""
    return stats.truncnorm.logpdf(y, (0.0 - level) / sigma, np.inf, loc=level, scale=sigma)


@pytest.mark.parametrize(
    ("obs", "truth_values", "log_density", "atol"),
    [
        pytest.param(
            lambda mu, sigma: pm.Normal.dist(mu, sigma),
            [0.3, np.nan, 1.0],
            lambda level, sigma, y: stats.norm.logpdf(y, level, sigma),
            1e-12,
            id="normal",
        ),
        # Whole numbers stored as floats.
        pytest.param(
            lambda mu, sigma: pm.Poisson.dist(pt.exp(mu)),
            [0.0, np.nan, 3.0],
            lambda level, sigma, y: stats.poisson.logpmf(y, np.exp(level)),
            1e-12,
            id="poisson",
        ),
        pytest.param(
            lambda mu, sigma: pm.ZeroInflatedPoisson.dist(psi=0.7, mu=pt.exp(mu)),
            [0, 2, 1],
            _zero_inflated_poisson_log_density,
            1e-12,
            id="zero-inflated-poisson",
        ),
        # PyMC's truncated Normal agrees with SciPy to about 1e-9 nats.
        pytest.param(
            lambda mu, sigma: pm.Truncated.dist(pm.Normal.dist(mu, sigma), lower=0.0),
            [0.3, 2.0, 1.0],
            _truncated_normal_log_density,
            1e-8,
            id="truncated-normal",
        ),
    ],
)
def test_forecast_logp_matches_scipy_for_every_likelihood(obs, truth_values, log_density, atol):
    # batch_size=2 samples the chain of three draws in chunks of two draws and one.
    data, covariates, posterior, truth = _level_inputs()
    truth = truth.copy(data=truth_values)
    pred = _predictions(_level_model(obs), data, covariates, posterior, truth=truth, batch_size=2)
    logp = pred["forecast_logp"]
    assert logp.dims == pred["forecast"].dims
    assert logp.coords.equals(pred["forecast"].coords)
    level = posterior["level"].values[..., None]
    sigma = posterior["sigma"].values[..., None]
    expected = np.where(np.isnan(truth.values), np.nan, log_density(level, sigma, truth.values))
    # NaN equals NaN here, so the density must be missing exactly where the truth is.
    np.testing.assert_allclose(logp.values, expected, rtol=0, atol=atol)


@pytest.mark.parametrize("bad", [3.7, np.inf])
def test_non_whole_truth_for_an_integer_forecast_raises(bad):
    *inputs, _ = _level_inputs()
    poisson_model = _level_model(lambda mu, sigma: pm.Poisson.dist(pt.exp(mu)))
    with pytest.raises(ValueError, match="whole numbers"):
        _predictions(poisson_model, *inputs, truth=[0.0, 1.0, bad])


SERIES = ["north", "south", "west"]
PANEL_WEEKS = pd.date_range("2026-01-04", periods=7, freq="W-SUN", tz="Europe/Amsterdam")


def _panel_model(covariates, data=None):
    """Constant level and noise scale per series, Normal noise. The series dim
    is the data's second dim, whatever its name."""
    h = Horizon.from_data(covariates, data)
    series_dim = h.data.dims[1]
    level = pm.Normal("level", dims=series_dim)
    sigma = pm.HalfNormal("sigma", dims=series_dim)
    predict(
        h,
        lambda loc: pm.Normal.dist(loc, sigma),
        pt.broadcast_to(level, (h.duration, h.data.sizes[series_dim])),
    )


def _panel_inputs():
    """``(data, covariates, posterior, truth)`` for ``_panel_model``: three series,
    four observed and three forecast weeks, one chain of four draws, truth in
    ``SERIES`` order."""
    data = xr.DataArray(
        np.zeros((4, 3)),
        dims=("time", "series"),
        coords={"time": PANEL_WEEKS[:4], "series": SERIES},
    )
    covariates = xr.DataArray(
        np.zeros((7, 0)), dims=("time", "covariate"), coords={"time": PANEL_WEEKS}
    )
    posterior = xr.Dataset(
        {
            "level": (
                ("chain", "draw", "series"),
                [[[1.0, 10.0, -5.0], [1.5, 9.0, -4.0], [0.5, 11.0, -6.0], [1.2, 10.5, -5.5]]],
            ),
            "sigma": (
                ("chain", "draw", "series"),
                [[[0.5, 2.0, 1.0], [0.7, 1.5, 0.8], [0.4, 2.5, 1.2], [0.6, 1.8, 0.9]]],
            ),
        },
        coords={"chain": [0], "draw": [0, 1, 2, 3], "series": SERIES},
    )
    truth = xr.DataArray(
        [[1.1, 9.5, -5.2], [0.8, 12.0, -4.1], [1.6, 10.2, -6.3]],
        dims=("time_future", "series"),
        coords={"time_future": PANEL_WEEKS[4:], "series": SERIES},
    )
    return data, covariates, posterior, truth


def _panel_log_density(posterior, truth):
    """SciPy's Normal log density of ``truth`` (in ``SERIES`` order) for each draw."""
    level = posterior["level"].values[:, :, None, :]
    sigma = posterior["sigma"].values[:, :, None, :]
    return stats.norm.logpdf(truth.values, level, sigma)


def test_panel_truth_is_matched_to_the_forecast_by_label():
    # The truth has its series and steps reordered and its dims transposed,
    # and its dates are the model's timezone-aware dates written in UTC.
    data, covariates, posterior, truth = _panel_inputs()
    utc_dates = truth.get_index("time_future").tz_convert("UTC")
    shuffled = truth.assign_coords(time_future=utc_dates).transpose()
    shuffled = shuffled.isel(series=[2, 0, 1], time_future=[1, 2, 0])
    logp = _predictions(_panel_model, data, covariates, posterior, truth=shuffled)["forecast_logp"]
    assert logp.dims == ("chain", "draw", "time_future", "series")
    assert list(logp["series"].values) == SERIES
    assert logp.get_index("time_future").equals(PANEL_WEEKS[4:])
    expected = _panel_log_density(posterior, truth)
    np.testing.assert_allclose(logp.values, expected, rtol=0, atol=1e-12)


def _normal_level_model():
    return _level_model(lambda mu, sigma: pm.Normal.dist(mu, sigma))


def test_series_truth_with_the_labels_of_training_rows_raises():
    *inputs, _ = _level_inputs()
    truth = pd.Series([0.0, 2.0, 1.0], index=[1, 2, 3])
    with pytest.raises(ValueError, match="must match along 'time_future'"):
        _predictions(_normal_level_model(), *inputs, truth=truth)


def test_series_truth_in_another_order_is_matched_by_label():
    *inputs, _ = _level_inputs()
    labels = [6, 5, 4]
    series = pd.Series([1.0, 2.0, 0.0], index=labels)
    labeled = xr.DataArray([1.0, 2.0, 0.0], dims="time_future", coords={"time_future": labels})
    from_series = _predictions(_normal_level_model(), *inputs, truth=series)
    from_labeled = _predictions(_normal_level_model(), *inputs, truth=labeled)
    xr.testing.assert_identical(from_series["forecast_logp"], from_labeled["forecast_logp"])


def test_dataframe_truth_is_matched_to_the_forecast_by_label():
    # The rows and the columns are in another order than the model's.
    data, covariates, posterior, truth = _panel_inputs()
    frame = pd.DataFrame(truth.values, index=PANEL_WEEKS[4:], columns=SERIES)
    frame = frame.iloc[[2, 0, 1]][["west", "north", "south"]]
    logp = _predictions(_panel_model, data, covariates, posterior, truth=frame)["forecast_logp"]
    expected = _panel_log_density(posterior, truth)
    np.testing.assert_allclose(logp.values, expected, rtol=0, atol=1e-12)


def test_dataframe_truth_for_a_series_dim_with_another_name_raises():
    # The columns of a DataFrame become "series"; a model whose series dim has
    # another name needs a DataArray truth.
    data, covariates, posterior, truth = _panel_inputs()
    inputs = (data.rename(series="region"), covariates, posterior.rename(series="region"))
    frame = pd.DataFrame(truth.values, index=PANEL_WEEKS[4:], columns=SERIES)
    expected = r"\('time_future', 'series'\) must be the forecast dims \('time_future', 'region'\)"
    with pytest.raises(ValueError, match=expected):
        _predictions(_panel_model, *inputs, truth=frame)


class HandBuiltPosteriorForecaster(BaseForecaster):
    """The ``forecast`` method that ``Forecaster``, ``HMCForecaster`` and
    ``PathfinderForecaster`` share, with no fit: each call passes a hand-built
    ``posterior=``."""

    def _fit(self, random_seed):
        pass

    def _draw_posterior(self, num_samples, random_seed=None):
        raise AssertionError("posterior= is given, so no posterior is drawn")


def test_forecaster_method_scores_truth_under_an_explicit_posterior():
    data, covariates, posterior, truth = _panel_inputs()
    forecaster = HandBuiltPosteriorForecaster(_panel_model, data, covariates.isel(time=slice(4)))
    tree = forecaster.forecast(covariates, posterior=posterior, truth=truth, random_seed=SEED)
    logp = tree["predictions"]["forecast_logp"]
    assert list(logp["series"].values) == SERIES
    expected = _panel_log_density(posterior, truth)
    np.testing.assert_allclose(logp.values, expected, rtol=0, atol=1e-12)


def _random_walk_inputs():
    """``(data, covariates, posterior, truth)`` for ``random_walk_model``: eight
    observed and three forecast steps, one chain of four draws."""
    data, covariates = make_random_walk_data(8, 3)
    rng = np.random.default_rng(SEED)
    posterior = xr.Dataset(
        {
            "drift_loc": (("chain", "draw"), [[0.10, 0.12, 0.14, 0.11]]),
            "drift": (("chain", "draw", "time"), rng.normal(0.12, 0.02, (1, 4, 8))),
            "sigma": (("chain", "draw"), [[0.05, 0.08, 0.06, 0.07]]),
        },
        coords={"chain": [0], "draw": [0, 1, 2, 3], "time": data["time"].values},
    )
    future_times = covariates["time"].values[8:]
    truth = xr.DataArray([1.1, 1.2, 1.3], dims="time_future", coords={"time_future": future_times})
    return data, covariates, posterior, truth


def _random_walk_volatility_model(covariates, data=None):
    """Random-walk log noise scale and random-walk level: two per-step latents,
    so two future latents, one of them in the noise scale. The noise-scale
    latent is registered first."""
    h = Horizon.from_data(covariates, data)
    log_sigma = -2.0 + pt.cumsum(innovations(h, "log_sigma_step", pm.Normal.dist(0.0, 0.2)))
    level = pt.cumsum(innovations(h, "drift", pm.Normal.dist(0.1, 0.05)))
    sigma = pt.exp(log_sigma)
    pm.Normal("obs", level[: h.t_obs], sigma[: h.t_obs], observed=h.data.values, dims="time")
    if h.future:
        pm.Normal("forecast", level[h.t_obs :], sigma[h.t_obs :], dims="time_future")


def _random_walk_volatility_posterior(data):
    """Hand-built posterior for ``_random_walk_volatility_model``: one chain of four draws."""
    rng = np.random.default_rng(SEED)
    shape = (1, 4, data.sizes["time"])
    return xr.Dataset(
        {
            "drift": (("chain", "draw", "time"), rng.normal(0.1, 0.05, shape)),
            "log_sigma_step": (("chain", "draw", "time"), rng.normal(0.0, 0.2, shape)),
        },
        coords={"chain": [0], "draw": [0, 1, 2, 3], "time": data["time"].values},
    )


_VOLATILITY_VARIABLES = ["forecast", "log_sigma_step_future", "drift_future"]


@pytest.mark.parametrize(
    ("var_names", "scored_names"),
    [
        pytest.param(None, None, id="default-variables"),
        pytest.param(
            _VOLATILITY_VARIABLES,
            [*_VOLATILITY_VARIABLES, "forecast_logp"],
            id="future-latents-forecast-logp-last",
        ),
        pytest.param(
            _VOLATILITY_VARIABLES,
            _VOLATILITY_VARIABLES,
            id="future-latents-without-forecast-logp",
        ),
    ],
)
def test_truth_leaves_forecast_draws_unchanged_with_several_future_latents(var_names, scored_names):
    data, covariates, _, truth = _random_walk_inputs()
    inputs = (data, covariates, _random_walk_volatility_posterior(data))
    plain = _predictions(_random_walk_volatility_model, *inputs, var_names=var_names)
    scored = _predictions(
        _random_walk_volatility_model, *inputs, var_names=scored_names, truth=truth
    )
    assert set(scored.data_vars) == {*plain.data_vars, "forecast_logp"}
    for name in plain.data_vars:
        xr.testing.assert_identical(scored[name], plain[name])


def test_future_latents_are_shared_with_the_forecast():
    # The density of each draw is conditional on that draw's own future latents,
    # which the recorded noise-free predictor ``mu_future`` exposes.
    data, covariates, posterior, truth = _random_walk_inputs()
    pred = _predictions(random_walk_model, data, covariates, posterior, truth=truth)
    sigma = posterior["sigma"].values[..., None]
    expected = stats.norm.logpdf(truth.values, pred["mu_future"].values, sigma)
    np.testing.assert_allclose(pred["forecast_logp"].values, expected, rtol=0, atol=1e-12)


def _with_a_week_added(truth):
    """``truth`` with its first step repeated one week after its last step."""
    next_week = truth.get_index("time_future")[-1:] + pd.Timedelta(weeks=1)
    return xr.concat(
        [truth, truth.isel(time_future=[0]).assign_coords(time_future=next_week)], "time_future"
    )


@pytest.mark.parametrize(
    "make_truth",
    [
        pytest.param(lambda t: t.rename(time_future="time"), id="renamed-dim"),
        pytest.param(_with_a_week_added, id="extra-step"),
        pytest.param(
            lambda t: t.assign_coords(series=["north", "south", "east"]), id="other-series"
        ),
        pytest.param(
            lambda t: t.assign_coords(series=["north", "north", "west"]), id="duplicate-series"
        ),
        pytest.param(lambda t: t.values[:, 0], id="unlabeled-one-series"),
    ],
)
def test_truth_that_does_not_cover_the_forecast_exactly_raises(make_truth):
    *inputs, truth = _panel_inputs()
    with pytest.raises(ValueError, match="truth"):
        _predictions(_panel_model, *inputs, truth=make_truth(truth))


class TestVarNames:
    def test_truth_adds_forecast_logp_to_your_own_var_names(self):
        *inputs, truth = _random_walk_inputs()
        pred = _predictions(random_walk_model, *inputs, var_names=["forecast"], truth=truth)
        assert set(pred.data_vars) == {"forecast", "forecast_logp"}

    def test_forecast_logp_in_var_names_without_truth_raises(self):
        *inputs, _ = _random_walk_inputs()
        with pytest.raises(ValueError, match="truth"):
            _predictions(random_walk_model, *inputs, var_names=["forecast", "forecast_logp"])


def _ssoe_model(covariates, data=None):
    """Identity SSOE recursion: ``forecast`` is a Deterministic of the recursion."""
    h = Horizon.from_data(covariates, data)
    sigma = pm.HalfNormal("sigma")
    result = ssoe(
        h,
        "eps",
        None,
        0.0,
        lambda state, x: state,
        lambda state, y, error, x: y,
        pm.Normal.dist(0.0, sigma),
    )
    pm.Normal("obs", result.mu, sigma, observed=h.data.values, dims="time")
    if h.future:
        pm.Deterministic("forecast", result.y_future, dims="time_future")


def _forecast_without_dims_model(covariates, data=None):
    """A Normal model whose ``forecast`` random variable has a shape but no dims."""
    h = Horizon.from_data(covariates, data)
    level = pm.Normal("level")
    sigma = pm.HalfNormal("sigma")
    pm.Normal("obs", level, sigma, observed=h.data.values, dims="time")
    if h.future:
        pm.Normal("forecast", level, sigma, shape=h.future)


def _wrapped_scale_model(covariates, data=None):
    """``forecast`` is a model random variable whose scale is a Deterministic that
    wraps an unnamed HalfNormal, a random variable from outside the model."""
    h = Horizon.from_data(covariates, data)
    level = pm.Normal("level")
    sigma = pm.Deterministic("sigma", pm.HalfNormal.dist(1.0))
    pm.Normal("obs", level, sigma, observed=h.data.values, dims="time")
    if h.future:
        pm.Normal("forecast", level, sigma, dims="time_future")


def _mvn_model(covariates, data=None):
    """Constant level with noise correlated over time (a squared-exponential kernel)."""
    h = Horizon.from_data(covariates, data)
    level = pm.Normal("level")
    t = np.arange(h.duration)
    cov = np.exp(-0.5 * (t[:, None] - t[None, :]) ** 2 / 9.0)
    predict_mvn(h, level * pt.ones(h.duration), cov)


def _forecast_logp_named_model(covariates, data=None):
    """A Normal model that registers a variable of its own named ``forecast_logp``."""
    h = Horizon.from_data(covariates, data)
    level = pm.Normal("level")
    sigma = pm.HalfNormal("sigma")
    pm.Deterministic("forecast_logp", level)
    predict(h, lambda mu: pm.Normal.dist(mu, sigma), level * pt.ones(h.duration))


def _normal_draws(mu, sigma, rng=None, size=None):
    return rng.normal(mu, sigma, size=size)


def _normal_graph(mu, sigma, size):
    return pm.Normal.dist(mu, sigma, size=size)


@pytest.mark.parametrize(
    ("model_fn", "rule"),
    [
        pytest.param(_ssoe_model, "not a random variable of the model", id="ssoe"),
        pytest.param(
            _forecast_without_dims_model, "registered without dims", id="forecast-without-dims"
        ),
        pytest.param(
            _level_model(lambda mu, sigma: pm.CustomDist.dist(mu, sigma, random=_normal_draws)),
            "cannot be computed",
            id="random-only-custom-dist",
        ),
        pytest.param(
            _level_model(
                lambda mu, sigma: pm.Censored.dist(pm.Normal.dist(mu, sigma), lower=None, upper=2.5)
            ),
            "random variables from outside the model",
            id="censored",
        ),
        pytest.param(
            _level_model(lambda mu, sigma: pm.CustomDist.dist(mu, sigma, dist=_normal_graph)),
            "random variables from outside the model",
            id="custom-dist-from-a-graph",
        ),
        pytest.param(
            _wrapped_scale_model,
            "random variables from outside the model",
            id="deterministic-wrapping-a-random-variable",
        ),
        pytest.param(_mvn_model, r"joint over its dims \('time_future',\)", id="predict-mvn"),
        pytest.param(
            _forecast_logp_named_model,
            "already has a variable named 'forecast_logp'",
            id="forecast-logp-name-taken",
        ),
    ],
)
def test_model_the_log_score_cannot_handle_is_rejected_before_sampling(model_fn, rule, monkeypatch):
    def sampling_started(*args, **kwargs):
        raise AssertionError("predictive sampling started")

    monkeypatch.setattr(pm, "sample_posterior_predictive", sampling_started)
    *inputs, truth = _level_inputs()
    with pytest.raises(ValueError, match=rule):
        _predictions(model_fn, *inputs, truth=truth)


def test_a_random_variable_read_only_for_its_shape_is_not_outside_the_model():
    # PyMC 5.28 keeps a mixture component in the logp graph only through its
    # shape; reading a shape does not draw the variable, so it is not reported.
    with pm.Model() as model:
        level = pm.Normal("level")
    component = pm.Poisson.dist(pt.exp(level), size=3)
    assert unregistered_random_variables([pt.ones(component.shape) * level], model) == []
    assert unregistered_random_variables([component + level], model) == [component]
