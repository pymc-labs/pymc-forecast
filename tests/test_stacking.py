import itertools
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import stats
from scipy.optimize import minimize
from scipy.special import logsumexp

from pymc_forecast.evaluate import BacktestResult, backtest
from pymc_forecast.stacking import (
    crps_stacking_weights,
    log_score,
    mixture_crps,
    mixture_crps_terms,
    stack_forecasts,
    stacking_cells,
    stacking_weights,
)

DATES = pd.date_range("2025-01-06", periods=30, freq="W-MON")


def model_weights(values, models, *dims: str) -> xr.DataArray:
    """Weights with ``model`` as the last dim, after the dims ``dims``."""
    return xr.DataArray(values, dims=(*dims, "model"), coords={"model": list(models)})


def normal_draws(num_draws: int, num_cells: int, shifts, scales=None) -> xr.DataArray:
    """Draws on ``(sample, cell, model)``: model ``k`` is Normal(shifts[k], scales[k])."""
    shifts = np.asarray(shifts, dtype=float)
    scales = np.ones_like(shifts) if scales is None else np.asarray(scales)
    noise = np.random.default_rng(0).normal(size=(num_draws, num_cells, shifts.size))
    return xr.DataArray(
        shifts + scales * noise,
        dims=("sample", "cell", "model"),
        coords={"cell": np.arange(num_cells), "model": list("abc"[: shifts.size])},
    )


def normal_truth(num_cells: int) -> xr.DataArray:
    values = np.random.default_rng(1).normal(size=num_cells)
    return xr.DataArray(values, dims="cell", coords={"cell": np.arange(num_cells)})


def averaged_terms(shifts, scales) -> xr.Dataset:
    """The CRPS terms of Normal models on 300 cells, averaged over the cells."""
    return mixture_crps_terms(normal_draws(200, 300, shifts, scales), normal_truth(300)).mean(
        "cell"
    )


def window_result(
    t1: int, *, horizon=3, shift=0.0, num_draws=8, seed=0, logp=True, dates=DATES
) -> BacktestResult:
    """One window of a backtest of a Normal(shift, 1) forecast of two white-noise series.

    The density of the truth is the same under every draw, as for a model
    without latents on the forecast horizon.
    """
    coords = {"time_future": dates[t1 : t1 + horizon], "series": ["north", "south"]}
    truth = xr.DataArray(
        np.random.default_rng(t1).normal(size=(horizon, 2)),
        dims=("time_future", "series"),
        coords=coords,
    )
    draws = shift + np.random.default_rng([seed, t1]).normal(size=(2, num_draws // 2, horizon, 2))
    dims = ("chain", "draw", *truth.dims)
    density = np.broadcast_to(stats.norm.logpdf(truth.values, loc=shift), draws.shape).copy()
    return BacktestResult(
        t0=0,
        t1=t1,
        t2=t1 + horizon,
        num_samples=num_draws,
        train_walltime=0.0,
        test_walltime=0.0,
        metrics={},
        prediction=xr.DataArray(draws, dims=dims, coords=coords),
        forecast_logp=xr.DataArray(density, dims=dims, coords=coords) if logp else None,
        truth=truth,
    )


def model_results(shift=0.0, *, origins=(10, 13, 16), **kwargs) -> list[BacktestResult]:
    return [window_result(t1, shift=shift, **kwargs) for t1 in origins]


def two_models() -> dict[str, list[BacktestResult]]:
    return {"good": model_results(), "shifted": model_results(2.0, seed=1)}


@pytest.fixture(scope="module")
def cells() -> xr.Dataset:
    return stacking_cells(two_models())


@pytest.fixture(scope="module")
def terms(cells) -> xr.Dataset:
    return mixture_crps_terms(cells["draws"], cells["truth"])


class TestMixtureCrpsTerms:
    def test_matches_brute_force_over_the_two_halves(self):
        draws = normal_draws(20, 6, [0.0, 0.5, -0.7], [1.0, 2.0, 0.5])
        truth = normal_truth(6)
        terms = mixture_crps_terms(draws, truth)

        def cross(u, v):
            return np.abs(u[:, None] - v[None, :]).mean(axis=(0, 1))

        first, second = draws.values[:10], draws.values[10:]
        expected = np.stack(
            [
                np.stack(
                    [
                        0.5
                        * (
                            cross(first[..., k], second[..., other])
                            + cross(first[..., other], second[..., k])
                        )
                        for other in range(3)
                    ],
                    axis=-1,
                )
                for k in range(3)
            ],
            axis=-2,
        )
        assert terms["b"].dims == ("cell", "model", "model_other")
        assert list(terms["model_other"].values) == ["a", "b", "c"]
        np.testing.assert_allclose(terms["b"], expected, rtol=1e-12)
        absolute_error = np.abs(draws.values - truth.values[:, None]).mean(axis=0)
        np.testing.assert_allclose(terms["a"], absolute_error, rtol=1e-12)

    @pytest.mark.parametrize("missing", ["truth", "draw"])
    def test_missing_value_blanks_the_cell_for_every_model(self, missing):
        draws, truth = normal_draws(20, 6, [0.0, 1.0]), normal_truth(6)
        if missing == "truth":
            truth[2] = np.nan
        else:
            draws[17, 2, 1] = np.nan  # one draw of one model
        terms = mixture_crps_terms(draws, truth)
        for term in (terms["a"].values, terms["b"].values):
            assert np.isnan(term[2]).all()
            assert np.isfinite(np.delete(term, 2, axis=0)).all()

    def test_odd_draw_count_drops_the_last_draw_from_b_only(self):
        draws, truth = normal_draws(21, 4, [0.0, 1.0]), normal_truth(4)
        odd = mixture_crps_terms(draws, truth)
        even = mixture_crps_terms(draws.isel(sample=slice(0, 20)), truth)
        np.testing.assert_array_equal(odd["b"], even["b"])
        assert not np.allclose(odd["a"], even["a"])

    def test_fewer_than_four_draws_raise(self):
        with pytest.raises(ValueError, match="at least 4 draws, got 3"):
            mixture_crps_terms(normal_draws(3, 2, [0.0, 1.0]), normal_truth(2))

    def test_draws_without_model_labels_get_positions(self):
        """On both model dims, so a later selection along ``model`` reaches ``model_other``."""
        draws = normal_draws(20, 4, [0.0, 1.0]).drop_vars("model")
        terms = mixture_crps_terms(draws, normal_truth(4))
        assert list(terms.indexes["model"]) == [0, 1]
        assert list(terms.indexes["model_other"]) == [0, 1]

    def test_draws_on_other_dims_than_the_truth_raise(self):
        draws = normal_draws(20, 4, [0.0, 1.0]).expand_dims(extra=2)
        with pytest.raises(ValueError, match="of truth"):
            mixture_crps_terms(draws, normal_truth(4))


@pytest.fixture(scope="module")
def three() -> xr.Dataset:
    """The CRPS terms of three Normal models on six cells."""
    return mixture_crps_terms(normal_draws(40, 6, [0.0, 0.5, -0.7]), normal_truth(6))


class TestMixtureCrps:
    def test_one_hot_weights_give_the_score_of_that_model(self, three):
        one_hot = three["model"] == "b"  # a boolean mask is a weight vector
        expected = three["a"].sel(model="b") - 0.5 * three["b"].sel(model="b", model_other="b")
        np.testing.assert_allclose(mixture_crps(three["a"], three["b"], one_hot), expected)

    def test_extra_weight_dim_stays_in_the_result(self, three):
        values = np.array([[1 / 3, 1 / 3, 1 / 3], [0.5, 0.5, 0.0]])
        weights = model_weights(values, "abc", "forecast")
        scores = mixture_crps(three["a"], three["b"], weights)
        expected = np.einsum("ck,fk->cf", three["a"].values, values) - 0.5 * np.einsum(
            "fk,ckl,fl->cf", values, three["b"].values, values
        )
        np.testing.assert_allclose(scores.transpose("cell", "forecast"), expected, rtol=1e-12)

    def test_selected_models_give_the_score_of_those_models(self):
        """``sel(model=...)`` leaves ``model_other`` as it was; the function makes it follow."""
        draws, truth = normal_draws(40, 6, [0.0, 0.5, -0.7]), normal_truth(6)
        names = ["c", "a"]
        weights = model_weights([0.3, 0.7], names)
        selected = mixture_crps_terms(draws, truth).sel(model=names)
        direct = mixture_crps_terms(draws.sel(model=names), truth)
        np.testing.assert_allclose(
            mixture_crps(selected["a"], selected["b"], weights),
            mixture_crps(direct["a"], direct["b"], weights),
            rtol=1e-12,
        )

    @pytest.mark.parametrize("values", [[0.5, 0.6, -0.1], [0.5, 0.3, 0.1], [0.5, 0.5, np.nan]])
    def test_weights_off_the_simplex_raise(self, three, values):
        with pytest.raises(ValueError, match="sum to one"):
            mixture_crps(three["a"], three["b"], model_weights(values, "abc"))


def simplex_grid(models, steps: int = 200) -> xr.DataArray:
    """Every weight vector with entries that are multiples of ``1 / steps``."""
    counts = itertools.product(range(steps + 1), repeat=len(models))
    points = [point for point in counts if sum(point) == steps]
    return model_weights(np.asarray(points) / steps, models, "point")


# Along this pair the objective is concave, so the best point is all the weight on one model.
NOT_CONVEX = xr.Dataset(
    {"a": ("model", [1.0, 1.2]), "b": (("model", "model_other"), [[1.0, 0.4], [0.4, 1.0]])},
    coords={"model": ["a", "b"], "model_other": ["a", "b"]},
)
TERMS = {
    "two models": lambda: averaged_terms([0.5, 0.0], [0.6, 1.5]),
    "three models": lambda: averaged_terms([0.5, 0.0, -0.7], [0.6, 1.5, 1.0]),
    "not convex": lambda: NOT_CONVEX,
}


class TestCrpsStackingWeights:
    @pytest.mark.parametrize("case", TERMS)
    def test_matches_a_grid_search(self, case):
        terms = TERMS[case]()
        a, b = terms["a"], terms["b"]
        solution = crps_stacking_weights(a, b)
        weights = solution["weights"]
        assert solution["gap"] <= 1e-6
        assert weights.sum() == pytest.approx(1.0, rel=1e-12)
        assert (weights >= 0).all()
        grid_best = mixture_crps(a, b, simplex_grid(terms["model"].values)).min()
        equal = mixture_crps(a, b, xr.full_like(a, 1 / a.size))
        assert mixture_crps(a, b, weights) <= grid_best + 1e-6 * equal

    def test_unit_of_the_data_does_not_matter(self):
        """``tol`` is a fraction of the best single CRPS, so the loop stops at the same score."""
        terms = TERMS["three models"]()
        a, b = terms["a"], terms["b"]
        reference = float(mixture_crps(a, b, crps_stacking_weights(a, b)["weights"]))
        for factor in (1e-6, 1e6):
            solution = crps_stacking_weights(a * factor, b * factor)
            assert solution["gap"] <= 1e-6
            assert mixture_crps(a, b, solution["weights"]) == pytest.approx(reference, rel=2e-6)

    def test_weights_follow_the_model_labels_of_selected_terms(self):
        """``sel(model=...)`` moves the rows of ``b`` and not its columns."""
        terms = TERMS["three models"]()
        a, b = terms["a"], terms["b"]
        reference = float(mixture_crps(a, b, crps_stacking_weights(a, b)["weights"]))
        moved = terms.sel(model=["c", "a", "b"])
        weights = crps_stacking_weights(moved["a"], moved["b"])["weights"]
        assert list(weights["model"].values) == ["c", "a", "b"]
        score = mixture_crps(a, b, weights.sel(model=["a", "b", "c"]))
        assert score == pytest.approx(reference, rel=2e-6)

    def test_missing_terms_give_missing_weights(self):
        a = NOT_CONVEX["a"].where(NOT_CONVEX["model"] == "a")
        solution = crps_stacking_weights(a, NOT_CONVEX["b"])
        assert solution["weights"].isnull().all()

    def test_terms_that_are_not_averaged_raise(self, terms):
        with pytest.raises(ValueError, match="take the mean of the terms"):
            crps_stacking_weights(terms["a"], terms["b"])


def model_positions(num_paths: int, num_steps: int, num_models: int) -> xr.DataArray:
    """Draws whose value is the position of their model, so a stacked value names its model."""
    values = np.arange(num_models, dtype=np.int8)
    return xr.DataArray(
        np.broadcast_to(values, (num_paths, 3, num_steps, num_models)),
        dims=("sample", "window", "step", "model"),
        coords={"step": np.arange(1, num_steps + 1), "model": list("abcd"[:num_models])},
    )


class TestStackForecasts:
    @pytest.mark.parametrize("model", [0, 2])
    def test_one_hot_weights_select_that_model(self, model):
        draws = model_positions(50, 2, 3)
        stacked = stack_forecasts(draws, draws["model"] == "abc"[model], random_seed=0)
        assert stacked.dims == ("sample", "window", "step")
        assert stacked.dtype == np.int8
        assert (stacked == model).all()

    def test_paths_are_whole_and_shares_stratified(self):
        num_paths = 200
        draws = model_positions(num_paths, 5, 4)
        weights = model_weights([0.23, 0.0, 0.41, 0.36], "abcd")
        stacked = stack_forecasts(draws, weights, random_seed=0)
        chosen = stacked.isel(window=0, step=0)
        assert (stacked == chosen).all()  # every path comes from one model
        share = (chosen.values[:, None] <= np.arange(4)).mean(axis=0)
        assert np.abs(share - np.cumsum(weights.values)).max() <= 1 / num_paths + 1e-12
        assert (np.diff(chosen.values) < 0).any()  # the models are not sorted along sample
        xr.testing.assert_identical(stack_forecasts(draws, weights, random_seed=0), stacked)
        assert not stack_forecasts(draws, weights, random_seed=1).equals(stacked)

    def test_weights_by_step_choose_a_model_for_each_step(self):
        draws = model_positions(50, 2, 2)
        weights = model_weights(np.eye(2), "ab", "step").assign_coords(step=draws["step"])
        stacked = stack_forecasts(draws, weights, random_seed=0)
        assert (stacked.sel(step=1) == 0).all()
        assert (stacked.sel(step=2) == 1).all()

    def test_last_model_of_weight_zero_gets_no_path(self):
        """Also when the float32 weights sum to less than one and a path has a larger number."""
        weights = model_weights(np.array([0.9997, 0.0], dtype=np.float32), "ab")
        stacked = stack_forecasts(model_positions(10_000, 1, 2), weights, random_seed=0)
        assert (stacked == 0).all()

    def test_weight_dim_that_the_draws_lack_raises(self):
        weights = model_weights(np.full((2, 2), 0.5), "ab", "forecast")
        with pytest.raises(ValueError, match="weights has the dims"):
            stack_forecasts(model_positions(50, 2, 2), weights)

    def test_draws_without_a_sample_dim_raise(self):
        draws = model_positions(50, 2, 2).isel(sample=0)
        with pytest.raises(ValueError, match="sample dim"):
            stack_forecasts(draws, model_weights([0.5, 0.5], "ab"))


class TestLogScore:
    def test_is_the_log_of_the_weighted_density(self):
        values = [[0.0, -800.0], [-1.0, -2.0], [-np.inf, -np.inf], [-np.inf, -3.0]]
        log_density = model_weights(values, "ab", "cell")
        weights = model_weights([[0.0, 1.0], [0.25, 0.75]], "ab", "forecast")
        expected = [
            # all the weight on the second model: its log density, also where it is very low
            [-800.0, -2.0, -np.inf, -3.0],
            [
                np.log(0.25),
                np.log(0.25 * np.exp(-1) + 0.75 * np.exp(-2)),
                -np.inf,
                np.log(0.75) - 3,
            ],
        ]
        scores = log_score(log_density, weights).transpose("forecast", "cell")
        np.testing.assert_allclose(scores, expected, rtol=1e-12)


def normal_log_density(case: str) -> xr.DataArray:
    """Log densities on ``(cell, model)`` of unit Normals at separated or shared means."""
    means = {
        "interior": [-1.0, 0.0, 1.0],
        "boundary": [0.0, 0.1, 3.0],
        "one far worse": [-0.5, 0.5, 40.0],
        "very low": [-1.0, 0.0, 1.0],
    }[case]
    truth = np.random.default_rng(0).normal(size=(300, 1))
    values = stats.norm.logpdf(truth, loc=means) - (26_000.0 if case == "very low" else 0.0)
    return model_weights(values, "abc", "cell").assign_coords(cell=np.arange(300))


class TestStackingWeights:
    @pytest.mark.parametrize("case", ["interior", "boundary", "one far worse", "very low"])
    def test_reaches_the_score_of_a_scipy_reference(self, case):
        """The mean of ``log_score`` is the objective, and the gap bounds the distance to it."""
        log_density = normal_log_density(case)
        # The plain fixed-point update needs hundreds of iterations on these cases.
        solution = stacking_weights(log_density, max_iter=100)
        weights, gap = solution["weights"], float(solution["gap"])
        assert weights.values.flags.writeable
        assert weights.sum() == pytest.approx(1.0, rel=1e-12)
        assert (weights >= 0).all()
        assert -1e-12 <= gap <= 1e-6
        reference = minimize(
            lambda w: -logsumexp(log_density.values, b=w, axis=-1).mean(),
            np.full(3, 1 / 3),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * 3,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
            options={"ftol": 1e-12, "maxiter": 500},
        )
        score = float(log_score(log_density, weights).mean())
        assert -reference.fun - gap - 1e-9 <= score <= -reference.fun + 1e-4

    def test_zero_cell_weights_equal_dropped_cells(self):
        """One weight per window applies to every step, also where a dropped cell is missing."""
        values = normal_log_density("interior").values.reshape(30, 10, 3)
        log_density = model_weights(values, "abc", "window", "step")
        log_density = log_density.assign_coords(window=np.arange(30))
        keep = log_density["window"] % 3 != 0
        dropped = stacking_weights(log_density.isel(window=keep.values))
        for cells in (log_density, log_density.where(keep)):
            kept = stacking_weights(cells, cell_weights=keep)
            np.testing.assert_allclose(kept["weights"], dropped["weights"], atol=1e-12)
            np.testing.assert_allclose(kept["gap"], dropped["gap"], atol=1e-12)

    @pytest.mark.parametrize(
        "case",
        ["missing value", "no density", "zero cell weights", "negative cell weight", "no cell"],
    )
    def test_input_without_an_answer_gives_missing_weights(self, case):
        log_density = normal_log_density("interior")
        cell_weights = xr.ones_like(log_density.isel(model=0, drop=True))
        if case == "missing value":
            log_density[3, 1] = np.nan
        elif case == "no density":
            log_density[3] = -np.inf
        elif case == "zero cell weights":
            cell_weights[:] = 0.0
        elif case == "negative cell weight":
            cell_weights[:30] = -1.0
        else:
            log_density, cell_weights = log_density.isel(cell=[]), cell_weights.isel(cell=[])
        solution = stacking_weights(log_density, cell_weights=cell_weights)
        assert solution["weights"].isnull().all()
        assert np.isnan(solution["gap"])

    def test_zero_density_under_one_model_keeps_the_weights(self):
        log_density = normal_log_density("interior")
        log_density[3, 1] = -np.inf
        assert np.isfinite(stacking_weights(log_density)["weights"]).all()


CELL_DIMS = ["window", "step", "series"]


def other_windows(array: xr.DataArray) -> xr.DataArray:
    return array.assign_coords(window=array["window"] + 1)


def equal_weights(cells: xr.Dataset) -> xr.DataArray:
    return model_weights([0.5, 0.5], cells["model"].values)


# Each call has one input on other labels than the cells: other windows or another model.
MISALIGNED = {
    "mixture_crps_terms": lambda cells, terms: mixture_crps_terms(
        cells["draws"], other_windows(cells["truth"])
    ),
    "mixture_crps": lambda cells, terms: mixture_crps(
        terms["a"], terms["b"], model_weights([0.5, 0.5], ["good", "other"])
    ),
    "stack_forecasts": lambda cells, terms: stack_forecasts(
        cells["draws"], other_windows(equal_weights(cells).expand_dims(window=cells["window"]))
    ),
    "log_score": lambda cells, terms: log_score(
        cells["log_density"], model_weights([0.5, 0.5], ["good", "other"])
    ),
    "stacking_weights": lambda cells, terms: stacking_weights(
        cells["log_density"], cell_weights=other_windows(xr.ones_like(cells["t1"], dtype=float))
    ),
    "crps_stacking_weights": lambda cells, terms: crps_stacking_weights(
        terms["a"].mean(CELL_DIMS).isel(model=[1, 0]), terms["b"].mean(CELL_DIMS)
    ),
}
OFF_SIMPLEX = {
    "stack_forecasts": lambda cells, weights: stack_forecasts(cells["draws"], weights),
    "log_score": lambda cells, weights: log_score(cells["log_density"], weights),
}


class TestLabeledInputs:
    @pytest.mark.parametrize("function", MISALIGNED)
    def test_inputs_on_other_coordinates_raise(self, function, cells, terms):
        with pytest.raises(ValueError, match="exact"):
            MISALIGNED[function](cells, terms)

    @pytest.mark.parametrize("function", OFF_SIMPLEX)
    def test_weights_off_the_simplex_raise(self, function, cells):
        weights = model_weights([0.5, 0.2], cells["model"].values)
        with pytest.raises(ValueError, match="sum to one"):
            OFF_SIMPLEX[function](cells, weights)

    def test_dim_order_of_the_input_does_not_matter(self, cells, terms):
        moved = cells.transpose("model", "series", "step", "window", "sample")
        moved_terms = mixture_crps_terms(moved["draws"], cells["truth"])
        xr.testing.assert_allclose(moved_terms.transpose(*terms["b"].dims), terms)

        weights = model_weights(
            [[1.0, 0.0], [0.5, 0.5], [0.2, 0.8]], cells["model"].values, "window"
        )
        weights = weights.assign_coords(window=cells["window"])
        stacked = stack_forecasts(cells["draws"], weights, random_seed=0)
        moved_stacked = stack_forecasts(moved["draws"], weights.T, random_seed=0)
        xr.testing.assert_identical(moved_stacked.transpose(*stacked.dims), stacked)

        xr.testing.assert_allclose(
            stacking_weights(moved["log_density"]), stacking_weights(cells["log_density"])
        )


def reordered(result: BacktestResult) -> BacktestResult:
    """The result with its draws in another dim order and its series in another order."""

    def move(array):
        return array.transpose("chain", "series", "draw", "time_future").isel(series=[1, 0])

    return replace(
        result, prediction=move(result.prediction), forecast_logp=move(result.forecast_logp)
    )


def without_steps(result: BacktestResult) -> BacktestResult:
    """The result after a ``transform`` that totals the horizon."""
    return replace(
        result,
        prediction=result.prediction.sum("time_future"),
        truth=result.truth.sum("time_future"),
        forecast_logp=None,
    )


def shifted_truth(result: BacktestResult) -> BacktestResult:
    return replace(result, truth=result.truth + 1.0)


def one_series(result: BacktestResult) -> BacktestResult:
    """The result of a window that scored the first series only."""
    return replace(
        result,
        prediction=result.prediction.isel(series=[0]),
        truth=result.truth.isel(series=[0]),
    )


def named_model(result: BacktestResult) -> BacktestResult:
    """The result of a panel whose series dim is named ``model``."""
    names = {"series": "model"}
    return replace(
        result, prediction=result.prediction.rename(names), truth=result.truth.rename(names)
    )


UNSTACKABLE = {
    "no model": (lambda: {}, "results is empty"),
    "no window": (lambda: {"good": []}, "has no window"),
    "another number of windows": (
        lambda: {"good": model_results(), "other": model_results(origins=(10, 13))},
        "model 'other' has 2 windows",
    ),
    "other test blocks": (
        lambda: {"good": model_results(), "other": model_results(origins=(10, 13, 17))},
        r"model 'other', window 2: the test block \(t1, t2\) is \(17, 20\)",
    ),
    "blocks of unequal length": (
        lambda: {"good": [*model_results(origins=(10, 13)), window_result(16, horizon=2)]},
        "min_test_window=test_window",
    ),
    "blocks that overlap": (
        lambda: {"good": model_results(origins=(10, 12, 14))},
        "windows 0 and 1 overlap",
    ),
    "no kept prediction": (
        lambda: {"good": [replace(r, prediction=None) for r in model_results()]},
        "keep_predictions=True",
    ),
    "another truth": (
        lambda: {"good": model_results(), "other": [shifted_truth(r) for r in model_results()]},
        "model 'other', window 0 .*: the truth is not the truth of model 'good'",
    ),
    "another sample count": (
        lambda: {"good": model_results(), "other": model_results(num_draws=6)},
        "model 'other', window 0 .*: the draws have the shape",
    ),
    "a data dim named model": (
        lambda: {"good": [named_model(r) for r in model_results(logp=False)]},
        "rename",
    ),
    "a window of another shape": (
        lambda: {"good": [*model_results(origins=(10,)), one_series(window_result(13))]},
        "window 1: the truth has the dims",
    ),
    "a prediction on other dims": (
        lambda: {
            "good": [
                replace(r, prediction=r.prediction.expand_dims(extra=2)) for r in model_results()
            ]
        },
        "model 'good', window 0 .*: the prediction has the value dims",
    ),
}


class TestStackingCells:
    def test_values_and_coords(self, cells):
        results = two_models()
        assert cells["truth"].dims == ("window", "step", "series")
        assert cells["draws"].dims == ("sample", "window", "step", "series", "model")
        assert cells["log_density"].dims == ("window", "step", "series", "model")
        assert list(cells["model"].values) == ["good", "shifted"]
        assert list(cells["step"].values) == [1, 2, 3]
        assert list(cells["t1"].values) == [10, 13, 16]
        assert list(cells["t2"].values) == [13, 16, 19]
        assert cells["time_future"].dims == ("window", "step")
        np.testing.assert_array_equal(cells["time_future"], DATES[10:19].values.reshape(3, 3))

        window = results["shifted"][1]
        np.testing.assert_array_equal(cells["truth"].sel(window=1), window.truth)
        draws = window.prediction.stack(sample=("chain", "draw")).transpose("sample", ...)
        np.testing.assert_array_equal(cells["draws"].sel(window=1, model="shifted"), draws)

    def test_dim_and_label_order_do_not_matter(self, cells):
        moved = {name: [reordered(r) for r in rows] for name, rows in two_models().items()}
        xr.testing.assert_identical(stacking_cells(moved), cells)

    def test_dates_with_a_time_zone_keep_their_zone(self, cells):
        dates = DATES.tz_localize("Europe/Berlin")
        zoned = stacking_cells({"good": model_results(dates=dates)})
        assert zoned["time_future"].values[1, 0] == dates[13]
        np.testing.assert_array_equal(zoned["draws"], cells["draws"].sel(model=["good"]))

    def test_truth_without_time_future_has_no_step(self):
        totals = stacking_cells({"good": [without_steps(r) for r in model_results()]})
        assert totals["draws"].dims == ("sample", "window", "series", "model")
        assert "log_density" not in totals

    def test_densities_are_reduced_over_the_draws(self):
        rows = model_results()
        per_draw = rows[0].forecast_logp.copy()
        per_draw[..., 0, 0] = -np.inf
        per_draw[0, 0, 0, 0] = 0.0  # one of the eight draws carries the mean
        per_draw[..., 1, 0] = -np.inf  # no draw gives the truth any density
        per_draw[..., 2, 0] = np.nan
        rows[0] = replace(rows[0], forecast_logp=per_draw)
        cells = stacking_cells({"good": rows}).sel(window=0, model="good")
        north = cells.sel(series="north")
        np.testing.assert_allclose(north["log_density"], [np.log(1 / 8), -np.inf, np.nan])
        np.testing.assert_allclose(north["log_density_ess"], [1.0, 0.0, np.nan])
        # every draw gives the same density: the mean is that density, and every draw counts
        south = cells.sel(series="south")
        expected = stats.norm.logpdf(rows[0].truth.sel(series="south"))
        np.testing.assert_allclose(south["log_density"], expected)
        np.testing.assert_allclose(south["log_density_ess"], 8.0)

    def test_densities_are_left_out_when_a_model_has_none(self):
        results = {"good": model_results(), "closure": model_results(2.0, logp=False)}
        cells = stacking_cells(results)
        assert set(cells.data_vars) == {"truth", "draws"}

    @pytest.mark.parametrize("case", UNSTACKABLE)
    def test_results_that_do_not_stack_raise(self, case):
        build, message = UNSTACKABLE[case]
        with pytest.raises(ValueError, match=message):
            stacking_cells(build())


class NormalForecaster:
    """The forecaster protocol of ``backtest`` with ``truth``, and no model fit.

    Forecasts Normal(shift, 1) at every step, and records the log density of
    ``truth`` under it as ``forecast_logp``.
    """

    def __init__(self, model_fn, data, covariates, *, random_seed=None, shift=0.0):
        self.num_train = data.sizes["time"]
        self.shift = shift

    def forecast(self, covariates, num_samples=None, random_seed=None, truth=None):
        coords = {"time_future": covariates["time"].values[self.num_train :]}
        dims = ("chain", "draw", "time_future")
        shape = (1, num_samples, len(coords["time_future"]))
        draws = self.shift + np.random.default_rng(random_seed).normal(size=shape)
        density = np.broadcast_to(stats.norm.logpdf(truth.values, loc=self.shift), shape)
        return {
            "predictions": {
                "forecast": xr.DataArray(draws, dims=dims, coords=coords),
                "forecast_logp": xr.DataArray(density, dims=dims, coords=coords),
            }
        }


class TestPipeline:
    def test_both_routes_from_backtests(self):
        """Both routes, from the results that ``backtest`` keeps."""
        dates = pd.date_range("2025-01-06", periods=40, freq="W-MON")
        noise = np.random.default_rng(0).normal(size=40)
        data = xr.DataArray(noise, dims="time", coords={"time": dates})
        results = {
            name: backtest(
                data,
                None,
                None,
                forecaster_cls=NormalForecaster,
                forecaster_options={"shift": shift},
                min_train_window=10,
                test_window=5,
                min_test_window=5,
                stride=5,
                num_samples=100,
                keep_predictions=True,
                log_score=True,
                random_seed=0,
            )
            for name, shift in {"centered": 0.0, "shifted": 3.0}.items()
        }
        cells = stacking_cells(results)
        assert dict(cells.sizes) == {"sample": 100, "window": 6, "step": 5, "model": 2}
        np.testing.assert_array_equal(cells["time_future"], dates[10:].values.reshape(6, 5))
        shifted = cells.sel(model="shifted")
        np.testing.assert_allclose(shifted["log_density"], stats.norm.logpdf(cells["truth"], 3.0))
        np.testing.assert_allclose(shifted["log_density_ess"], 100.0)

        terms = mixture_crps_terms(cells["draws"], cells["truth"]).mean(["window", "step"])
        crps_weights = crps_stacking_weights(terms["a"], terms["b"])["weights"]
        log_weights = stacking_weights(cells["log_density"])["weights"]
        assert crps_weights.sel(model="centered") > 0.9
        assert log_weights.sel(model="centered") > 0.9
        stacked = stack_forecasts(cells["draws"], crps_weights, random_seed=0)
        assert stacked.dims == ("sample", "window", "step")
