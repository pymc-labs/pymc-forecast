import re
from functools import partial

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import stats

from pymc_forecast.metrics import (
    DEFAULT_METRICS,
    crps_empirical,
    eval_coverage,
    eval_crps,
    eval_interval_score,
    eval_log_score,
    eval_mae,
    eval_pinball,
    eval_rmse,
    evaluate_forecast,
    make_mase,
    pit,
)

RNG = np.random.default_rng(7)


@pytest.fixture
def gaussian_pred():
    """1000 standard-normal samples over 20 locations, truth at 0."""
    return RNG.normal(size=(1000, 20)), np.zeros(20)


class TestPointMetrics:
    def test_mae_perfect_forecast_is_zero(self):
        pred = np.zeros((10, 4))
        assert eval_mae(pred, np.zeros(4)) == 0.0

    def test_mae_uses_median(self):
        pred = np.array([[0.0], [0.0], [100.0]])
        assert eval_mae(pred, np.array([0.0])) == 0.0

    def test_rmse_uses_mean(self):
        pred = np.array([[0.0], [2.0]])
        assert eval_rmse(pred, np.array([0.0])) == 1.0


class TestCrps:
    @pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.float16, np.float32])
    def test_count_and_low_precision_samples_match_float64(self, dtype):
        pred = np.arange(100, dtype=dtype)[:, None]
        truth = np.array([50], dtype=dtype)
        # Analytic sum of all 10,000 pairwise distances of the discrete uniform.
        assert crps_empirical(pred, truth).item() == pytest.approx(8.335)

    def test_signed_integer_subtraction_does_not_overflow(self):
        pred = np.array([[-128], [127]], dtype=np.int8)
        assert crps_empirical(pred, np.array([0], dtype=np.int8)).item() == pytest.approx(63.75)

    def test_matches_bruteforce(self, gaussian_pred):
        pred, truth = gaussian_pred
        fast = crps_empirical(pred, truth)
        # brute force: E|X - y| - 0.5 E|X - X'|
        abs_err = np.abs(pred - truth).mean(axis=0)
        pairwise = np.abs(pred[:, None, :] - pred[None, :, :]).mean(axis=(0, 1))
        np.testing.assert_allclose(fast, abs_err - 0.5 * pairwise, atol=1e-10)

    def test_needs_two_samples(self):
        with pytest.raises(ValueError, match="at least 2"):
            crps_empirical(np.zeros((1, 3)), np.zeros(3))

    def test_known_gaussian_value(self, gaussian_pred):
        # CRPS of N(0,1) forecast at y=0 is (sqrt(2)-1)/sqrt(pi) ~ 0.2337
        pred, truth = gaussian_pred
        assert abs(eval_crps(pred, truth) - 0.2337) < 0.02


class TestIntervalMetrics:
    def test_coverage_calibrated(self, gaussian_pred):
        pred, truth = gaussian_pred
        assert abs(eval_coverage(pred, truth, alpha=0.5) - 1.0) < 0.01  # 0 is central

    def test_coverage_truth_outside(self):
        pred = RNG.normal(size=(500, 10))
        assert eval_coverage(pred, np.full(10, 100.0)) == 0.0

    def test_alpha_validated(self, gaussian_pred):
        pred, truth = gaussian_pred
        with pytest.raises(ValueError, match="alpha"):
            eval_coverage(pred, truth, alpha=1.5)

    def test_pinball_half_mae_at_median(self, gaussian_pred):
        pred, truth = gaussian_pred
        pinball = eval_pinball(pred, truth, quantile=0.5)
        mae = eval_mae(pred, truth)
        np.testing.assert_allclose(pinball, 0.5 * mae, atol=1e-10)

    def test_interval_score_penalizes_misses(self):
        pred = RNG.normal(size=(500, 10))
        inside = eval_interval_score(pred, np.zeros(10))
        outside = eval_interval_score(pred, np.full(10, 10.0))
        assert outside > inside


class TestMase:
    def test_scaling(self):
        train = np.arange(10.0)[:, None]  # naive |diff| scale = 1.0
        mase = make_mase(train)
        pred = np.zeros((5, 3, 1))
        truth = np.full((3, 1), 2.0)
        assert mase(pred, truth) == pytest.approx(2.0)

    def test_dataarray_time_dim(self):
        train = xr.DataArray(np.arange(10.0), dims=("time",))
        assert make_mase(train)(np.zeros((5, 2)), np.full(2, 3.0)) == pytest.approx(3.0)

    def test_constant_series_rejected(self):
        with pytest.raises(ValueError, match="scale is zero"):
            make_mase(np.ones(5))

    def test_seasonality_validated(self):
        with pytest.raises(ValueError, match="seasonality"):
            make_mase(np.arange(10.0), seasonality=0)
        with pytest.raises(ValueError, match="longer than seasonality"):
            make_mase(np.arange(3.0), seasonality=5)

    @pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.uint16, np.int16, np.int32, np.uint32])
    def test_integer_scale_matches_float64_copy(self, dtype):
        info = np.iinfo(dtype)
        # Span the dtype, including the minimum, so subtraction and abs can wrap.
        train = np.array(
            [info.min, info.max, 0, 1, info.min, info.max // 2, 5, 3, 8, 1],
            dtype=dtype,
        )
        oracle = train.astype(np.float64)
        for seasonality in (1, 2):
            assert _mase_scale(train, seasonality) == _mase_scale(oracle, seasonality)
            assert _mase_scale(train, seasonality) > 0.0

    def test_uint8_cited_series_is_not_the_wrapped_scale(self):
        train = np.array([5, 3, 8, 1], dtype=np.uint8)
        # seasonality 1 wraps to 169.333...; the float64 scale is 4.666...
        assert _mase_scale(train, 1) == pytest.approx(4.666666666666667)
        assert _mase_scale(train, 1) == _mase_scale(train.astype(np.float64), 1)
        assert _mase_scale(train, 2) == _mase_scale(train.astype(np.float64), 2)

    def test_int16_minimum_scale_is_positive(self):
        train = np.array([0, np.iinfo(np.int16).min, 1, np.iinfo(np.int16).min], dtype=np.int16)
        got = _mase_scale(train, 1)
        assert got > 0.0
        assert got == _mase_scale(train.astype(np.float64), 1)

    def test_constant_integer_series_rejected(self):
        with pytest.raises(ValueError, match="scale is zero"):
            make_mase(np.full(6, 3, dtype=np.int16))

    def test_short_integer_series_rejected(self):
        with pytest.raises(ValueError, match="longer than seasonality"):
            make_mase(np.arange(3, dtype=np.uint8), seasonality=3)

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_non_finite_training_value_rejected(self, bad):
        with pytest.raises(ValueError, match="not finite"):
            make_mase(np.array([1.0, bad, 3.0, 4.0]))

    def test_metric_divides_mae_by_exposed_scale(self):
        metric = make_mase(np.array([1.0, 2.0, 4.0, 8.0]))
        pred, truth = np.zeros((2, 1)), np.ones(1)
        assert metric.scale == pytest.approx(7.0 / 3)
        assert metric(pred, truth) == eval_mae(pred, truth) / metric.scale

    def test_bool_training_series_gives_a_scale(self):
        assert _mase_scale(np.array([True, False, True, True]), 1) == pytest.approx(2.0 / 3)

    def test_float64_scale_is_bitwise_identical(self):
        train = np.array([0.1, 0.2, 0.4, 1.0 / 3, np.pi, -1e-16], dtype=np.float64)
        expected = float(np.abs(train[1:] - train[:-1]).mean())
        assert _mase_scale(train, 1) == expected

    def test_float32_accumulates_in_float64(self):
        train = np.array([1e-8, 2e-8, 3.1, 3.1 + 1e-7, -4.5], dtype=np.float32)
        expected = float(
            np.abs(train.astype(np.float64)[1:] - train.astype(np.float64)[:-1]).mean()
        )
        assert _mase_scale(train, 1) == expected

    def test_integer_panel_stays_one_pooled_scalar(self):
        train = np.array([[1, 10], [2, 0], [4, 8], [9, 1]], dtype=np.uint8)
        oracle = train.astype(np.float64)
        expected = float(np.abs(oracle[1:] - oracle[:-1]).mean())
        assert _mase_scale(train, 1) == expected


def _mase_scale(train, seasonality: int) -> float:
    """Read the seasonal-naive scale the factory computed (no round trip)."""
    return make_mase(train, seasonality=seasonality).scale


class TestLabeledInputs:
    @pytest.mark.parametrize("metric", list(DEFAULT_METRICS.values()))
    def test_truth_is_aligned_on_time_and_series_coordinates(self, metric):
        pred = xr.DataArray(
            np.tile([[0.0, 10.0], [100.0, 110.0]], (3, 1, 1)),
            dims=("draw", "time_future", "series"),
            coords={"time_future": [10, 11], "series": ["a", "b"]},
        )
        truth = pred.isel(draw=0, drop=True)
        reordered = truth.sel(time_future=[11, 10], series=["b", "a"]).transpose()
        assert metric(pred, reordered) == metric(pred, truth)

    @pytest.mark.parametrize("coords", [[90, 91], [10, 10], [10]])
    def test_different_duplicate_or_missing_truth_coordinates_rejected(self, coords):
        pred = xr.DataArray(
            np.zeros((3, 2)), dims=("draw", "time_future"), coords={"time_future": [10, 11]}
        )
        truth = xr.DataArray(
            np.zeros(len(coords)), dims="time_future", coords={"time_future": coords}
        )
        with pytest.raises(ValueError, match=r"coordinates|sizes"):
            eval_mae(pred, truth)

    def test_label_mismatch_on_a_long_axis_names_only_the_labels_at_fault(self):
        dates = pd.date_range("2020-01-01", periods=2_000, freq="D")
        pred = xr.DataArray(
            np.zeros((3, 2_000)), dims=("draw", "time_future"), coords={"time_future": dates}
        )
        shifted = dates.delete(1_000).append(pd.DatetimeIndex(["2030-01-01"]))
        truth = xr.DataArray(np.zeros(2_000), dims="time_future", coords={"time_future": shifted})
        with pytest.raises(ValueError, match="must match along 'time_future'") as error:
            eval_mae(pred, truth)
        message = str(error.value)
        assert len(message) < 400
        assert "2022-09-27" in message  # dates[1_000], missing from the truth
        assert "2030-01-01" in message  # in the truth only

    def test_many_missing_labels_are_cut_to_five(self):
        pred = xr.DataArray(
            np.zeros((3, 20)),
            dims=("draw", "time_future"),
            coords={"time_future": np.arange(20)},
        )
        truth = xr.DataArray(
            np.zeros(20), dims="time_future", coords={"time_future": np.arange(100, 120)}
        )
        with pytest.raises(ValueError, match=r"\[0, 1, 2, 3, 4\] and 15 more") as error:
            eval_mae(pred, truth)
        assert "[100, 101, 102, 103, 104] and 15 more" in str(error.value)

    def test_duplicate_prediction_coordinates_rejected(self):
        pred = xr.DataArray(
            np.zeros((3, 2)), dims=("draw", "time_future"), coords={"time_future": [10, 10]}
        )
        truth = xr.DataArray([0.0, 0.0], dims="time_future", coords={"time_future": [10, 11]})
        with pytest.raises(ValueError, match="unique"):
            eval_mae(pred, truth)

    def test_unlabeled_truth_still_uses_shape(self):
        pred = xr.DataArray(
            np.zeros((3, 2)), dims=("draw", "time_future"), coords={"time_future": [10, 11]}
        )
        assert eval_mae(pred, xr.DataArray([0.0, 0.0], dims="time_future")) == 0

    def test_numpy_truth_is_not_silently_broadcast(self):
        with pytest.raises(ValueError, match="truth shape"):
            eval_mae(np.zeros((3, 2)), np.zeros(1))

    def test_empty_samples_rejected(self):
        with pytest.raises(ValueError, match="at least one sample"):
            eval_mae(np.zeros((0, 2)), np.zeros(2))

    def test_chain_draw_dims_stacked(self):
        pred = xr.DataArray(
            RNG.normal(size=(2, 50, 4)),
            dims=("chain", "draw", "time_future"),
        )
        truth = xr.DataArray(np.zeros(4), dims=("time_future",))
        labeled = eval_mae(pred, truth)
        raw = eval_mae(pred.values.reshape(100, 4), np.zeros(4))
        assert abs(labeled - raw) < 1e-12

    def test_truth_transposed_by_name(self):
        pred = xr.DataArray(np.zeros((10, 3, 2)), dims=("draw", "time_future", "series"))
        truth_transposed = xr.DataArray(
            np.arange(6.0).reshape(2, 3), dims=("series", "time_future")
        )
        # would be a shape error if alignment were positional
        assert eval_mae(pred, truth_transposed) == pytest.approx(np.arange(6.0).mean())

    def test_missing_sample_dim_rejected(self):
        pred = xr.DataArray(np.zeros((3, 2)), dims=("time_future", "series"))
        with pytest.raises(ValueError, match="sample dimension"):
            eval_mae(pred, np.zeros((3, 2)))


class TestEvaluateForecast:
    def test_default_metrics(self, gaussian_pred):
        pred, truth = gaussian_pred
        result = evaluate_forecast(pred, truth)
        assert set(result) == set(DEFAULT_METRICS)
        assert all(isinstance(v, float) for v in result.values())

    def test_partial_binding(self, gaussian_pred):
        pred, truth = gaussian_pred
        result = evaluate_forecast(
            pred, truth, metrics={"cov80": partial(eval_coverage, alpha=0.8)}
        )
        assert abs(result["cov80"] - 1.0) < 0.05


@pytest.fixture
def panel():
    """Labeled draws over 4 forecast dates and 3 series of different spread."""
    rng = np.random.default_rng(3)
    time_future = pd.date_range("2024-01-01", periods=4, freq="D")
    series = ["a", "b", "c"]
    spread = np.array([1.0, 2.0, 5.0])
    pred = xr.DataArray(
        rng.normal(size=(2, 50, 4, 3)) * spread,
        dims=("chain", "draw", "time_future", "series"),
        coords={"time_future": time_future, "series": series},
    )
    truth = xr.DataArray(
        rng.normal(size=(4, 3)),
        dims=("time_future", "series"),
        coords={"time_future": time_future, "series": series},
    )
    return pred, truth


@pytest.fixture
def panel_train():
    """Training data of the three series of ``panel``, each on a scale of its own."""
    rng = np.random.default_rng(4)
    spread = np.array([1.0, 2.0, 5.0])
    return xr.DataArray(
        np.cumsum(rng.normal(size=(12, 3)) * spread, axis=0),
        dims=("time", "series"),
        coords={"time": np.arange(12), "series": ["a", "b", "c"]},
    )


BUILT_IN_METRICS = {
    "mae": eval_mae,
    "rmse": eval_rmse,
    "crps": eval_crps,
    "coverage": eval_coverage,
    "coverage_50": partial(eval_coverage, alpha=0.5),
    "pinball": eval_pinball,
    "interval_score": eval_interval_score,
    "mase": make_mase(np.array([1.0, 2.0, 4.0, 8.0])),
}

# The two callers of the check of `by`: every built-in metric shares the one in
# eval_mae, and evaluate_forecast has its own.
BY_ENTRY_POINTS = pytest.mark.parametrize(
    "entry_point", [eval_mae, evaluate_forecast], ids=["eval_mae", "evaluate_forecast"]
)


class TestScoresByDims:
    @pytest.mark.parametrize("dim", ["time_future", "series"])
    @pytest.mark.parametrize("metric", BUILT_IN_METRICS.values(), ids=BUILT_IN_METRICS.keys())
    def test_score_by_dim_equals_metric_on_each_slice(self, panel, metric, dim):
        pred, truth = panel
        result = metric(pred, truth, by=dim)
        assert result.dims == (dim,)
        assert result.get_index(dim).equals(pred.get_index(dim))
        for label in pred[dim].values:
            expected = metric(pred.sel({dim: label}), truth.sel({dim: label}))
            assert result.sel({dim: label}).item() == pytest.approx(expected)

    @pytest.mark.parametrize("labeled_truth", [True, False], ids=["labeled", "numpy"])
    def test_several_dims_follow_the_order_given(self, labeled_truth):
        # Draws 0, 1, 2 shifted by 10 * time_future position + series position:
        # the median is 1 + 10 * time_future position + series position. The
        # truth is twice the median, so each MAE equals the median.
        shift = 10.0 * np.arange(2)[:, None] + np.arange(2)[None, :]
        pred = xr.DataArray(
            np.arange(3.0)[:, None, None] + shift,
            dims=("draw", "time_future", "series"),
            coords={"time_future": [101, 102], "series": ["a", "b"]},
        )
        truth = np.array([[2.0, 4.0], [22.0, 24.0]])
        if labeled_truth:
            # Coordinates in reverse order: the truth must be matched by label.
            truth = xr.DataArray(
                truth[::-1, ::-1],
                dims=("time_future", "series"),
                coords={"time_future": [102, 101], "series": ["b", "a"]},
            )
        result = eval_mae(pred, truth, by=["series", "time_future"])
        assert result.dims == ("series", "time_future")
        assert list(result["series"].values) == ["a", "b"]
        assert list(result["time_future"].values) == [101, 102]
        np.testing.assert_allclose(result.values, [[1.0, 11.0], [2.0, 12.0]])

    @pytest.mark.parametrize("entry_point", [eval_mae, evaluate_forecast])
    def test_one_series_keeps_its_series_label(self, panel, entry_point):
        pred, truth = panel
        result = entry_point(pred.sel(series="b"), truth.sel(series="b"), by="time_future")
        assert result["series"].item() == "b"
        assert result.get_index("time_future").equals(pred.get_index("time_future"))

    def test_mase_by_series_divides_each_series_by_its_own_scale(self):
        # Seasonal-naive absolute differences are 1 for series a and 3 for series
        # b, and the errors are 2 and 6: each series' own scale gives 2 for both,
        # where the pooled scale of 2 would give 1 and 3.
        train = xr.DataArray(
            np.array([[0.0, 0.0], [1.0, 3.0], [2.0, 6.0], [3.0, 9.0]]),
            dims=("time", "series"),
            coords={"series": ["a", "b"]},
        )
        pred = xr.DataArray(
            np.zeros((2, 1, 2)),
            dims=("draw", "time_future", "series"),
            coords={"series": ["a", "b"]},
        )
        truth = xr.DataArray([[2.0, 6.0]], dims=("time_future", "series"))
        mase = make_mase(train)
        np.testing.assert_allclose(mase(pred, truth, by="series").values, [2.0, 2.0])
        assert mase(pred, truth) == pytest.approx(4.0 / 2.0)

    @pytest.mark.parametrize("seasonality", [1, 3])
    def test_mase_by_series_equals_mase_built_on_each_series_alone(
        self, panel, panel_train, seasonality
    ):
        pred, truth = panel
        result = make_mase(panel_train, seasonality=seasonality)(pred, truth, by="series")
        assert result.dims == ("series",)
        assert result.get_index("series").equals(pred.get_index("series"))
        for label in ["a", "b", "c"]:
            alone = make_mase(panel_train.sel(series=label), seasonality=seasonality)
            expected = alone(pred.sel(series=label), truth.sel(series=label))
            assert result.sel(series=label).item() == pytest.approx(expected)

    def test_mase_by_time_future_divides_by_the_pooled_scale(self, panel, panel_train):
        pred, truth = panel
        mase = make_mase(panel_train)
        expected = eval_mae(pred, truth, by="time_future") / mase.scale
        xr.testing.assert_identical(mase(pred, truth, by="time_future"), expected)

    def test_mase_matches_the_training_series_by_label(self, panel, panel_train):
        pred, truth = panel
        reordered = make_mase(panel_train.sel(series=["c", "a", "b"]))(pred, truth, by="series")
        assert list(reordered["series"].values) == ["a", "b", "c"]
        xr.testing.assert_allclose(reordered, make_mase(panel_train)(pred, truth, by="series"))

    def test_mase_matches_by_position_on_a_dim_without_coordinates(self, panel, panel_train):
        pred, truth = panel
        unlabeled = make_mase(panel_train.drop_vars("series"))(pred, truth, by="series")
        xr.testing.assert_identical(unlabeled, make_mase(panel_train)(pred, truth, by="series"))

    @pytest.mark.parametrize(
        "train",
        [
            lambda train: train.assign_coords(series=["a", "b", "d"]),
            lambda train: train.isel(series=[0, 1]).drop_vars("series"),
        ],
        ids=["other_labels", "other_size_without_labels"],
    )
    def test_mase_with_other_training_series_rejected(self, panel, panel_train, train):
        pred, truth = panel
        mase = make_mase(train(panel_train))
        with pytest.raises(ValueError, match="'series'"):
            mase(pred, truth, by="series")

    def test_mase_by_series_is_missing_for_a_constant_training_series(self, panel, panel_train):
        pred, truth = panel
        train = panel_train.copy()
        train.loc[{"series": "b"}] = 3.0
        result = make_mase(train)(pred, truth, by="series")
        assert np.isnan(result.sel(series="b").item())
        assert np.isfinite(result.sel(series=["a", "c"]).values).all()

    def test_mase_with_numpy_training_data_keeps_the_pooled_scale(self, panel, panel_train):
        pred, truth = panel
        mase = make_mase(panel_train.values)
        expected = eval_mae(pred, truth, by="series") / mase.scale
        xr.testing.assert_identical(mase(pred, truth, by="series"), expected)

    def test_evaluate_forecast_gives_mase_by_series_its_own_scale(self, panel, panel_train):
        # largest_error has no by parameter: evaluate_forecast must slice for it.
        def largest_error(pred, truth):
            return float(np.abs(pred - truth).max())

        pred, truth = panel
        metrics = {"mase": make_mase(panel_train), "largest_error": largest_error}
        result = evaluate_forecast(pred, truth, metrics=metrics, by="series")
        for label in ["a", "b", "c"]:
            pred_slice, truth_slice = pred.sel(series=label), truth.sel(series=label)
            alone = make_mase(panel_train.sel(series=label))
            assert result["mase"].sel(series=label).item() == pytest.approx(
                alone(pred_slice, truth_slice)
            )
            assert result["largest_error"].sel(series=label).item() == pytest.approx(
                largest_error(pred_slice, truth_slice)
            )

    def test_evaluate_forecast_by_gives_one_variable_per_metric_even_without_by(self, panel):
        # largest_error has no by parameter: evaluate_forecast must slice for it.
        def largest_error(pred, truth):
            return float(np.abs(pred - truth).max())

        pred, truth = panel
        metrics = {**DEFAULT_METRICS, "largest_error": largest_error}
        result = evaluate_forecast(pred, truth, metrics=metrics, by="series")
        assert isinstance(result, xr.Dataset)
        assert list(result.data_vars) == list(metrics)
        for name, metric in metrics.items():
            assert result[name].dims == ("series",)
            for label in ["a", "b", "c"]:
                expected = metric(pred.sel(series=label), truth.sel(series=label))
                assert result[name].sel(series=label).item() == pytest.approx(expected)

    @pytest.mark.parametrize(
        "by",
        ["draw", ["series", "region"], [], ["series", "series"]],
        ids=["sample_dim", "unknown_dim", "empty", "duplicate"],
    )
    @BY_ENTRY_POINTS
    def test_invalid_by_names_the_value_and_lists_the_value_dims(self, panel, entry_point, by):
        pred, truth = panel
        with pytest.raises(ValueError, match=re.escape(f"by={by!r}")) as error:
            entry_point(pred, truth, by=by)
        assert "('time_future', 'series')" in str(error.value)

    @BY_ENTRY_POINTS
    def test_by_with_unlabeled_prediction_rejected(self, panel, entry_point):
        pred, truth = panel
        unlabeled = pred.values.reshape(100, 4, 3)
        with pytest.raises(ValueError, match="labeled prediction") as error:
            entry_point(unlabeled, truth.values, by="series")
        message = str(error.value)
        assert "'series'" in message
        assert "no named value dims" in message


def normal_logpdf(value, mean, scale=1.0):
    """Log density of a Normal(mean, scale) at value."""
    return -0.5 * ((value - mean) / scale) ** 2 - np.log(scale * np.sqrt(2.0 * np.pi))


class TestLogScore:
    def test_finite_mixture_matches_the_closed_form(self):
        # Each chain holds the means -1, 0.5, 0.5, 3, so the forecast is the
        # mixture 1/4 N(-1, 1) + 1/2 N(0.5, 1) + 1/4 N(3, 1) at every step.
        means = np.array([-1.0, 0.5, 0.5, 3.0])
        truth = np.array([-2.0, 0.0, 1.0, 4.0])
        forecast_logp = xr.DataArray(
            np.broadcast_to(normal_logpdf(truth, means[:, None]), (2, 4, 4)),
            dims=("chain", "draw", "time_future"),
        )
        weights = {-1.0: 0.25, 0.5: 0.5, 3.0: 0.25}
        density = sum(
            weight * np.exp(-0.5 * (truth - mean) ** 2) / np.sqrt(2.0 * np.pi)
            for mean, weight in weights.items()
        )
        result = eval_log_score(forecast_logp)
        assert isinstance(result, float)
        assert result == pytest.approx(np.log(density).mean(), rel=1e-12)

    def test_numpy_input_takes_the_sample_axis_first(self):
        # Element 0 has densities 1 and 3 (mean 2), element 1 has 4 and 4 (mean 4),
        # each times exp(-1000), which underflows without a shift by the largest
        # value: the score is (log 2 + log 4) / 2 - 1000.
        forecast_logp = np.log([[1.0, 4.0], [3.0, 4.0]]) - 1000.0
        result = eval_log_score(forecast_logp)
        assert isinstance(result, float)
        assert result == pytest.approx(1.5 * np.log(2.0) - 1000.0, rel=1e-12)

    def test_score_by_equals_the_score_on_each_slice(self, panel):
        pred, truth = panel
        forecast_logp = normal_logpdf(truth, pred, scale=2.0)
        names = ["series", "time_future"]
        result = eval_log_score(forecast_logp, by=names)
        assert result.dims == tuple(names)
        for name in names:
            assert result.get_index(name).equals(pred.get_index(name))
        for position in np.ndindex(result.shape):
            labels = {name: result[name].values[i] for name, i in zip(names, position, strict=True)}
            expected = eval_log_score(forecast_logp.sel(labels))
            assert result.sel(labels).item() == pytest.approx(expected, rel=1e-12)

    def test_invalid_by_names_the_value_and_lists_the_value_dims(self, panel):
        pred, truth = panel
        forecast_logp = normal_logpdf(truth, pred).transpose("chain", "draw", ...)
        with pytest.raises(ValueError, match="by") as error:
            eval_log_score(forecast_logp, by="draw")
        message = str(error.value)
        assert "'draw'" in message
        assert "forecast_logp's value dims ('time_future', 'series')" in message
        assert "prediction" not in message

    def test_missing_value_gives_a_missing_score(self, panel):
        pred, truth = panel
        missing_truth = truth.copy()
        missing_truth[{"time_future": 2, "series": 1}] = np.nan  # one element of series b
        forecast_logp = normal_logpdf(missing_truth, pred)
        assert np.isnan(eval_log_score(forecast_logp))
        by_series = eval_log_score(forecast_logp, by="series")
        assert np.isnan(by_series.sel(series="b").item())
        assert np.isfinite(by_series.sel(series=["a", "c"]).values).all()
        by_element = eval_log_score(forecast_logp, by=["time_future", "series"])
        assert int(np.isnan(by_element).sum()) == 1
        assert np.isnan(by_element.sel(series="b").isel(time_future=2).item())

    def test_zero_density_under_every_sample_gives_minus_infinity(self, panel):
        pred, truth = panel
        forecast_logp = normal_logpdf(truth, pred)
        forecast_logp[{"time_future": 1, "series": 2}] = -np.inf  # every sample of series c
        assert eval_log_score(forecast_logp) == -np.inf
        by_series = eval_log_score(forecast_logp, by="series")
        assert by_series.sel(series="c").item() == -np.inf
        assert np.isfinite(by_series.sel(series=["a", "b"]).values).all()
        by_element = eval_log_score(forecast_logp, by=["time_future", "series"])
        assert int(np.isneginf(by_element).sum()) == 1
        assert not np.isnan(by_element).any()

    def test_input_without_samples_rejected(self):
        # Without the check, each element would be read as one sample.
        forecast_logp = xr.DataArray(np.zeros((4, 3)), dims=("time_future", "series"))
        with pytest.raises(ValueError, match="sample"):
            eval_log_score(forecast_logp)


class TestPit:
    def test_numpy_input_counts_the_truth_as_one_more_draw(self):
        # Samples 0, 1, 2, 3 at every element and no truth equals a sample, so each value
        # is (number of samples below the truth + U) / (4 + 1), U the element's uniform draw.
        pred = np.broadcast_to(np.arange(4.0)[:, None], (4, 5)).copy()
        pred[0, 4] = np.nan
        result = pit(pred, np.array([-1.0, 1.5, np.nan, 10.0, 1.5]), random_seed=0)
        assert isinstance(result, np.ndarray)
        uniform_draw = np.random.default_rng(0).uniform(size=5)
        # A missing truth (third element) or a missing sample (fifth) gives a missing value.
        np.testing.assert_allclose(result, (np.array([0, 2, np.nan, 4, np.nan]) + uniform_draw) / 5)

    @pytest.mark.parametrize(
        "draw",
        [
            lambda rng, size: rng.normal(0.0, 1.0, size=size),
            lambda rng, size: rng.poisson(3.0, size=size),
        ],
        ids=["normal", "poisson"],
    )
    def test_a_calibrated_forecast_with_few_samples_gives_uniform_values(self, draw):
        # Divided by 20 without the truth counted, a value without ties would be a multiple
        # of 1/20, exactly 0 or 1 for a truth outside the samples, and this test would fail.
        rng = np.random.default_rng(17)
        pred = draw(rng, (20, 20_000))
        truth = draw(rng, 20_000)
        values = pit(pred, truth, random_seed=18)
        assert stats.kstest(values, "uniform").pvalue > 0.01

    def test_samples_and_truth_from_the_same_poisson_give_uniform_values(self):
        # Most truths equal some samples; only randomised ties make the values uniform.
        rng = np.random.default_rng(11)
        pred = rng.poisson(3.0, size=(500, 2000))
        truth = rng.poisson(3.0, size=2000)
        values = pit(pred, truth, random_seed=12)
        assert stats.kstest(values, "uniform").pvalue > 0.01

    def test_a_tie_is_randomised_per_element_and_reproducible_with_a_seed(self):
        # Per element, one of four samples is below the truth of 1 and two equal it, so
        # each value is (1 + U * (2 + 1)) / (4 + 1), between 0.2 and 0.8.
        pred, truth = np.tile(np.array([[0.0], [1.0], [1.0], [2.0]]), (1, 200)), np.ones(200)
        values = pit(pred, truth, random_seed=5)
        assert ((values >= 0.2) & (values <= 0.8)).all()
        assert np.unique(values).size == 200
        np.testing.assert_array_equal(
            values, pit(pred, truth, random_seed=np.random.default_rng(5))
        )
        assert not np.array_equal(values, pit(pred, truth, random_seed=6))

    @pytest.mark.parametrize("stack", [False, True], ids=["chain-draw", "sample"])
    def test_labeled_input_gives_a_dataarray_on_the_value_dims_with_their_coordinates(self, stack):
        # Samples 0, 1, 2, 3 at every element, so a truth of -1, 0.5, 1.5, 2.5 or 10 has
        # 0, 1, 2, 3 or 4 samples below it and gives (that number + U) / (4 + 1).
        dates = pd.date_range("2026-01-01", periods=3, freq="D")
        pred = xr.DataArray(
            np.broadcast_to(np.arange(4.0)[None, :, None, None], (1, 4, 3, 2)),
            dims=("chain", "draw", "time_future", "series"),
            coords={"chain": [0], "draw": np.arange(4), "time_future": dates, "series": ["a", "b"]},
        )
        if stack:
            pred = pred.stack(sample=("chain", "draw"))
        # The truth has its dims transposed and its series reversed.
        truth = xr.DataArray(
            [[2.5, 10.0, 0.5], [-1.0, 0.5, 1.5]],
            dims=("series", "time_future"),
            coords={"series": ["b", "a"], "time_future": dates},
        )
        uniform_draw = np.random.default_rng(0).uniform(size=(3, 2))
        expected = xr.DataArray(
            (np.array([[0, 3], [1, 4], [2, 1]]) + uniform_draw) / 5,
            dims=("time_future", "series"),
            coords={"time_future": dates, "series": ["a", "b"]},
        )
        xr.testing.assert_allclose(pit(pred, truth, random_seed=0), expected)

    def test_a_one_series_prediction_keeps_its_scalar_series_coordinate(self):
        rng = np.random.default_rng(19)
        dates = pd.date_range("2026-01-01", periods=3, freq="D")
        pred = xr.DataArray(
            rng.normal(size=(1, 4, 3, 2)),
            dims=("chain", "draw", "time_future", "series"),
            coords={"chain": [0], "draw": np.arange(4), "time_future": dates, "series": ["a", "b"]},
        )
        truth = xr.DataArray(
            rng.normal(size=(3, 2)),
            dims=("time_future", "series"),
            coords={"time_future": dates, "series": ["a", "b"]},
        )
        result = pit(pred.sel(series="a"), truth.sel(series="a"))
        assert result.dims == ("time_future",)
        assert result["series"].item() == "a"

    def test_a_forecast_that_is_too_narrow_puts_more_mass_in_the_outer_bins(self):
        # The samples have half the standard deviation of the truth.
        rng = np.random.default_rng(15)
        pred = rng.normal(0.0, 0.5, size=(500, 2000))
        truth = rng.normal(0.0, 1.0, size=2000)
        counts, _ = np.histogram(pit(pred, truth, random_seed=16), bins=10, range=(0.0, 1.0))
        assert counts[[0, -1]].sum() > counts[[4, 5]].sum()
