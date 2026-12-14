# `pymc_forecast.evaluate`

`backtest` takes `by`, the value dims of each window's prediction to keep, with
the same names as in `evaluate_forecast`. Without `by` each metric gives one
float per window. With `by` each value in a result's `metrics` is a
`DataArray` over the `by` dims:

```python
results = backtest(data, covariates, model_fn, by="time_future")  # scores by step
results = backtest(data, covariates, model_fn, by="series")  # scores by series
results = backtest(data, covariates, model_fn, by=["time_future", "series"])
results_to_dataframe(results)  # one row per window and per combination of by coords
```

Each window scores its prediction on `time_future` with its dates, then renames
the scores' `time_future` dim to `step` (`STEP_DIM`), with integer coordinates
from 1. The [prediction output schema](../schema.md) defines a step, including
what a `transform` that drops or aggregates time points does to it. A metric of
your own receives `time_future` with real dates, never `step`, and kept
predictions keep their dates. Nothing is renamed unless `by` names
`time_future`.

Without a `transform`, `by` is checked against the dims of the data, with
`time_future` in place of `time`, before any fit. With a `transform`, `by` is
checked against the dims of the prediction that `transform` returns, when the
first window is scored. In-sample scores (`eval_train=True`) use `by` without
`time_future`, since in-sample draws have no forecast steps, and are floats when
nothing remains.

`results_to_dataframe` returns one row per window and per combination of the
`by` coordinates, with the `by` dims as columns after `t0`, `t1` and `t2`. A
shorter final window has fewer step rows, with no padding by missing values,
and an in-sample value repeats on each step row of its window.

`backtest(log_score=True)` adds `log_score` to each window's metrics: the
model's own log density at the window's truth, reduced by `eval_log_score`. It is in nats per element and is not negated, so higher is
better. Each window passes its truth (the test rows of `data`, renamed to
`time_future`) to the forecaster's `forecast` as `truth`, which records
`forecast_logp`, the log density of the truth for each draw:

```python
results = backtest(data, covariates, model_fn, log_score=True)
results = backtest(data, covariates, model_fn, log_score=True, by="time_future")  # scores by step
results = backtest(data, covariates, model_fn, log_score=True, keep_predictions=True)
eval_log_score(results[0].forecast_logp, by="series")  # rescore by series, no refit
```

`log_score` follows `by` like every other metric, including the rename of
`time_future` to `step`, and is a column of the `results_to_dataframe` table.
With `keep_predictions=True` each result also keeps `forecast_logp` on
`time_future` with its dates, so the log score can be recomputed by another
dim without refitting; otherwise the field is `None`. There is no in-sample
log score.

The log score needs the model's density, so `backtest` raises `ValueError`
before the first fit when `log_score=True` is combined with a `forecast_fn`
closure, with `transform`, with a `var_name` other than `"forecast"`, or with
`metrics` that already name a metric `log_score`. It raises `TypeError` before
the first fit, as for `batch_size`, when the forecaster class's `forecast` has
no `truth` parameter, such as `StatespaceForecaster`. A metric named
`log_score` that `per_window_metrics` returns raises `ValueError` before the fit
of its window. The caveats in the `eval_log_score` docstring apply.

With `keep_predictions=True` each result keeps `truth`, the truth its
`prediction` was scored against: the test rows of `data` renamed to
`time_future`, with its dates, or with a `transform` the truth that
`transform` returns. It is aligned with `prediction` by coordinates, so `pit`
gives the probability integral transform (PIT) values of every window,
including a shorter final window, and the values can be pooled over the
windows into one histogram:

```python
results = backtest(data, covariates, model_fn, keep_predictions=True)
rng = np.random.default_rng(0)  # one generator: fresh uniform draws in every window
pit_values = [pit(result.prediction, result.truth, random_seed=rng) for result in results]
pooled = xr.concat(pit_values, dim="time_future")  # keeps each window's dates
```

`truth` works with a forecaster class and with a `forecast_fn` closure alike.
Without `keep_predictions=True` the field is `None`. Like `prediction`, it is
not a column of the `results_to_dataframe` table.

```{eval-rst}
.. automodule:: pymc_forecast.evaluate
   :members:
   :show-inheritance:
```
