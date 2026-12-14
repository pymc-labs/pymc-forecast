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

A **step** is the position of a forecast time point counted from the end of the
training data: step 1 is the first time point after it. Each window scores its
prediction on `time_future` with its dates, then renames the scores'
`time_future` dim to `step` (`STEP_DIM`), with integer coordinates from 1.
Step 3 therefore means the same thing in every window, so scores line up across
windows whose dates differ. A metric of your own receives `time_future` with
real dates, never `step`, and kept predictions keep their dates. Nothing is
renamed unless `by` names `time_future`.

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

```{eval-rst}
.. automodule:: pymc_forecast.evaluate
   :members:
   :show-inheritance:
```
