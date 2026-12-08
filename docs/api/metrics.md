# `pymc_forecast.metrics`

Every `eval_*` metric, the metric `make_mase` returns and `evaluate_forecast`
take `by`, the value dims of a labeled prediction to keep. Without `by` a
metric returns one float for the whole forecast. With `by` the prediction and
the truth are split at each combination of the `by` coordinates and the metric
is called on each slice, so each score equals the metric on that slice:

```python
eval_crps(pred, truth, by="time_future")  # DataArray over time_future
eval_mae(pred, truth, by=["series", "time_future"])  # one score per element
evaluate_forecast(pred, truth, by="series")  # Dataset, one variable per metric
```

The result has the `by` dims in the order given and the prediction's
coordinates. A metric of your own, `fn(pred, truth) -> float`, works through
`evaluate_forecast(by=...)` without a `by` parameter. `make_mase` divides the
MAE of every slice by the same scale, pooled over the whole training data.
`crps_empirical` returns elementwise scores and takes no `by`.

`by` raises `ValueError` when the prediction is unlabeled, when `by` is empty,
when it names a sample dim (`chain`, `draw`, `sample`) or a name that is
not a dim of the prediction, and when it names a dim twice.

`eval_log_score(forecast_logp, *, by=None)` reduces `forecast_logp`, the log
density of the truth under each sample, to a log score. For each
element it takes the log of the mean density over the samples (the
log-mean-exp of `forecast_logp` over the sample dims), then the mean over the
elements:

$$
\text{log score} = \frac{1}{N} \sum_{i=1}^{N} \log\Big(\frac{1}{S} \sum_{s=1}^{S} \exp \ell_{s,i}\Big)
$$

where $\ell_{s,i}$ is `forecast_logp` at sample $s$ of $S$ and element $i$ of
$N$. The score is in nats per element and is not negated: higher is better.

```python
eval_log_score(forecast_logp)  # float
eval_log_score(forecast_logp, by="time_future")  # DataArray over time_future
```

`by` works as on the other metrics and raises the same errors. NumPy input
takes the sample axis first; `by` needs a labeled `forecast_logp`. A missing
value in `forecast_logp` gives a missing score. The warnings in the
`eval_log_score` docstring below say when the score is noisy or not
comparable: few samples, latents on the forecast horizon, and hurdle models.

`pit(pred, truth, *, random_seed=None)` returns the probability integral
transform (PIT) value of each truth element: the number of samples below the
truth plus U times the number of samples equal to it, divided by the number of
samples, with U drawn uniform on [0, 1] for each element. Ties are always
randomised, so a calibrated forecast of counts still gives uniform values.
`pit` uses only the samples, so it works however the forecast was produced.

```python
pit_values = pit(pred, truth, random_seed=0)  # DataArray on the value dims of pred
```

For a calibrated forecast the values are uniform on [0, 1]; a histogram with
more mass in the outer bins than in the inner ones means the forecast is too
narrow. A labeled prediction gives a `DataArray` on its value dims with its
coordinates, and a NumPy prediction, sample axis first, gives a NumPy array.
A missing truth value, or a missing value among an element's samples, gives a
missing PIT value. `pit` takes no `by`.
`random_seed` is an integer, a NumPy `Generator` or `None`; the same seed
gives the same values. A backtest run with `keep_predictions=True` keeps each
window's `prediction` and `truth`, so `pit` can be computed for every window
and the values pooled (see `pymc_forecast.evaluate`).

```{eval-rst}
.. automodule:: pymc_forecast.metrics
   :members:
   :show-inheritance:
```
