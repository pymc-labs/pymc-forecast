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

mase = make_mase(train)  # train: a DataArray over time and series
mase(pred, truth, by="series")  # each series divided by its own training scale
mase(pred, truth, by="time_future")  # each step divided by the pooled scale
```

The result has the `by` dims in the order given and the prediction's
coordinates. `evaluate_forecast(by=...)` calls a metric that has a `by`
keyword, as every built-in metric does, once with `by`, and splits the data
itself for any other metric, so a metric of your own, `fn(pred, truth) ->
float`, works there without a `by` parameter.

MASE is the one metric whose score by a dim is not the metric on the slice.
When the training data is a labeled `DataArray`, the MAE of each slice is
divided by the mean seasonal-naive error over `time` and over every dim that
`by` does not keep. So `by="series"` gives each series its own scale, which
makes the scores free of each series' units, and `by="time_future"` gives the
scale pooled over the whole training data. The training series are matched to
the prediction's series by label, and different labels raise `ValueError`. A
constant training series has a scale of zero, so its score is a missing value
(NaN). With NumPy training data, every slice is divided by the pooled scale.
`mase.scale` is always the pooled scale. `crps_empirical` returns elementwise
scores and takes no `by`.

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
value in `forecast_logp` gives a missing score, and a log density of minus
infinity under every sample gives a score of minus infinity. The warnings in the
`eval_log_score` docstring below say when the score is noisy or not
comparable: few samples, latents on the forecast horizon, and hurdle models.

`pit(pred, truth, *, random_seed=None)` returns the probability integral
transform (PIT) value of each truth element, with the truth counted as one
more draw: the number of samples below the truth plus U times one more than
the number of samples equal to it, divided by one more than the number of
samples, with U drawn uniform on [0, 1] for each element. A calibrated
forecast then gives uniform values for any number of samples, with or without
ties, so also for a forecast of counts. Without the truth counted, values
without ties could only be multiples of 1 / (number of samples), which are not
uniform when there are few samples. `pit` uses only the samples, so it works
however the forecast was produced.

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
