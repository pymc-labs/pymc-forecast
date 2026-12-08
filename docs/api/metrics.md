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

```{eval-rst}
.. automodule:: pymc_forecast.metrics
   :members:
   :show-inheritance:
```
