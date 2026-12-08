# `pymc_forecast.prediction`

Pass the ground-truth values over the forecast horizon as `truth` to
`forecast` to record `forecast_logp` (`FORECAST_LOGP_VAR`): the log density of
the truth under the model for each draw, with the dims of `forecast`. A model
whose `forecast` has no density per element built from the model's own
variables (the `ssoe` models, `pm.Censored`, `pm.CustomDist`, `predict_mvn`)
is rejected with a `ValueError` before sampling; `forecast` lists every rule.

```{eval-rst}
.. automodule:: pymc_forecast.prediction
   :members:
   :show-inheritance:
```
