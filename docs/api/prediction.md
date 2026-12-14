# `pymc_forecast.prediction`

Pass the ground-truth values over the forecast horizon as `truth` to
`forecast` to record `forecast_logp` (`FORECAST_LOGP_VAR`): the log density of
the truth under the model for each draw, with the dims of `forecast`. A model
whose `forecast` has no density per element built from the model's own
variables (the `ssoe` models, `pm.Censored`, `pm.CustomDist` without `logp=`,
`predict_mvn`) is rejected before sampling, with a `HorizonError` (a
`ValueError`) that names the rule, or with PyMC's own `NotImplementedError` when
PyMC has no density for it; `forecast` lists every rule.

```{eval-rst}
.. automodule:: pymc_forecast.prediction
   :members:
   :show-inheritance:
```
