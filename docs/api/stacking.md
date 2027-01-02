# `pymc_forecast.stacking`

Import the stacking functions from this module; they are not in the top-level
namespace. The [model stacking example](../examples/model_stacking.ipynb) uses
every function on models of weekly BART ridership: the CRPS functions on four
models, and the log-score functions on the two of them with a forecast density.

`stacking_cells` reads the results of `backtest` run with
`keep_predictions=True`. The log densities also need `log_score=True`, which
works for the models that [`forecast(truth=...)`](prediction.md) can score.
Stacking by CRPS needs only forecast draws, so it works for every model,
`ssoe` models and `forecast_fn` closures included.

```{eval-rst}
.. automodule:: pymc_forecast.stacking
   :members:
   :show-inheritance:
```

## Names

The dims, coordinates and variables that the stacking functions add have fixed
names, the attributes of `pymc_forecast.names.Stacking`. Like the functions,
the class is not in the top-level namespace.

```{eval-rst}
.. autoclass:: pymc_forecast.names.Stacking
```
