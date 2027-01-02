# API reference

The modules group the reference by responsibility. Names listed on the other
pages are importable from the top-level `pymc_forecast` namespace, except
dataset loaders (`pymc_forecast.datasets`) and the stacking functions and
names (`pymc_forecast.stacking`, `pymc_forecast.names`).

- [`pymc_forecast.model`](model.md) — Model-building core: `Horizon`, `innovations`, `predict`, `build_model`, and the `ForecastingModel` facade.
- [`pymc_forecast.fit`](fit.md) — Functional fitters: `FitResult`, `fit_vi`, `fit_mcmc`, `fit_pathfinder`, `draw_posterior`.
- [`pymc_forecast.forecaster`](forecaster.md) — Forecaster classes: `Forecaster` (ADVI), `HMCForecaster` (NUTS), `PathfinderForecaster`.
- [`pymc_forecast.prediction`](prediction.md) — Posterior-predictive plumbing: `forecast` (with `truth`, the log density `forecast_logp`), `predict_in_sample`, `thin_draws`.
- [`pymc_forecast.evaluate`](evaluate.md) — Rolling/expanding-window backtesting: `backtest`, `BacktestResult`, `results_to_dataframe`.
- [`pymc_forecast.metrics`](metrics.md) — Dim-aware forecast metrics: CRPS, pinball, interval score, coverage, MASE, `evaluate_forecast`.
- [`pymc_forecast.stacking`](stacking.md) — Model stacking: `stacking_cells`, weights by CRPS (`crps_stacking_weights`) and by log score (`stacking_weights`), `stack_forecasts`.
- [`pymc_forecast.features`](features.md) — Feature builders: Fourier design matrices and periodic tiling.
- [`pymc_forecast.datasets`](datasets.md) — Example datasets: BART ridership, Victoria electricity demand, US macro growth, US inflation, the US business cycle, and the M5 evaluation panel.
- [`pymc_forecast.data`](data.md) — Labeled-array helpers: normalization to `DataArray`, time-index extension, alignment checks.
- [`pymc_forecast.names`](names.md) — Names and sample dims: the `Stacking` names, `RECOGNIZED_SAMPLE_DIMS`, `value_dims`, `flatten_samples`.
- [`pymc_forecast.priors`](priors.md) — pymc-extras `Prior` interop: declarative, user-injectable priors for the model primitives.
- [`pymc_forecast.gaussian`](gaussian.md) — Time-correlated Gaussian observation noise: `predict_mvn` and the explicit Gaussian conditional.
- [`pymc_forecast.markov`](markov.md) — Scan-based Markov latents: `markov_series`.
- [`pymc_forecast.ssoe`](ssoe.md) — Observation-driven recursions: `ssoe` and `SSOEResult`.
- [`pymc_forecast.statespace`](statespace.md) — pymc-extras statespace interop: `StatespaceModel` and `StatespaceForecaster`.
- [`pymc_forecast.exceptions`](exceptions.md) — The package's error taxonomy.

```{toctree}
:hidden:
:maxdepth: 1

model
fit
forecaster
prediction
evaluate
metrics
stacking
features
datasets
data
names
priors
gaussian
markov
ssoe
statespace
exceptions
```
