% To add an example, add its notebook to the toctree and a card to the grid of one section.
% The card image is the first PNG figure of the cell tagged `thumbnail`, or else the last PNG
% figure of the notebook. `docs/conf.py` writes it at build time.

# Examples

Executed end-to-end and re-run in CI with reduced sampling settings.

## Introductory examples

```{toctree}
:hidden:
:caption: Introductory examples

forecasting_univariate
inference_methods_comparison
model_stacking
hierarchical_forecasting
```

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Univariate forecasting
:img-top: thumbnails/forecasting_univariate.png
:link: forecasting_univariate
:link-type: doc

Weekly BART ridership with a random-walk local level, annual Fourier seasonality, and a
Student-T likelihood; ADVI, CRPS evaluation, and a rolling-origin backtest.
:::

:::{grid-item-card} Comparing inference methods
:img-top: thumbnails/inference_methods_comparison.png
:link: inference_methods_comparison
:link-type: doc

The same ARMA model fit with NUTS, ADVI, full-rank ADVI and Pathfinder; diagnostics, timing
and scores.
:::

:::{grid-item-card} Model stacking
:img-top: thumbnails/model_stacking.png
:link: model_stacking
:link-type: doc

Four models of weekly BART ridership combined into one forecast: a backtest of each model,
stacking weights by CRPS and by log score learned at each forecast origin from the earlier
windows, and a stacked forecast of the next quarter.
:::

:::{grid-item-card} Hierarchical forecasting
:img-top: thumbnails/hierarchical_forecasting.png
:link: hierarchical_forecasting
:link-type: doc

Hourly arrivals to one BART station from all 50 origins at once: batch dims, per-series
levels and weekly seasonality, shared scales.
:::
::::

## Classical time series models

```{toctree}
:hidden:
:caption: Classical time series models

exponential_smoothing_state_space
arma
var
```

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Exponential smoothing in state-space form
:img-top: thumbnails/exponential_smoothing_state_space.png
:link: exponential_smoothing_state_space
:link-type: doc

A damped Holt-Winters single-source-of-error recursion written with the shared `ssoe`
recursion helper, fit with NUTS.
:::

:::{grid-item-card} ARMA forecasting
:img-top: thumbnails/arma.png
:link: arma
:link-type: doc

One observation/error recursion for filtering and forecasting, parameter recovery and
expanding-window evaluation.
:::

:::{grid-item-card} VAR forecasting with Impulso
:img-top: thumbnails/var.png
:link: var
:link-type: doc

A VAR(2) on quarterly US growth rates, fit by Impulso's Minnesota prior and scored with an
expanding-window backtest.
:::
::::

## Retail and intermittent demand

```{toctree}
:hidden:
:caption: Retail and intermittent demand

intermittent_demand
censored_demand
retail_stockouts
m5_forecasting
```

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Intermittent demand
:img-top: thumbnails/intermittent_demand.png
:link: intermittent_demand
:link-type: doc

Bernoulli occurrence and positive Gamma quantities, stockout zeros, a naive baseline and
full-availability scenarios.
:::

:::{grid-item-card} Censored demand
:img-top: thumbnails/censored_demand.png
:link: censored_demand
:link-type: doc

An AR(2) with a right-censored normal likelihood for a known shelf cap; stockout days are
gated out of the lag filter, and the same model trained as if the cap were an exact sale is
the baseline.
:::

:::{grid-item-card} Retail demand under stockouts
:img-top: thumbnails/retail_stockouts.png
:link: retail_stockouts
:link-type: doc

Censored demand on the FreshRetailNet-50K panel: a hierarchical damped-trend model with a
floored saturating availability factor, batched predictive sampling, and a counterfactual
demand forecast at full availability.
:::

:::{grid-item-card} M5 forecasting
:img-top: thumbnails/m5_forecasting.png
:link: m5_forecasting
:link-type: doc

Top-down, bottom-up, and middle-out reconciliation of a Walmart hierarchy: official-weight
check on the full panel, then the three starter-kit models fit, inspected, backtested with
`backtest`, and scored with the competition's weighted scaled CRPS on an 84-series panel with
all 12 levels.
:::
::::

## Macroeconomics

```{toctree}
:hidden:
:caption: Macroeconomics

trend_inflation
unobserved_components
```

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Trend inflation
:img-top: thumbnails/trend_inflation.png
:link: trend_inflation
:link-type: doc

US trend inflation from CPI, core CPI, PCE and core PCE: a common random-walk trend, a common
transitory shock and stochastic volatility, an eight-quarter forecast, and a backtest against
a random-walk benchmark.
:::

:::{grid-item-card} Unobserved components and the business cycle
:img-top: thumbnails/unobserved_components.png
:link: unobserved_components
:link-type: doc

The `statsmodels` example on Harvey and Jaeger's trend and cycle model, with the `pymc-extras`
statespace components: NUTS posteriors next to the maximum likelihood estimates, the trend and
the cycle of US output, and a 12-quarter forecast.
:::
::::

## Advanced models and extensions

```{toctree}
:hidden:
:caption: Advanced models and extensions

victoria_electricity
scan_vs_statespace_local_level
```

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Electricity demand with covariates
:img-top: thumbnails/victoria_electricity.png
:link: victoria_electricity
:link-type: doc

Victoria hourly demand with daily/weekly seasonality and a quadratic temperature response;
forecasting with full-horizon covariates.
:::

:::{grid-item-card} Local level two ways
:img-top: thumbnails/scan_vs_statespace_local_level.png
:link: scan_vs_statespace_local_level
:link-type: doc

Scan-based Markov latents vs. the `pymc-extras` statespace backend on the same model:
posterior quality, runtime, and a shared backtest.
:::
::::
