# Changelog

Notable changes to pymc_forecast are recorded here, most recent first.

The dim/coord/group/variable names on prediction outputs (documented in
[docs/schema.md](docs/schema.md)) are public API: any change to them is a
breaking change, made only in a minor release and called out here.

## Unreleased

- New example notebook, *Unobserved components and the business cycle*: the
  `statsmodels` example on the trend and cycle model of Harvey and Jaeger
  (1993), written as a model function with the `pymc-extras` statespace
  components and fit with `fit_mcmc`. The notebook samples the five models of
  the example with NUTS, checks that the log-likelihood and the smoothed
  components equal those of `statsmodels`, and forecasts US output 12 quarters
  ahead. Ported from the
  [upstream example](https://juanitorduz.github.io/numpyro_forecast/docs/examples/dynestyx_unobserved_components.html).
  statsmodels joins the `notebooks` dependency group, which now asks for
  `pymc-extras` 0.20 or later on Python 3.12 and later.
- **Breaking:** `pymc_forecast.datasets` needs the new `datasets` extra,
  `pip install 'pymc-forecast[datasets]'`. The extra installs `pooch`, which
  is no longer a core dependency; without it the import raises
  `OptionalDependencyError`. The wheel no longer contains dataset files:
  `load_victoria_electricity`, `load_us_macro` and `load_us_inflation`
  download their CSV on first use, verify it by SHA-256 and keep it in the
  user cache, so the first call needs a network connection. The values do not
  change, and a checkout still reads its own copy. Ported from
  [numpyro_forecast #378](https://github.com/juanitorduz/numpyro_forecast/pull/378).
- Docs: the examples page is a gallery. Each example has a card with a figure
  from its notebook, and the cards are grouped into five sections, which also
  group the left sidebar.
- New module `pymc_forecast.stacking`: model stacking, which combines the
  forecasts of several models into one mixture with weights learned from
  backtests. `stacking_cells` stacks the results of one backtest per model
  (run with `keep_predictions=True`) into one `Dataset` with the truth, the
  forecast draws and, when every model ran with `log_score=True`, the log
  density of each truth value and its effective sample size. From the draws,
  `mixture_crps_terms`, `crps_stacking_weights` and `mixture_crps` learn and
  score weights by CRPS, which works for every model. From the log
  densities, `stacking_weights` and `log_score` do the same by log score.
  `stack_forecasts` draws sample paths from the mixture. These six functions
  take and return labeled arrays, and all seven are imported from
  `pymc_forecast.stacking`.
  Ported from
  [numpyro_forecast #390](https://github.com/juanitorduz/numpyro_forecast/pull/390);
  the reuse of MCMC fits between windows (`make_psis_fit`) is not ported.
- New module `pymc_forecast.names`. The class `Stacking` holds the names of
  the dims, coordinates and variables that the stacking functions add.
  `RECOGNIZED_SAMPLE_DIMS` lists the sample dims of a labeled array (`chain`,
  `draw`, `sample`), `value_dims` returns its other dims, and
  `flatten_samples` returns the draws as NumPy with the sample dims stacked
  into the first axis. These three were private helpers of
  `pymc_forecast.metrics`; the metrics, the backtest and the stacking
  functions now import them from this module.
- New example notebook, *Model stacking*: four models of weekly BART
  ridership, a backtest of each, stacking weights by CRPS and by log score
  learned at each forecast origin from the earlier windows, and a stacked
  forecast of the next quarter. Ported from the
  [upstream model stacking example](https://juanitorduz.github.io/numpyro_forecast/docs/examples/model_stacking.html).
- New example notebook, *Trend inflation from four US price measures with
  stochastic volatility*: a common random-walk trend, a common transitory
  shock and one gap per measure, each with its own stochastic volatility,
  written with the functional API (`innovations`, `predict`, `fit_mcmc`,
  `forecast`). The notebook forecasts core PCE inflation eight quarters ahead
  and backtests four models against the Atkeson and Ohanian random-walk
  benchmark with a `forecast_fn` closure. Ported from the
  [upstream trend-inflation example](https://juanitorduz.github.io/numpyro_forecast/docs/examples/trend_inflation.html).
  PreliZ, seaborn and graphviz join the `notebooks` dependency group.
- Add `datasets.load_us_inflation`: annualized quarterly log inflation of the
  US CPI, core CPI, PCE and core PCE price indexes from 1959Q2 to 2026Q3
  (FRED, public domain).
- `predict` no longer rejects zero-inflated and hurdle likelihoods on PyMC
  5.28 with "depends on random variables that are not model variables".
  PyMC 5.28 keeps a mixture component in their log density only to read its
  shape, and reading a shape does not draw the component. `innovations` and
  the `ssoe` noise use the same check and accept these distributions too
  ([#107](https://github.com/pymc-labs/pymc-forecast/pull/107)).
- `BacktestResult` gains a `truth` field, kept only when
  `keep_predictions=True` and `None` otherwise: the truth the window's
  `prediction` was scored against, after `transform`, on `time_future` with
  its dates and aligned with `prediction` by coordinates.
  `pit(result.prediction, result.truth)` therefore gives the probability
  integral transform (PIT) values of every window, including a shorter final
  window, with a forecaster class or a `forecast_fn` closure, and the values
  can be pooled over the windows. `results_to_dataframe` does not include
  `truth`, as it does not include `prediction`
  ([#102](https://github.com/pymc-labs/pymc-forecast/issues/102)).
- `pit(pred, truth, *, random_seed=None)` returns one probability integral
  transform (PIT) value per element of the truth, computed from the forecast
  samples with the truth counted as one more draw: (number of samples below
  the truth + U × (number of samples equal to it + 1)) / (number of
  samples + 1), with U drawn uniform on [0, 1] for each element. A calibrated
  forecast therefore gives uniform values for any number of samples, with or
  without ties, so also for a forecast of counts. A labeled prediction gives a `DataArray` on its
  value dims with its coordinates, and a NumPy prediction gives a NumPy
  array. A missing truth value, or a missing value among an element's
  samples, gives a missing PIT value. `random_seed` accepts an integer, a
  NumPy `Generator` or `None`. `pit` takes no `by`
  ([#102](https://github.com/pymc-labs/pymc-forecast/issues/102)).
- `backtest` takes a keyword-only `log_score` (default `False`, which
  changes nothing). With `True`, each window passes its truth to the
  forecaster's `forecast` as `truth` and adds `log_score`, the
  `eval_log_score` of the returned `forecast_logp`, to the window's metrics.
  It follows `by`, including the rename of `time_future` to `step`, and is a
  column of the `results_to_dataframe` table. There is no in-sample log
  score. `BacktestResult` gains a `forecast_logp` field, kept on
  `time_future` with its dates when both `keep_predictions=True` and
  `log_score=True` and `None` otherwise, from which `eval_log_score`
  reproduces the window's `log_score` or rescores it by another dim without
  refitting. Before the first fit, `log_score=True` raises `ValueError` when
  combined with `forecast_fn`, `transform`, a `var_name` other than
  `"forecast"`, or `metrics` that already name a metric `log_score`, and
  `TypeError`, as for `batch_size`, when combined with a forecaster class
  whose `forecast` has no `truth` parameter, such as `StatespaceForecaster`.
  Before the fit of each window, it raises `ValueError` when the metrics
  that `per_window_metrics` returns name a metric `log_score`
  ([#102](https://github.com/pymc-labs/pymc-forecast/issues/102)).
- `truth` raises `HorizonError`, a `ValueError`, before predictive sampling,
  with a message that names the rule that failed, for a model whose
  `forecast_logp` would be missing or wrong: `forecast` is not a random
  variable of the model (the `ssoe` models, or any `forecast` computed as a
  Deterministic); `forecast` is registered without dims, so the truth cannot
  be aligned to it; the density depends on random variables from outside the
  model (`pm.Censored`, `pm.CustomDist(dist=...)`, a parameter that is a
  Deterministic wrapping a random variable), which PyMC would only warn
  about while giving densities wrong by several nats; the density is joint
  over some of the dims of `forecast` (the horizon of a `predict_mvn` model,
  or the series of a multivariate Normal), which the message names; or the
  model already has a variable named `forecast_logp`. A `forecast`
  distribution that PyMC has no density for, such as a `pm.CustomDist` given
  only `random=`, raises PyMC's own `NotImplementedError` before predictive
  sampling. Mixture, zero-inflated and truncated likelihoods are supported.
  The state-space forecaster and forecast closures are not
  ([#102](https://github.com/pymc-labs/pymc-forecast/issues/102)).
- `eval_log_score(forecast_logp, *, by=None)` reduces `forecast_logp`, the
  log density of the truth under each sample, to a log score: the
  log-mean-exp over the sample dims for each element, then the mean over the
  other dims, or over all of them except `by`. It returns a float, or a
  `DataArray` over the `by` dims with `by`, which raises the same errors as
  on the other metrics. The score is not negated: higher is better. NumPy
  input takes the sample axis first, and a missing value in `forecast_logp`
  gives a missing score. A log density of minus infinity under every sample
  gives a score of minus infinity. Its docstring lists the caveats of the
  score: few samples, latents on the forecast horizon, and hurdle models
  ([#102](https://github.com/pymc-labs/pymc-forecast/issues/102)).
- `forecast` and the `forecast` method of `Forecaster`, `HMCForecaster` and
  `PathfinderForecaster` take `truth`, the ground-truth values over the
  forecast horizon (default `None`, which changes nothing). With it, the
  `predictions` group gains `forecast_logp`: for each draw and each element
  of `forecast`, the log density of the truth under the model, with the dims
  and coordinates of `forecast`. The public constant `FORECAST_LOGP_VAR`
  holds the name, and the output schema page lists it. For the same seed,
  the `forecast` draws with and without `truth` are the same up to
  floating-point rounding. Labeled truth, a `DataArray` or a pandas `Series`
  or `DataFrame`, is aligned to `forecast` by dim name and label
  (timezone-aware dates match as instants); the index of a pandas truth
  holds the `time_future` labels and the columns of a `DataFrame` become
  `series`. NumPy arrays and lists are positional. Truth that does not cover
  every step and batch element exactly, or that is not whole numbers for an
  integer-valued `forecast`, raises `ValueError`. A missing truth value
  gives a missing `forecast_logp`. With `truth`, `forecast_logp` is added to
  `var_names`, whether the defaults or a list of your own
  ([#102](https://github.com/pymc-labs/pymc-forecast/issues/102)).
- `backtest` takes a keyword-only `by`, with the same names as
  `evaluate_forecast`. With `by` each value in a result's `metrics` is a
  `DataArray` over the `by` dims. Without a `transform`, `by` is checked
  against the dims of the data before any fit; with one, against the dims of
  the prediction `transform` returns. Each window scores on `time_future` with
  its dates, then renames the scores' `time_future` dim to `step`, with
  integer coordinates from 1; [docs/schema.md](docs/schema.md) defines a step.
  The name `step` is public API, and the new constant `STEP_DIM` holds it. A
  metric of your own still receives `time_future` with its dates, and kept
  predictions keep their dates. Nothing
  is renamed unless `by` names `time_future`. In-sample scores
  (`eval_train=True`) use `by` without `time_future`, and are floats when
  nothing remains. `results_to_dataframe` then returns one row per window and
  per combination of the `by` coordinates, with the `by` dims as columns after
  `t0`, `t1` and `t2`; a shorter final window has fewer step rows, with no
  padding by missing values, and an in-sample value repeats on each step row
  of its window. Without `by` the results and the table are unchanged
  ([#102](https://github.com/pymc-labs/pymc-forecast/issues/102)).
- `eval_mae`, `eval_rmse`, `eval_crps`, `eval_coverage`, `eval_pinball`,
  `eval_interval_score`, the metric `make_mase` returns and
  `evaluate_forecast` take a keyword-only `by`: a value dim name of a labeled
  prediction, or a sequence of them. With `by` the prediction and the truth
  are split at each combination of the `by` coordinates and the metric is
  called on each slice. A metric then returns a `DataArray` over the `by`
  dims, in the order given and with the prediction's coordinates, and
  `evaluate_forecast` returns a `Dataset` with one variable per metric.
  `evaluate_forecast(by=...)` calls a metric that has a `by` keyword once
  with `by`, and splits the data itself for any other metric, so a metric of
  your own, `fn(pred, truth) -> float`, works there unchanged. MASE with `by`
  and labeled training data divides the MAE of each slice by the mean
  seasonal-naive error over `time` and over the dims that `by` does not keep:
  `by="series"` gives each series its own scale, so the scores are free of
  each series' units, and `by="time_future"` gives the pooled scale. The
  training series are matched by label, different labels raise `ValueError`,
  and a constant training series gets a missing value (NaN). With NumPy
  training data, MASE divides every slice by the pooled scale, and
  `mase.scale` stays the pooled scale. `by` raises `ValueError` for an
  unlabeled prediction, an empty sequence, a sample dim (`chain`, `draw`,
  `sample`), a name that is not a dim of the prediction and a dim named
  twice; the message names the offending value and lists the prediction's
  value dims. Without `by` every metric and
  `evaluate_forecast` return what they returned before, and `crps_empirical`
  is unchanged
  ([#102](https://github.com/pymc-labs/pymc-forecast/issues/102)).

## 0.4.0 (2026-11-19)

- `backtest` takes a `forecast_fn` closure, the functional backtest of
  numpyro_forecast 0.4.0. It is called once per window as
  `forecast_fn(rng, model_fn, train_data, train_covariates, full_covariates,
  num_samples, /, *, batch_size=None)`, fits the model and returns the
  forecast draws as a `DataArray` with `chain` and `draw` dims, or a `sample`
  dim stacked as by `arviz.extract`. An optional `in_sample_fn` does the same
  for `eval_train=True`; each window then calls both closures, each with its
  own generator, so a closure pair that fits in each call fits twice. With a
  closure, `num_samples` on the result is the number of draws it returned,
  `test_walltime` times the whole call and `train_walltime` is `nan`.
  `forecaster_cls` now defaults to `None`, which still means `Forecaster`.
  `forecast_fn` cannot be combined with `forecaster_cls`,
  `forecaster_options` or a `var_name` other than `"forecast"`; these
  combinations, `eval_train` without `in_sample_fn` and `in_sample_fn`
  without `eval_train` raise `ValueError` before the first fit. With a
  closure, covariates that fail the checks of `validate_alignment` (time
  labels, shared non-time dims) raise `AlignmentError` before the first fit
  ([#99](https://github.com/pymc-labs/pymc-forecast/issues/99),
  [#100](https://github.com/pymc-labs/pymc-forecast/pull/100)).
- `backtest(data=...)` accepts an `xarray.Dataset` of several observed tables
  together with `forecast_fn` and `transform`. Each table is cut at the
  forecast origin and keeps its dims and dtype. A data variable without a
  `time` dim raises `AlignmentError`, and a `Dataset` without `forecast_fn`
  or `transform` is rejected before the first fit. `as_time_index` accepts a
  `Dataset` ([#100](https://github.com/pymc-labs/pymc-forecast/pull/100)).
- `backtest(var_name=...)` selects the variable of the `predictions` group
  that is scored and kept, e.g. `mu_future` or a `revenue_future` latent.
  A `var_name` other than `"forecast"` cannot be combined with `eval_train`,
  whose in-sample score is of `obs`. A name missing from the group raises a
  `KeyError` that lists the variables there. The docstring of `backtest` now
  states the calls it makes on `forecaster_cls`
  ([#100](https://github.com/pymc-labs/pymc-forecast/pull/100)).
- `backtest(random_seed=...)` accepts a `numpy.random.Generator` or a
  `numpy.random.SeedSequence`; each window gets a child from its `spawn`.
  Forecaster classes still get `int` seeds, the closures get generators.
  Integer seeds give the same forecaster seeds as before, and a fresh
  `default_rng(seed)` or `SeedSequence(seed)` gives the same results as
  `seed` ([#100](https://github.com/pymc-labs/pymc-forecast/pull/100)).
- `backtest(batch_size=...)` is passed to the closures, and to the
  `forecast` and `predict_in_sample` methods of `forecaster_cls` when set. A
  class whose methods do not accept it, such as `StatespaceForecaster`, is
  rejected with `TypeError` before the first fit
  ([#100](https://github.com/pymc-labs/pymc-forecast/pull/100)).
- `numpy>=1.25` is now a stated requirement (`Generator.spawn`)
  ([#100](https://github.com/pymc-labs/pymc-forecast/pull/100)).

- ``predict`` left-aligns a length-``duration`` latent across batch dims. A
  1-d time effect on a square panel is no longer broadcast as a series effect,
  so both ``mu`` and the observation log-probability follow the time axis.
  The same holds for any time-major latent with fewer axes than the panel,
  such as ``(duration, 1)`` or ``(duration, n_region)`` with
  ``dims=("region", "store")``. A 0-d latent now raises ``HorizonError``
  instead of an ``IndexError``
  ([#86](https://github.com/pymc-labs/pymc-forecast/pull/86)).

- Fix ``fourier_features`` on NumPy and Python scalar phases: a 0-d position
  such as ``np.int64(10)`` or ``10.0`` is one phase, not an indexing error.
  A built-in ``int`` is still a duration. A boolean ``time`` (``True``,
  ``np.bool_(True)``) now raises ``TypeError`` instead of being read as a
  duration of one or a phase of one
  ([#83](https://github.com/pymc-labs/pymc-forecast/pull/83)).
- Nested ``Prior`` parameters are name-aligned to each segment's dims. A
  hyper-prior dimmed on ``"a"`` no longer trailing-broadcasts onto the last
  dim of ``("time", "a", "b")`` or of the forecast segment, and the same RV
  is shared. Observation likelihoods use the same alignment. A
  ``centered=False`` nested prior is included: it name-aligns instead of
  raising when the parameter is not a raw tensor
  ([#88](https://github.com/pymc-labs/pymc-forecast/pull/88)).

- `make_mase` accumulates the seasonal-naive scale in float64. Integer and
  low-precision training series no longer wrap into a negative or hugely
  inflated scale. A boolean training series now yields a scale instead of a
  ``TypeError``. A NaN or infinity in ``train_data`` now raises ``ValueError``
  instead of returning NaN for every score, and the factory exposes the scale
  as ``mase.scale`` ([#84](https://github.com/pymc-labs/pymc-forecast/pull/84)).

- `as_dataarray` ignores scalar pandas axis names. A named index or columns
  axis is no longer treated as an xarray dimension, so `set_index("date")`
  and a square frame whose index is named `covariate` keep the `time` /
  `series` / `covariate` dims. Timezone and frequency on a named
  `DatetimeIndex` are preserved. A Series whose own name equals a dim name
  (`"time"`, `"series"`, ...) is returned unnamed, so `to_dataset()` works
  ([#87](https://github.com/pymc-labs/pymc-forecast/pull/87)).

- `predict_in_sample` and `forecast` raise `AlignmentError` when a posterior's
  non-sample coordinates differ in labels or order from the model, instead of
  replaying that posterior positionally and stamping the model's coordinates
  on the result. A posterior that has no coordinate for a labeled model dim is
  rejected too, as is a posterior labeled by a model coordinate for a variable
  the model declares without dims (`shape=`). A model dim registered with a
  length but no labels is checked by length only. A tz-aware `DatetimeIndex`
  is compared as a pandas index, so a matching zone is not rejected as naive
  UTC. An unlabeled `shape=` variable cannot be checked, so reordering the
  data behind one still replays positionally.

  Breaking for the functional `forecast`: the posterior's in-sample `time`
  must equal the `data` window. Models built with `predict()` record `mu`
  (and `expected_observation`) over that window, so forecasting from a later
  origin with a posterior fitted on an earlier window now raises instead of
  running; refit on the new window. `Forecaster.forecast` always uses its
  training data and is unaffected
  ([#89](https://github.com/pymc-labs/pymc-forecast/pull/89)).

- Keep a single-zone time index's timezone and clock. Time helpers, model
  coords, and forecast outputs no longer rebuild a timezone-aware
  ``DatetimeIndex`` through ``np.asarray`` or ``.values``, which shifted the
  clock to naive UTC and made later comparisons raise ``AlignmentError``.
  Two aware indexes are compared as instants: a future index or covariates in
  another zone (or the same zone from another tz library, e.g. ``zoneinfo``
  versus ``pytz``) are converted to the training data's zone instead of
  becoming an object index. A future index built on another zone's calendar
  can land off the training grid (UTC midnights on New York daily data become
  ``19:00-05:00``); localize it in the training zone to keep the grid.
  ``forecast(future_covariates=)`` uses that converted index, so a future
  covariate frame in another zone no longer crashes inside
  ``xarray.concat``. A naive index beside an aware one used
  to match after the zone was stripped to naive UTC; it now raises
  ``AlignmentError`` telling you to localize both sides, instead of being
  reported as a generic misalignment. Time coords are compared independent
  of datetime resolution, so data at ``datetime64[s]`` aligns with
  covariates at ``datetime64[ns]`` on pandas 2 too. Prediction outputs and
  posterior draws (every ``draw_posterior`` result) carry
  ``time``/``time_future`` as a tz-aware ``DatetimeIndex``, so ``.sel`` by
  date string and ``.resample`` work. ``FitResult.idata`` keeps the object
  index PyMC returns, because ArviZ summaries and plots reject a tz-aware
  ``DatetimeIndex`` coord.
  Statespace ``forecast`` stamps ``time_future`` without treating the
  training index name ``"time"`` as that dimension
  ([#85](https://github.com/pymc-labs/pymc-forecast/pull/85)).
- Breaking: ``Horizon.from_data`` stores ``time``/``time_future`` as a
  ``pandas.Index`` (timezone included) instead of a ``numpy.ndarray``. Model
  code that applies ndarray-only operations to them (e.g. ``h.time[:, None]``)
  should call ``np.asarray`` first, which drops the timezone
  ([#85](https://github.com/pymc-labs/pymc-forecast/pull/85)).
- uv-managed development environments are constrained to
  `certifi>=2026.10.19` (`[tool.uv] constraint-dependencies`), so they do not
  resolve a certifi CA bundle from before the eMudhra/emSign incident. The
  package's runtime dependencies are unchanged
  ([#68](https://github.com/pymc-labs/pymc-forecast/pull/68)).
- Docs: notebook figures no longer render vertically stretched. Retina outputs
  carry `width`/`height` attributes; the theme capped the width but kept the
  fixed height. `docs/_static/custom.css` sets `height: auto` on cell-output
  images ([#66](https://github.com/pymc-labs/pymc-forecast/pull/66)).
- Docs: every public function, class, method, and property now has a complete
  NumPy-style docstring: typed `Parameters` (the API reference shows no type
  hints, so these are the only types it renders), `Returns`, `Raises`, and
  `Warns`. Incorrect statements were fixed, for example: `backtest` windows
  are positional slices, `load_m5(cache_dir=...)` downloads into that directory,
  `make_mase` pools one scale across all series, and `periodic_repeat` needs
  `period=` for every PyTensor input
  ([#67](https://github.com/pymc-labs/pymc-forecast/pull/67)).

## 0.3.0 (2026-10-05)

- Refresh the example-notebook gallery: shared ArviZ darkgrid style, 94% HDI as the ArviZ interval default, retina figures, and cycle colors (`C0`, `C1`, ...) instead of named series colors. `black` reference series are unchanged. Notebooks were re-executed at full sampling settings; CI still smoke-tests.

- Add an executed VAR example. Impulso fits the model; `backtest` scores the
  density forecasts per fold and per series, with expanding-window forecast
  plots. Impulso is a `docs` and `notebooks` dependency, not a core dependency.
- Add `datasets.load_us_macro`: the quarterly US real GDP, consumption and
  investment levels (statsmodels `macrodata`, public domain), bundled as a CSV.
- Docs: enable the MyST `dollarmath` and `amsmath` extensions, so `$...$` and
  `$$...$$` math in the example notebooks renders instead of showing as text.

- New example notebook — *Demand forecasting with a censored likelihood*: an
  AR(2) whose lag filter and likelihood distinguish stockouts from a known
  capacity cap, ported from the
  [upstream censored-demand example](https://juanitorduz.github.io/numpyro_forecast/docs/examples/censored_demand.html).
  CI executes the reduced window.
- Add `load_m5` and an M5 forecasting example. `load_m5` downloads the
  competition files once and returns labeled `(time, series)` sales and
  price panels plus the identifier, calendar, and official-weight tables.
  The notebook defines the 12-level hierarchy, the competition scores
  (weighted scaled CRPS and WSPL), and the three starter-kit reconciliation
  models; the formulas follow the Pyro kit as ported by numpyro_forecast.
  Inference is mean-field ADVI through `Forecaster` (JAX backend), not the
  kit's clipped minibatch SVI, so posterior draws are not expected to match
  a NumPyro run. The notebook checks the official weights on the full panel,
  then fits an 84-series subset on which all 12 levels are distinct sets of
  series (three best sellers per department in four stores), inspects the
  posteriors with ArviZ, backtests the three models on the kit's three
  windows with `backtest`, and scores the holdout. CI reruns the notebook
  on a synthetic panel and does not download the competition files.
- Fix `StatespaceForecaster.forecast` and `predict_in_sample` on current
  pymc-extras (verified on 0.15.1): the thinned posterior now carries the
  fit's `observed_data` and `constant_data` groups, which pymc-extras reads
  to recover the fit coords, observed data, and exogenous inputs.
- **Breaking** ([#57](https://github.com/pymc-labs/pymc-forecast/issues/57)).
  This cutover ships in `0.3.0`; `0.2.0` does not include it. Prediction
  schema names did not change.
  - Model signature `(h, covariates)` to `(covariates, data=None)`.
  - `ForecastingModel.model(self, h, covariates)` to `model(self, covariates, data=None)`.
  - `time_series` removed. Use `innovations`. A `.dist()` or a pymc-extras `Prior`, not an `RVFactory`. A `.dist()`'s parameters broadcast against `("time", *dims)`, so per-series scales and multivariate dists work. A model variable passed where a `.dist()` is expected (e.g. `pm.Normal("raw", ...)`), or a `.dist()` whose parameters depend on random variables that are not in the model, is rejected at registration with the offending name.
  - `markov_time_series` removed. Use `markov_series`. No `advance`.
  - `Horizon.from_arrays` removed. Use `Horizon.from_data`.
  - `ssoe(h, name, init, mean, update, noise_fn, *, y=..., params=...)` becomes `ssoe(h, name, y, init, mean, update, noise, xs=None, *, params=..., dims=...)`. `y=None` still means `h.data`. `noise` is an unnamed, zero-centered `.dist()` (the location of `Normal` / `StudentT` noise is checked) or a `Prior` with constant parameters. A `Prior` with `Prior`-valued parameters is rejected: its hyper-priors would exist only on the forecast horizon and never be fitted. Create the scale in the model body, use it in the observation, and pass `pm.Normal.dist(0, sigma)`. Its parameters broadcast against `("time_future", *dims)`.
  - `predict`'s second argument is no longer only a 4-argument factory. A callable with four positional parameters `(name, latent, dims, observed)` is the factory, whatever their names or defaults. Other callables take the 1-argument `segment_latent -> .dist()` path: the latent is their first positional argument, so a bare PyMC `.dist` classmethod is accepted only when that argument is `mu` (e.g. `pm.Poisson.dist`; `pm.StudentT.dist` is rejected because it takes `nu` first). The callable is called once per segment and must not create model variables. A zero-centered `.dist()` is accepted for `Normal` and `StudentT`.
  - Functional fitters: `fit_vi`, `fit_mcmc`, `fit_pathfinder`, `FitResult`, `draw_posterior`. The classes call those functions. Like the classes, the fitters drop covariate rows past the training window. Constructors and attributes did not change. A `model=` passed to a fitter must be a training-window model; one with `forecast` or `*_future` free variables is rejected before sampling. A VI `FitResult` keeps `idata=None`; pass the `Dataset` returned by `draw_posterior` to `forecast`.

- Add `ssoe` and `SSOEResult` for observation-driven recursions with named inputs, shared training/forecast updates, and fresh future errors under posterior replay.
- Add executed ARMA, intermittent-demand and inference-comparison notebooks;
  refactor Holt-Winters to use `ssoe`, expose conditional future means, and
  center initial seasonality to distinguish it from the initial level.

- Schema addition — conditional expected observation: models can pass
  `expected_observation=` to `predict(...)` to emit `expected_observation` /
  `expected_observation_future` (exported as
  `pymc_forecast.EXPECTED_OBSERVATION_VAR` /
  `EXPECTED_OBSERVATION_FORECAST_VAR`) alongside the existing `mu` /
  `mu_future`. These carry `E[Y | parameters, latent state, covariates]` in
  observed outcome units, so GLM-style models can expose outcome-scale
  expectations while `mu` stays the link-scale latent predictor. Both new
  names are reserved unconditionally: a model body that defines its own
  variable under either name now raises `HorizonError`, whether or not it uses
  the new argument ([#52](https://github.com/pymc-labs/pymc-forecast/issues/52)).
- Preserve supplied posterior draw coordinates when `batch_size=` splits
  predictive sampling into blocks, including the expected-observation outputs.
  Unlabeled posterior datasets receive continuous default draw indices.
- Broadcast recorded predictors over the full panel before splitting the
  horizon, avoiding a PyTensor 3.3 shape error for singleton panel axes.
- Validate non-time dimensions and coordinates on every forecast covariate
  input path and shared panel dimensions during model construction. Reordered
  or renamed features now raise before posterior sampling instead of silently
  resampling fitted coefficients; invalid future time coordinates also raise.
- Align labeled forecast metrics on matching time/series coordinates, rejecting
  different or duplicate labels and incompatible shapes. CRPS now calculates
  in float64 to avoid overflow for integer counts and low-precision samples.
- Support `horizon=` with pandas `PeriodIndex` and preserve stored datetime
  frequencies for short training series. Reject empty/non-increasing indices
  and invalid forecast/backtest window sizes with actionable errors.
- Require `xarray>=2024.10` for `DataTree` support. CI tests the installed wheel
  without optional extras, against both current and minimum direct dependencies.
  Add a conjugate-posterior accuracy regression test for JAX ADVI.

- GPU variational inference: `Forecaster(..., backend="jax")` optimizes PyMC's
  mean-field ADVI objective with a JAX-native `lax.scan` (on GPU when a CUDA
  JAX is installed) and returns the usual PyMC approximation; requires the new
  `jax` extra ([#47](https://github.com/pymc-labs/pymc-forecast/issues/47)).
- Batched predictive sampling: `forecast(...)` and `predict_in_sample(...)`
  (module functions and forecaster methods) accept `batch_size=` to process
  the posterior in consecutive draw blocks, and `draw_posterior(...,
  batch_size=N)` bounds the peak allocation of posterior sampling on
  VI backends — together the port of upstream's chunk-and-offload prediction
  ([numpyro_forecast#65](https://github.com/juanitorduz/numpyro_forecast/pull/65),
  [#47](https://github.com/pymc-labs/pymc-forecast/issues/47)).
- New example notebook — *Forecasting retail demand under stockouts*: the
  FreshRetailNet-50K panel with a hierarchical damped-trend model and a
  floored saturating availability factor for censored demand, ported from
  [the upstream blog post](https://juanitorduz.github.io/fresh_retail_stockout/)
  ([#47](https://github.com/pymc-labs/pymc-forecast/issues/47)).

## 0.2.0 (2026-07-14)

- Schema addition — noise-free latent predictor: prediction outputs of models
  registered through `predict()` now carry the draw-level latent before
  observation noise, as `mu` in `posterior_predictive` and `mu_future` in
  `predictions` (constants `MU_VAR` / `MU_FORECAST_VAR`). The names `mu` and
  `mu_future` are now reserved; a model body defining them raises a clear
  error ([#36](https://github.com/pymc-labs/pymc-forecast/issues/36)).
- Draw-coherent predictions: `forecast(...)` and `predict_in_sample(...)` on
  every forecaster accept `posterior=` (typically from `draw_posterior()`) to
  condition several predictive calls on the same posterior draws; mutually
  exclusive with `num_samples`
  ([#37](https://github.com/pymc-labs/pymc-forecast/issues/37)).
- `Forecaster` warns (`UserWarning`) when the ELBO loss is still clearly
  descending at the end of the fit — VI results should be convergence-checked
  (`fc.losses`) before use
  ([#38](https://github.com/pymc-labs/pymc-forecast/issues/38)).
- Uniform constructor surface: every forecaster (including
  `StatespaceForecaster`) accepts `progressbar=` directly (the escape-hatch
  kwargs still accept it for compatibility; passing both raises), and all
  support a deferred fit — construct without data, then
  `fc.fit(data, covariates)` (returns `self`; refitting reuses the backend
  configuration). Predictive calls on an unfitted forecaster raise the new
  `NotFittedError`, and `is_fitted` reports the state
  ([#39](https://github.com/pymc-labs/pymc-forecast/issues/39)).

## 0.1.0 (2026-07-14)

Five features aimed at making the package cleanly wrappable as a model
provider (e.g. by CausalPy):

- Horizon-agnostic predict: `forecast(future_index=...)` samples over an
  arbitrary — even irregular — later time index supplied at forecast time;
  the horizon length is derived from it, never fixed at fit
  ([#22](https://github.com/pymc-labs/pymc-forecast/issues/22)).
- Covariate-conditioned forecasts from a future-only frame:
  `forecast(future_covariates=...)` appends predict-time covariate rows to
  the training covariates after strict structural validation (matching dims,
  covariate names and order, time index strictly after training)
  ([#19](https://github.com/pymc-labs/pymc-forecast/issues/19)).
- Draw-level output contract: variables in the `predictions` and
  `posterior_predictive` groups always retain full `chain`/`draw` samples,
  and `prediction_samples()` extracts the samples `Dataset` from any result
  shape ([#20](https://github.com/pymc-labs/pymc-forecast/issues/20)).
- The prediction output schema (dims `chain`/`draw`/`time`/`time_future`,
  groups `predictions`/`posterior_predictive`, variables `obs`/`forecast`/
  `{name}_future`) is documented ([docs/schema.md](docs/schema.md)) and
  covered by contract tests; the name constants `OBS_VAR`, `FORECAST_VAR`,
  `CHAIN_DIM`, `DRAW_DIM`, and `SAMPLE_DIMS` are exported at the package
  level ([#21](https://github.com/pymc-labs/pymc-forecast/issues/21)).
- User-injectable priors: pymc-extras `Prior` objects are accepted by
  `time_series`/`predict` (nested hyper-priors are shared across the
  train/forecast split so replay semantics hold), and the `PriorConfig`
  mixin gives `ForecastingModel` and `StatespaceModel` overridable
  `default_priors` + a `priors=` constructor argument
  ([#23](https://github.com/pymc-labs/pymc-forecast/issues/23)).

## 0.0.1 (2026-07-10)

- Initial release: train/forecast plumbing (`Forecaster`, `HMCForecaster`,
  `PathfinderForecaster`, `StatespaceForecaster`), model-building primitives
  (`time_series`, `predict`, `predict_mvn`, `markov_time_series`),
  backtesting, and dim-aware metrics.
