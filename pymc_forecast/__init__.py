"""PyMC-Forecast: Bayesian time-series forecasting with PyMC.

A PyMC port of `numpyro_forecast <https://github.com/juanitorduz/numpyro_forecast>`_,
redesigned around PyMC idioms: named dims/coords everywhere,
``xarray.DataTree`` / ``arviz.InferenceData`` results, and inference via PyMC
core and pymc-extras.
"""

from pymc_forecast.data import (
    CHAIN_DIM,
    DRAW_DIM,
    FUTURE_DIM,
    SAMPLE_DIMS,
    STEP_DIM,
    TIME_DIM,
    as_dataarray,
    concat_covariates,
    concat_time_index,
    extend_time_index,
    null_covariates,
)
from pymc_forecast.evaluate import (
    BacktestResult,
    backtest,
    results_to_dataframe,
)
from pymc_forecast.exceptions import (
    AlignmentError,
    BacktestWindowError,
    HorizonError,
    MethodResolutionError,
    NotFittedError,
    OptionalDependencyError,
    PymcForecastError,
)
from pymc_forecast.features import fourier_features, periodic_repeat
from pymc_forecast.fit import (
    FitResult,
    draw_posterior,
    fit_mcmc,
    fit_pathfinder,
    fit_vi,
)
from pymc_forecast.forecaster import (
    Forecaster,
    HMCForecaster,
    PathfinderForecaster,
)
from pymc_forecast.gaussian import conditional_mvn, predict_mvn
from pymc_forecast.markov import markov_series
from pymc_forecast.metrics import (
    DEFAULT_METRICS,
    crps_empirical,
    eval_coverage,
    eval_crps,
    eval_interval_score,
    eval_log_score,
    eval_mae,
    eval_pinball,
    eval_rmse,
    evaluate_forecast,
    make_mase,
    pit,
)
from pymc_forecast.model import (
    EXPECTED_OBSERVATION_FORECAST_VAR,
    EXPECTED_OBSERVATION_VAR,
    FORECAST_VAR,
    MU_FORECAST_VAR,
    MU_VAR,
    OBS_VAR,
    ForecastingModel,
    Horizon,
    build_model,
    innovations,
    predict,
)
from pymc_forecast.prediction import (
    FORECAST_LOGP_VAR,
    forecast,
    predict_in_sample,
    prediction_samples,
    thin_draws,
)
from pymc_forecast.priors import PriorConfig
from pymc_forecast.ssoe import SSOEResult, ssoe
from pymc_forecast.statespace import StatespaceForecaster, StatespaceModel

__version__ = "0.4.0"

__all__ = [
    "CHAIN_DIM",
    "DEFAULT_METRICS",
    "DRAW_DIM",
    "EXPECTED_OBSERVATION_FORECAST_VAR",
    "EXPECTED_OBSERVATION_VAR",
    "FORECAST_LOGP_VAR",
    "FORECAST_VAR",
    "FUTURE_DIM",
    "MU_FORECAST_VAR",
    "MU_VAR",
    "OBS_VAR",
    "SAMPLE_DIMS",
    "STEP_DIM",
    "TIME_DIM",
    "AlignmentError",
    "BacktestResult",
    "BacktestWindowError",
    "FitResult",
    "Forecaster",
    "ForecastingModel",
    "HMCForecaster",
    "Horizon",
    "HorizonError",
    "MethodResolutionError",
    "NotFittedError",
    "OptionalDependencyError",
    "PathfinderForecaster",
    "PriorConfig",
    "PymcForecastError",
    "SSOEResult",
    "StatespaceForecaster",
    "StatespaceModel",
    "__version__",
    "as_dataarray",
    "backtest",
    "build_model",
    "concat_covariates",
    "concat_time_index",
    "conditional_mvn",
    "crps_empirical",
    "draw_posterior",
    "eval_coverage",
    "eval_crps",
    "eval_interval_score",
    "eval_log_score",
    "eval_mae",
    "eval_pinball",
    "eval_rmse",
    "evaluate_forecast",
    "extend_time_index",
    "fit_mcmc",
    "fit_pathfinder",
    "fit_vi",
    "forecast",
    "fourier_features",
    "innovations",
    "make_mase",
    "markov_series",
    "null_covariates",
    "periodic_repeat",
    "pit",
    "predict",
    "predict_in_sample",
    "predict_mvn",
    "prediction_samples",
    "results_to_dataframe",
    "ssoe",
    "thin_draws",
]
