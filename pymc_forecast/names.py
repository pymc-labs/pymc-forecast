"""Names of the dims, coordinates and variables that the stacking functions add.

The functions of :mod:`pymc_forecast.stacking` find their inputs by these
names and write them on their results, and user code types them, as in
``cells["draws"]`` or ``terms.mean(["window", "step"])``. A rename is a
breaking change.

The names of the prediction outputs are module constants elsewhere: the dims
in :mod:`pymc_forecast.data`, the variables in :mod:`pymc_forecast.model` and
:mod:`pymc_forecast.prediction`.
"""

from typing import Final

from pymc_forecast.data import FUTURE_DIM, STEP_DIM

__all__ = ["Stacking"]


class Stacking:
    """Names that :mod:`pymc_forecast.stacking` reads and writes.

    Attributes
    ----------
    SAMPLE : str
        ``"sample"``, the dim of the forecast draws in the cells.
    WINDOW : str
        ``"window"``, the dim of the test windows, with the positions
        ``0, 1, ...`` as coordinate.
    STEP : str
        ``"step"``, the dim of the forecast steps of a test window, counted
        from 1 (:data:`~pymc_forecast.data.STEP_DIM`).
    MODEL : str
        ``"model"``, the dim of the models, with their names as coordinate.
    MODEL_OTHER : str
        ``"model_other"``, the second model dim of the term ``b``.
    T1 : str
        ``"t1"``, the coordinate with the first time position of each test
        window.
    T2 : str
        ``"t2"``, the coordinate with the position after the last one of
        each test window.
    TIME_FUTURE : str
        ``"time_future"``, the coordinate with the time label of each cell,
        on ``window`` and ``step`` (:data:`~pymc_forecast.data.FUTURE_DIM`).
    TRUTH : str
        ``"truth"``, the observed value of each cell.
    DRAWS : str
        ``"draws"``, the forecast draws of each model for each cell.
    LOG_DENSITY : str
        ``"log_density"``, the log predictive density of each model at the
        truth of each cell.
    LOG_DENSITY_ESS : str
        ``"log_density_ess"``, the effective sample size of that density.
    A : str
        ``"a"``, the first term of the CRPS of a mixture: the mean absolute
        error of each model.
    B : str
        ``"b"``, the second term: the mean distance between the draws of
        each pair of models.
    WEIGHTS : str
        ``"weights"``, the stacking weights.
    GAP : str
        ``"gap"``, the gap that the loop of a solver tested when it stopped.
    """

    SAMPLE: Final = "sample"
    WINDOW: Final = "window"
    STEP: Final = STEP_DIM
    MODEL: Final = "model"
    MODEL_OTHER: Final = "model_other"

    T1: Final = "t1"
    T2: Final = "t2"
    TIME_FUTURE: Final = FUTURE_DIM

    TRUTH: Final = "truth"
    DRAWS: Final = "draws"
    LOG_DENSITY: Final = "log_density"
    LOG_DENSITY_ESS: Final = "log_density_ess"
    A: Final = "a"
    B: Final = "b"
    WEIGHTS: Final = "weights"
    GAP: Final = "gap"
