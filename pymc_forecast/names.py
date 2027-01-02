"""Names of dims, coordinates and variables, and the sample dims of a labeled array.

:class:`Stacking` holds the names that the stacking functions add. The
functions of :mod:`pymc_forecast.stacking` find their inputs by these names
and write them on their results, and user code types them, as in
``cells["draws"]`` or ``terms.mean(["window", "step"])``. A rename is a
breaking change.

:data:`RECOGNIZED_SAMPLE_DIMS` lists the sample dims of a labeled array,
:func:`value_dims` returns its other dims, and :func:`flatten_samples`
returns the draws as NumPy with the sample dims stacked into the first axis.
The metrics, the backtest and the stacking functions read draws through
them.

The names of the prediction outputs are module constants elsewhere: the dims
in :mod:`pymc_forecast.data`, the variables in :mod:`pymc_forecast.model` and
:mod:`pymc_forecast.prediction`.
"""

from typing import Final

import numpy as np
import xarray as xr

from pymc_forecast.data import FUTURE_DIM, SAMPLE_DIMS, STEP_DIM

__all__ = ["RECOGNIZED_SAMPLE_DIMS", "Stacking", "flatten_samples", "value_dims"]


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


RECOGNIZED_SAMPLE_DIMS: Final = (*SAMPLE_DIMS, Stacking.SAMPLE)
"""Dim names recognized as sample dims of a labeled array.

``chain`` and ``draw`` are :data:`~pymc_forecast.data.SAMPLE_DIMS`, the pair
that every prediction output has. ``sample`` is one flat dim of draws, such
as the one that :func:`~pymc_forecast.stacking.stacking_cells` writes.
"""


def value_dims(array: xr.DataArray) -> tuple[str, ...]:
    """Return the value dims of a labeled array: its dims that are not sample dims.

    Parameters
    ----------
    array : xarray.DataArray
        Draws, such as a prediction.

    Returns
    -------
    tuple of str
        The dims of ``array`` that are not in :data:`RECOGNIZED_SAMPLE_DIMS`,
        in their order.
    """
    return tuple(dim for dim in array.dims if dim not in RECOGNIZED_SAMPLE_DIMS)


def flatten_samples(array, called: str = "array") -> np.ndarray:
    """Return ``array`` as NumPy with one sample axis first.

    Parameters
    ----------
    array : xarray.DataArray or array_like
        Draws. A labeled ``array`` has its sample dims stacked into the first
        axis, ahead of its value dims in their order. Other input is taken
        as it is.
    called : str, default "array"
        How the error message names ``array``, such as ``"prediction"``.

    Returns
    -------
    numpy.ndarray
        The draws. For a labeled ``array``, the first axis has one entry per
        draw and the other axes are the value dims.

    Raises
    ------
    ValueError
        If a labeled ``array`` has no sample dim.
    """
    if not isinstance(array, xr.DataArray):
        return np.asarray(array)
    sample_dims = [dim for dim in array.dims if dim in RECOGNIZED_SAMPLE_DIMS]
    if not sample_dims:
        msg = (
            f"a labeled {called} needs a sample dimension (one of {RECOGNIZED_SAMPLE_DIMS}); "
            f"got dims {array.dims}"
        )
        raise ValueError(msg)
    values = array.transpose(*sample_dims, *value_dims(array)).values
    return values.reshape(-1, *values.shape[len(sample_dims) :])
