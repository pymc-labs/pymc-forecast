import importlib
import sys

import pytest

import pymc_forecast
from pymc_forecast import OptionalDependencyError


def test_version() -> None:
    assert pymc_forecast.__version__


def test_every_metric_is_a_public_export() -> None:
    for name in pymc_forecast.metrics.__all__:
        assert name in pymc_forecast.__all__
        assert getattr(pymc_forecast, name) is getattr(pymc_forecast.metrics, name)


def test_datasets_without_pooch_names_the_extra(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "pooch", None)
    monkeypatch.delitem(sys.modules, "pymc_forecast.datasets", raising=False)
    with pytest.raises(OptionalDependencyError, match=r"pymc-forecast\[datasets\]"):
        importlib.import_module("pymc_forecast.datasets")
