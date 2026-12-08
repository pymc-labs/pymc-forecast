import pymc_forecast


def test_version() -> None:
    assert pymc_forecast.__version__


def test_make_mase_is_a_public_export() -> None:
    assert "make_mase" in pymc_forecast.__all__


def test_every_metric_is_a_public_export() -> None:
    for name in pymc_forecast.metrics.__all__:
        assert name in pymc_forecast.__all__
        assert getattr(pymc_forecast, name) is getattr(pymc_forecast.metrics, name)
