"""The plotting modules must import cleanly when their optional packages are installed."""

import importlib

import pytest


@pytest.mark.parametrize("module", ["visual", "widgets"])
def test_plotting_module_imports(module):
    pytest.importorskip("matplotlib").use("Agg")
    if module == "widgets":
        pytest.importorskip("ipywidgets")
    importlib.import_module(f"pyindicators.{module}")
