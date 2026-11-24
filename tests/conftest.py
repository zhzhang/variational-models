"""Shared test configuration.

Every module test asks for the ``impl`` fixture and loads code through it:

    def test_something(impl):
        kl = impl("m0_kl")
        ...

By default ``impl`` loads the reference code in ``varcourse.solutions``.
Run ``uv run pytest --impl=exercises`` (or set ``VARCOURSE_IMPL=exercises``) to run the
same tests against your own implementations in the top-level ``exercises/``
package instead.
"""
from __future__ import annotations

import importlib
import os

import numpy as np
import pytest

PACKAGES = {
    "solutions": "varcourse.solutions",
    "exercises": "exercises",
}


def pytest_addoption(parser):
    parser.addoption(
        "--impl",
        action="store",
        default=os.environ.get("VARCOURSE_IMPL", "solutions"),
        choices=sorted(PACKAGES),
        help="Which implementation to test: the reference solutions or your exercises.",
    )


def pytest_report_header(config):
    return f"varcourse implementation under test: {config.getoption('--impl')}"


@pytest.fixture(scope="session")
def impl(request):
    package = PACKAGES[request.config.getoption("--impl")]

    def load(module_name: str):
        return importlib.import_module(f"{package}.{module_name}")

    return load


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture(autouse=True)
def _seed_torch():
    try:
        import torch
    except ImportError:  # pragma: no cover
        return
    torch.manual_seed(0)
