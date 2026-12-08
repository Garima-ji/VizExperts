"""Shared pytest options: tests marked `slow` run only with --runslow (or VIZ_RUNSLOW=1)."""

import os

import pytest


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False,
                     help="also run tests marked slow (DINOv2, full registration of every photo)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow") or os.environ.get("VIZ_RUNSLOW") == "1":
        return
    skip = pytest.mark.skip(reason="slow: run with --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
