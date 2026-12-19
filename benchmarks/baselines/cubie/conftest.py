"""Shared setup of the baseline's own checks (``test_baseline.py``, ``test_ladder.py``).

pytest loads this file before any test module, so cubie's CPU simulator is
switched on, and every CUDA device hidden from the process, before anything
can import cubie. When the session ends, the process is checked for a
context on a GPU: the tests are host only.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

# Before anything can import cubie: its simulator, and no CUDA device in sight.
os.environ["NUMBA_ENABLE_CUDASIM"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import bench_cubie as bc
import problem as pb
import pytest


@pytest.fixture(scope="session")
def problem() -> pb.DopplerProblem:
    return pb.build()


@pytest.fixture(scope="session")
def eqs(problem: pb.DopplerProblem) -> bc.CubieEquations:
    return bc.cubie_equations(problem)


@pytest.fixture(scope="session")
def cubie(problem: pb.DopplerProblem, eqs: bc.CubieEquations) -> bc.Cubie:
    """cubie on its CPU simulator: the only cubie a test process ever holds."""
    return bc.Cubie(problem, eqs)


@pytest.fixture(scope="session", autouse=True)
def no_cuda_device_was_opened() -> Iterator[None]:
    """After the last test: the switches still stand and no context of this process exists."""
    yield
    assert os.environ["NUMBA_ENABLE_CUDASIM"] == "1"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    assert not bc.own_process_on_gpu(), "the test process holds a context on a GPU"
