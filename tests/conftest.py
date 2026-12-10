"""Shared fixtures.

The ``backend`` fixture parameterises every test that takes it over the
backends that are **implemented in this checkout**
(:func:`omnitool.backends.available`), never over names the spec merely
reserves (ADR 0005), so an unbuilt backend produces no xfails or skips.
``cuda`` is additionally skipped when CuPy or a device is
absent, so the same files run on a laptop, in GitHub Actions and on the
self-hosted 4090 runner.

The ``rodas5p_backend`` fixture is the same over the backends that implement
``method="rodas5p"`` (``available("rodas5p")``), with the same ``--backend``
filter, ``gpu`` mark and device skip. While no backend implements a method,
pytest reports each test that takes its fixture as one skipped item (empty
parameter set), never as an xfail.

The ``group_sum_backend`` fixture runs over the backends that implement
``method="rodas5p"`` and also have group sums
(``available_group_sums()``). Every test that passes ``groups`` takes it
(Phase 1 spec §8), so a backend whose group sums are not built yet runs
everything else and is never asked for them.

Restrict with ``pytest --backend cpu``.
"""

from __future__ import annotations

import pytest

import omnitool.backends


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--backend",
        action="append",
        choices=omnitool.backends.KNOWN,
        default=None,
        help="restrict the backend fixture to these backends (repeatable)",
    )


def cuda_available() -> bool:
    try:
        import cupy  # type: ignore[import-not-found]
    except ImportError:
        return False
    try:
        return int(cupy.cuda.runtime.getDeviceCount()) > 0
    except Exception:  # driver missing, no device, etc.
        return False


# fixture name -> the method whose implementing backends it runs over
BACKEND_FIXTURES: dict[str, str] = {
    "backend": "dopri5",
    "rodas5p_backend": "rodas5p",
    "group_sum_backend": "rodas5p",
}
GROUP_SUM_FIXTURES: frozenset[str] = frozenset({"group_sum_backend"})
"""Fixtures that also need the backend to have group sums."""


def _backend_params(config: pytest.Config, fixture: str) -> list:
    implemented = omnitool.backends.available(BACKEND_FIXTURES[fixture])
    if fixture in GROUP_SUM_FIXTURES:
        with_sums = omnitool.backends.available_group_sums()
        implemented = tuple(name for name in implemented if name in with_sums)
    wanted = config.getoption("--backend") or list(implemented)
    params = []
    for name in implemented:
        if name not in wanted:
            continue
        marks: list[pytest.MarkDecorator] = []
        if name == "cuda":
            marks.append(pytest.mark.gpu)
            if not cuda_available():
                marks.append(pytest.mark.skip(reason="no CUDA device or CuPy not installed"))
        params.append(pytest.param(name, id=name, marks=marks))
    return params


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    for fixture in BACKEND_FIXTURES:
        if fixture in metafunc.fixturenames:
            metafunc.parametrize(fixture, _backend_params(metafunc.config, fixture))


@pytest.fixture(params=("fp32", "fp64"))
def precision(request: pytest.FixtureRequest) -> str:
    """Both precisions are first-class (ADR 0002)."""
    return request.param
