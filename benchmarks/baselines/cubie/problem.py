"""The baseline's problem: the 561-class Doppler run of ``stiffness_check.py``.

The four-level Rb ladder of ``tests/adapters/rydiqule_ladder.py`` (step 1's
rates, ADR 0017), with the probe and coupling beams counter-propagating,
RydIQule's default 561-class Doppler mesh, the RF field on at ``t = 0`` with
30 % amplitude modulation at 0.5 MHz, 4 us and 401 save points
(``docs/handoff/repo-seeds/stiffness_check.py``).

Nothing of the physics is typed here. The sensor is the ladder module's, the
equations of motion are ``omnitool.adapters.rydiqule.extract_blocks``, the
Doppler classes and their weights are ``doppler_mesh``, and the initial
state of every class is RydIQule's own default for ``solve_time``: the
steady state with the time-dependent coupling at its ``t = 0`` value
(``rydiqule.solve_steady_state``). The probe signal is ``Im(rho_01)``, read
through ``rydiqule.sensor_utils.get_rho_ij`` and located by ``dm_basis``
label.

This module imports RydIQule and the adapter only: no SciPy solver and no
competitor. It runs in the baseline's environment
(``benchmarks/baselines/cubie``), never in the core's.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rydiqule as rq  # type: ignore[import-not-found]

from omnitool.adapters import rydiqule as adapter

REPO = Path(__file__).resolve().parents[3]
_LADDER_DIR = REPO / "tests" / "adapters"
if str(_LADDER_DIR) not in sys.path:
    sys.path.insert(0, str(_LADDER_DIR))
import rydiqule_ladder  # type: ignore[import-not-found]  # noqa: E402

END_TIME = 4.0
"""Microseconds, as in ``stiffness_check.py``."""
NUM_PTS = 401
"""Save points, ``linspace(0, END_TIME, NUM_PTS)``, as in ``stiffness_check.py``."""
SIGNAL_ELEMENT = (0, 1)
"""The probe signal is the imaginary part of this density-matrix element."""
COEFFICIENT_LABELS = ("doppler_0", "rf_time_real", "rf_time_imag")
"""The coefficients the ladder without scanned parameters has, in the adapter's order."""
STEADY_STATE_TOL = 1e-10
"""AD2's bound (spec §9): RydIQule's initial state against ``-A^{-1} c`` from the blocks."""
PICKED_CLASSES: tuple[tuple[str, float], ...] = (
    ("resonant", 0.0),
    ("0.4 vP", 0.4),
    ("1 vP", 1.0),
    ("2 vP", 2.0),
)
"""The four classes of ``stiffness_check.py``'s first table: label and velocity in ``vP``."""


@dataclass(frozen=True, eq=False)
class DopplerProblem:
    """The 561 members, sorted by the magnitude of their Doppler shift.

    Member ``m`` is RydIQule's Doppler class ``order[m]``. ``velocity[m]`` is
    its velocity in units of ``vP`` (the member's one parameter),
    ``shift[m]`` the magnitude of its Doppler shift in Mrad/s (the sort
    key), ``weights[m]`` RydIQule's weight of the class in the Doppler
    average and ``y0[m]`` its initial state. ``signal_row`` maps a state to
    ``Im(rho_01)``; it is ``signal_sign`` at ``signal_index`` (the state
    labelled ``signal_label``) and zero elsewhere.
    """

    sensor: Any
    blocks: adapter.SensorBlocks
    mesh: adapter.DopplerMesh
    order: np.ndarray
    velocity: np.ndarray
    shift: np.ndarray
    weights: np.ndarray
    y0: np.ndarray
    t_eval: np.ndarray
    signal_row: np.ndarray
    signal_index: int
    signal_sign: float
    signal_label: str

    @property
    def n_members(self) -> int:
        return int(self.velocity.shape[0])

    @property
    def n_state(self) -> int:
        return self.blocks.n_state

    @property
    def envelope(self) -> Callable[[float], complex]:
        """RydIQule's ``time_dependence`` callable of the RF coupling."""
        return self.blocks.time_couplings[0].time_dependence

    def params(self) -> np.ndarray:
        """The members' parameter vectors, ``(n_members, 1)``: the velocity in ``vP``."""
        return np.ascontiguousarray(self.velocity[:, None])

    def system(self, t: float, velocity: float) -> tuple[np.ndarray, np.ndarray]:
        """``(A(t, p), c(t, p))`` of a member with that velocity, from the blocks."""
        p = np.array([velocity], dtype=np.float64)
        return self.blocks.assemble(self.blocks.coefficient_values(t, p))

    def rhs(self, m: int) -> Callable[[float, np.ndarray], np.ndarray]:
        """``f(t, y) = A(t, p_m) y + c(t, p_m)`` of member ``m``, for a host solver.

        The same sum as :meth:`system`, with the part that does not depend
        on time added up once.
        """
        b, d = self.blocks.b, self.blocks.d
        v = float(self.velocity[m])
        a_base = self.blocks.a0 + v * b[0]
        c_base = self.blocks.c0 + v * d[0]
        b_re, b_im, d_re, d_im = b[1], b[2], d[1], d[2]
        envelope = self.envelope

        def fun(t: float, y: np.ndarray) -> np.ndarray:
            f = complex(envelope(t))
            a = a_base + f.real * b_re + f.imag * b_im
            return a @ y + (c_base + f.real * d_re + f.imag * d_im)

        return fun

    def signal(self, y: np.ndarray) -> np.ndarray:
        """The Doppler-summed probe signal of ``y``, ``(n_members, n_t, n_state)``.

        ``sum_m weights[m] * Im(rho_01)_m(t)``: RydIQule's Doppler average of
        ``Im(rho_01)``, with RydIQule's own weights.
        """
        return np.tensordot(self.weights, y @ self.signal_row, axes=1)

    def member_of(self, velocity: float) -> int:
        """The member whose class is nearest to ``velocity`` (in ``vP``).

        The class is chosen as ``stiffness_check.py`` chooses it, by
        ``argmin |v - velocity|`` over RydIQule's classes in their own order.
        """
        cls = int(np.argmin(np.abs(self.mesh.velocities[:, 0] - velocity)))
        return int(np.flatnonzero(self.order == cls)[0])

    def picked_members(self) -> list[tuple[str, int]]:
        """Label and member index of the four classes of :data:`PICKED_CLASSES`."""
        return [(label, self.member_of(v)) for label, v in PICKED_CLASSES]


def signal_functional(n_state: int) -> np.ndarray:
    """``Im(rho_01)`` as a row over RydIQule's real, ground-removed basis.

    RydIQule's ``get_rho_ij`` is applied to the unit vectors of the basis, so
    the sign and the position are RydIQule's and not this module's.
    """
    i, j = SIGNAL_ELEMENT
    return np.array(
        [complex(rq.sensor_utils.get_rho_ij(unit, i, j)).imag for unit in np.eye(n_state)]
    )


def build() -> DopplerProblem:
    """Build the problem from the ladder module, the adapter and RydIQule.

    Raises ``RuntimeError`` when the extraction is not the one this baseline
    was written for, or when RydIQule's initial state is not the steady
    state of the blocks at ``t = 0``.
    """
    sensor = rydiqule_ladder.ladder()
    blocks = adapter.extract_blocks(sensor, doppler=True)
    mesh = adapter.doppler_mesh(sensor)
    labels = tuple(co.label for co in blocks.coefficients)
    if labels != COEFFICIENT_LABELS or mesh.velocities.shape[1] != 1:
        raise RuntimeError(
            f"expected the coefficients {COEFFICIENT_LABELS} and one Doppler dimension, "
            f"got {labels} and {mesh.velocities.shape[1]}"
        )
    if blocks.rydiqule_version != adapter.RYDIQULE_VERSION:
        raise RuntimeError(
            f"rydiqule {blocks.rydiqule_version} is installed; the adapter is pinned to "
            f"{adapter.RYDIQULE_VERSION}"
        )
    assert blocks.doppler_shifts is not None

    velocity_by_class = mesh.velocities[:, 0]
    # The largest level shift per unit velocity is the probe transition's.
    shift_by_class = np.abs(velocity_by_class) * float(np.abs(blocks.doppler_shifts[0]).max())
    order = np.argsort(shift_by_class, kind="stable")

    # RydIQule's own default initial state of solve_time (timesolvers.solve_time).
    y0_by_class = np.asarray(
        rq.solve_steady_state(sensor, doppler=True, weight_doppler=False, sum_doppler=False).rho,
        dtype=np.float64,
    )
    if y0_by_class.shape != (velocity_by_class.shape[0], blocks.n_state):
        raise RuntimeError(f"unexpected initial-state shape {y0_by_class.shape}")

    row = signal_functional(blocks.n_state)
    (nonzero,) = np.nonzero(row)
    index = int(nonzero[0]) if nonzero.shape[0] == 1 else -1
    i, j = SIGNAL_ELEMENT
    candidates = [f"{i}{j}_imag", f"{j}{i}_imag"]
    label = next((name for name in candidates if name in blocks.dm_basis), None)
    if label is None or blocks.state_index(label) != index or abs(row[index]) != 1.0:
        raise RuntimeError(
            f"Im(rho_{i}{j}) is not one labelled state of dm_basis: row {row}, "
            f"dm_basis {list(blocks.dm_basis)}"
        )

    problem = DopplerProblem(
        sensor=sensor,
        blocks=blocks,
        mesh=mesh,
        order=order,
        velocity=np.ascontiguousarray(velocity_by_class[order]),
        shift=np.ascontiguousarray(shift_by_class[order]),
        weights=np.ascontiguousarray(mesh.weights[order]),
        y0=np.ascontiguousarray(y0_by_class[order]),
        t_eval=np.linspace(0.0, END_TIME, NUM_PTS, dtype=np.float64),
        signal_row=row,
        signal_index=index,
        signal_sign=float(row[index]),
        signal_label=label,
    )
    worst = steady_state_deviation(problem)
    if not worst <= STEADY_STATE_TOL:
        raise RuntimeError(
            f"RydIQule's initial state differs from -A^-1 c of the blocks at t = 0 by "
            f"{worst:.2e}, above {STEADY_STATE_TOL:g}"
        )
    return problem


def steady_state_deviation(problem: DopplerProblem) -> float:
    """Largest ``|y0 + A(0, p)^{-1} c(0, p)|`` over the members and states."""
    worst = 0.0
    for m in range(problem.n_members):
        a, c = problem.system(0.0, float(problem.velocity[m]))
        worst = max(worst, float(np.abs(np.linalg.solve(a, -c) - problem.y0[m]).max()))
    return worst
