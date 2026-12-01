"""Adapter tests AD1 and AD2 (spec §9): the RydIQule extraction.

The blocks come from ``omnitool.adapters.rydiqule.extract_blocks``, which
calls RydIQule's ``generate_eom`` family on scalar copies of the sensor (ADR
0015). The oracle here is independent of that route: it is what RydIQule's
own solvers work with, namely the stacked equations ``rydiqule.solve_time``
hands its solver backend through the public ``solver=`` hook, and the
result of ``rydiqule.solve_steady_state``.

The whole file is skipped when ``rydiqule`` is not installed
(``omnitool[rydiqule]``).

The ladder. The research script ``docs/handoff/repo-seeds/stiffness_check.py``
takes its rates from an ``rq_setup`` module that is not in the repository,
so the five constants marked "this test's choice" below are defined here.
They are typical of a room-temperature Rb ladder and are not claimed to be
the research phase's values. Everything else (four levels; probe at 780 nm
and coupling at 480 nm counter-propagating; ``vP = 242 m/s``; an RF
coupling of 5 Mrad/s with 30 % amplitude modulation at 0.5 MHz; decays
1→0, 2→1, 3→2 and transit broadening) is that script's. Units are
RydIQule's: Mrad/s, microseconds, Mrad/m.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest

rq = pytest.importorskip("rydiqule", reason="needs the omnitool[rydiqule] extra")

from omnitool.adapters import rydiqule as adapter  # noqa: E402

TWO_PI = 2 * np.pi
K_PROBE = TWO_PI / 780e-9 * 1e-6  # Mrad/m, as in stiffness_check.py
K_COUPLE = TWO_PI / 480e-9 * 1e-6  # Mrad/m, as in stiffness_check.py
VP = 242.0  # m/s, as in stiffness_check.py
RABI_RF = 5.0  # Mrad/s, as in stiffness_check.py
RABI_PROBE = TWO_PI * 0.5  # this test's choice: a weak probe
RABI_COUPLE = TWO_PI * 2.0  # this test's choice
GAMMA_P = TWO_PI * 6.07  # this test's choice: the Rb D2 linewidth to three figures
GAMMA_RYD = TWO_PI * 0.01  # this test's choice: 10 kHz Rydberg decay
GAMMA_TRANSIT = TWO_PI * 0.1  # this test's choice: 100 kHz transit broadening

AD1_TOL = 1e-13  # spec §9, relative
AD2_TOL = 1e-10  # spec §9 and ADR 0002, FP64


def rf_envelope(t: float) -> float:
    """The RF amplitude modulation of stiffness_check.py."""
    return 1.0 + 0.3 * np.sin(TWO_PI * 0.5 * t)


def ladder(
    *,
    probe_detuning: Any = 0.0,
    couple_detuning: Any = 0.0,
    rf_detuning: Any = 0.0,
    probe_rabi: Any = RABI_PROBE,
    couple_rabi: Any = RABI_COUPLE,
    rf_rabi: Any = RABI_RF,
    gamma_ryd: Any = GAMMA_RYD,
) -> Any:
    """The four-level ladder; any argument may be an array, which scans it.

    The couplings are added upper transition first, so that insertion order
    and RydIQule's axis order (by state pair) differ.
    """
    s = rq.Sensor(4, vP=VP)
    s.add_coupling(
        (2, 3),
        detuning=rf_detuning,
        rabi_frequency=rf_rabi,
        label="rf",
        time_dependence=rf_envelope,
    )
    s.add_coupling(
        (1, 2),
        detuning=couple_detuning,
        rabi_frequency=couple_rabi,
        kvec=(-K_COUPLE, 0, 0),
        label="couple",
    )
    s.add_coupling(
        (0, 1),
        detuning=probe_detuning,
        rabi_frequency=probe_rabi,
        kvec=(K_PROBE, 0, 0),
        label="probe",
    )
    s.add_decoherence((1, 0), GAMMA_P)
    s.add_decoherence((2, 1), gamma_ryd)
    s.add_decoherence((3, 2), GAMMA_RYD)
    s.add_transit_broadening(GAMMA_TRANSIT)
    return s


#: RydIQule's label of the stack axis each ``ladder`` argument scans.
LABEL = {
    "probe_detuning": "probe_detuning",
    "couple_detuning": "couple_detuning",
    "rf_detuning": "rf_detuning",
    "probe_rabi": "probe_rabi_frequency",
    "couple_rabi": "couple_rabi_frequency",
    "rf_rabi": "rf_rabi_frequency",
    "gamma_ryd": "(2,1)_gamma",
}

#: A scan of all seven. The values only fix the grid; the blocks hold for any.
SCAN = {
    "probe_detuning": np.array([-12.0, 0.5, 9.0]),
    "couple_detuning": np.array([-3.0, 4.0]),
    "rf_detuning": np.array([-1.5, 2.5]),
    "probe_rabi": np.array([1.0, 3.5]),
    "couple_rabi": np.array([8.0, 15.0]),
    "rf_rabi": np.array([2.0, 5.0, 7.5]),
    "gamma_ryd": np.array([0.05, 0.4]),
}


def rydiqule_stack(sensor: Any, velocities: Any = None) -> dict[str, Any]:
    """What ``rydiqule.solve_time`` hands its solver backend, without solving.

    The arguments of the hook are RydIQule's documented solver convention
    (``rydiqule.stack_solvers.scipy_solver.scipy_solve``): the equations at
    time ``t`` are ``A + sum_i Re f_i(t) Br[i] + Im f_i(t) Bi[i]`` and
    likewise for the constant term.
    """
    cap: dict[str, Any] = {}

    def capture_only(
        eoms_base, const, eom_time_r, const_r, eom_time_i, const_i, time_inputs, t_eval, init_cond
    ):
        cap.update(
            A=eoms_base, c=const, Br=eom_time_r, cr=const_r, Bi=eom_time_i, ci=const_i,
            f=time_inputs,
        )  # fmt: skip
        return np.zeros((*eoms_base.shape[:-1], len(t_eval)))

    kwargs: dict[str, Any] = {}
    if velocities is not None:
        mesh = {"method": "direct", "doppler_velocities": np.asarray(velocities, dtype=float)}
        kwargs = {"doppler": True, "sum_doppler": False, "doppler_mesh_method": mesh}
    rq.solve_time(sensor, 1.0, 2, n_slices=1, solver=capture_only, **kwargs)
    return cap


def stack_at(cap: dict[str, Any], t: float) -> tuple[np.ndarray, np.ndarray]:
    """RydIQule's stacked ``(A(t), c(t))`` from a capture, by the hook's convention."""
    a, c = cap["A"], np.broadcast_to(cap["c"], cap["A"].shape[:-1])
    for i, func in enumerate(cap["f"]):
        f = complex(func(t))
        a = a + f.real * cap["Br"][i] + f.imag * cap["Bi"][i]
        c = c + f.real * cap["cr"][i] + f.imag * cap["ci"][i]
    return a, c


def rel(x: np.ndarray, ref: np.ndarray) -> float:
    """Largest absolute difference relative to the largest reference entry."""
    return float(np.max(np.abs(x - ref)) / np.max(np.abs(ref)))


def compare_whole_stack(
    blocks: Any, sensor: Any, velocities: Any, t: float
) -> tuple[float, float]:
    """Blocks against RydIQule's stacked equations at every grid point.

    Axes are matched by RydIQule's labels, never by position.
    """
    a_ref, c_ref = stack_at(rydiqule_stack(sensor, velocities), t)
    velocities = [] if velocities is None else velocities
    labels = [f"doppler_{j}" for j in range(blocks.n_doppler)] + list(sensor.axis_labels())
    length = dict(zip(blocks.axis_labels, blocks.scan_shape, strict=True))
    length.update(dict.fromkeys(labels[: blocks.n_doppler], len(velocities)))
    assert a_ref.shape[:-2] == tuple(length[label] for label in labels)
    worst_a = worst_c = 0.0
    for idx in np.ndindex(a_ref.shape[:-2]):
        where = dict(zip(labels, idx, strict=True))
        p = blocks.scan_point(
            [where[label] for label in blocks.axis_labels],
            [velocities[where[f"doppler_{j}"]] for j in range(blocks.n_doppler)],
        )
        a, c = blocks.assemble(blocks.coefficient_values(t, p))
        worst_a = max(worst_a, rel(a, a_ref[idx]))
        worst_c = max(worst_c, rel(c, c_ref[idx]))
    return worst_a, worst_c


@pytest.fixture(scope="module")
def scanned_ladder() -> Any:
    return ladder(**SCAN)


@pytest.fixture(scope="module")
def ladder_blocks(scanned_ladder: Any) -> Any:
    return adapter.extract_blocks(scanned_ladder, doppler=True)


# --------------------------------------------------------------------- AD1


def test_ad1_blocks_reproduce_rydiqule_at_random_points(ladder_blocks: Any) -> None:
    """AD1: 50 random points in parameters, Doppler velocity and time.

    Each point is a fresh scalar sensor built through RydIQule's public API,
    so the oracle shares nothing with the scanned sensor the blocks were
    extracted from, and no point lies on that sensor's grid.
    """
    blocks = ladder_blocks
    rng = np.random.default_rng(np.random.SeedSequence(20261201))
    worst_a = worst_c = worst_abs = 0.0
    for _ in range(50):
        point = {
            "probe_detuning": rng.uniform(-50, 50),
            "couple_detuning": rng.uniform(-50, 50),
            "rf_detuning": rng.uniform(-50, 50),
            "probe_rabi": rng.uniform(0.5, 20),
            "couple_rabi": rng.uniform(0.5, 20),
            "rf_rabi": rng.uniform(0.5, 20),
            "gamma_ryd": rng.uniform(1e-3, 1.0),
        }
        v, t = rng.uniform(-2, 2), rng.uniform(0, 4)
        a_ref, c_ref = stack_at(rydiqule_stack(ladder(**point), velocities=[v, v + 1.0]), t)

        p = np.full(blocks.n_params, np.nan)
        for name, value in point.items():
            p[blocks.parameter_index(LABEL[name])] = value
        p[blocks.parameter_index("doppler_0")] = v
        a, c = blocks.assemble(blocks.coefficient_values(t, p))

        worst_a = max(worst_a, rel(a, a_ref[0]))
        worst_c = max(worst_c, rel(c, c_ref[0]))
        worst_abs = max(worst_abs, float(np.abs(a - a_ref[0]).max()))
    print(f"AD1 measured: matrix {worst_a:.2e}, forcing {worst_c:.2e} relative")
    print(f"AD1 measured: matrix {worst_abs:.2e} absolute")
    assert worst_a <= AD1_TOL
    assert worst_c <= AD1_TOL


def test_ad1_whole_stack_with_axes_matched_by_label(
    scanned_ladder: Any, ladder_blocks: Any
) -> None:
    """The same bound on RydIQule's own stack of the scanned sensor: 288 grid
    points times three velocity classes, axes matched by ``axis_labels()``."""
    blocks = ladder_blocks
    # RydIQule orders the axes by state pair, not by insertion or argument order.
    assert list(blocks.axis_labels) == scanned_ladder.axis_labels() == [
        "probe_detuning", "probe_rabi_frequency", "couple_detuning", "couple_rabi_frequency",
        "(2,1)_gamma", "rf_detuning", "rf_rabi_frequency",
    ]  # fmt: skip
    for name, values in SCAN.items():
        q = blocks.parameters[blocks.parameter_index(LABEL[name])]
        assert q.axis_label == LABEL[name]
        np.testing.assert_array_equal(q.values, values)
    worst_a, worst_c = compare_whole_stack(blocks, scanned_ladder, [-1.3, 0.0, 0.7], t=1.7)
    print(f"AD1 (whole stack) measured: matrix {worst_a:.2e}, forcing {worst_c:.2e} relative")
    assert worst_a <= AD1_TOL
    assert worst_c <= AD1_TOL


def test_ladder_coefficients_are_labelled(ladder_blocks: Any) -> None:
    blocks = ladder_blocks
    assert blocks.rydiqule_version == adapter.RYDIQULE_VERSION == rq.__version__
    assert blocks.n_state == 15
    assert blocks.a0.shape == (15, 15)
    assert blocks.c0.shape == (15,)
    assert blocks.b.shape == (blocks.n_coeff, 15, 15)
    assert blocks.d.shape == (blocks.n_coeff, 15)
    assert [q.label for q in blocks.parameters] == [
        "probe_detuning", "probe_rabi_frequency", "couple_detuning", "couple_rabi_frequency",
        "(2,1)_gamma", "rf_detuning", "rf_rabi_frequency", "doppler_0",
    ]  # fmt: skip
    # The scanned RF Rabi frequency has no block of its own: it scales the two time blocks.
    assert [co.label for co in blocks.coefficients] == [
        "probe_detuning", "probe_rabi_frequency", "couple_detuning", "couple_rabi_frequency",
        "(2,1)_gamma", "rf_detuning", "doppler_0",
        "rf_rabi_frequency*rf_time_real", "rf_rabi_frequency*rf_time_imag",
    ]  # fmt: skip
    (rf,) = blocks.time_couplings
    assert rf.label == "rf"
    assert rf.time_dependence is rf_envelope
    assert rf.rotating_frame
    assert rf.rabi_parameter == blocks.parameter_index("rf_rabi_frequency")
    assert rf.rabi_frequency is None
    p = np.arange(1.0, blocks.n_params + 1.0)
    g = blocks.coefficient_values(0.5, p)
    assert g[-2] == p[rf.rabi_parameter] * rf_envelope(0.5)
    assert g[-1] == 0.0
    np.testing.assert_array_equal(g[:6], p[[0, 1, 2, 3, 4, 5]])
    assert g[6] == p[blocks.parameter_index("doppler_0")]
    # Doppler shifts per unit normalised velocity: probe, then probe minus coupling.
    np.testing.assert_allclose(
        blocks.doppler_shifts,
        [[0.0, K_PROBE * VP, (K_PROBE - K_COUPLE) * VP, (K_PROBE - K_COUPLE) * VP]],
        rtol=1e-15,
    )
    assert np.all(blocks.d[blocks.n_coeff - 3] == 0.0)  # the Doppler shift has no forcing
    for arr in (blocks.a0, blocks.c0, blocks.b, blocks.d):
        assert arr.dtype == np.float64
        assert not arr.flags.writeable
    # Each block of the ladder is sparse, as the research phase found (6-12 of 225).
    assert all(6 <= np.count_nonzero(blk) <= 12 for blk in blocks.b)
    assert "g[6]  doppler_0" in blocks.describe()


def test_states_are_selected_by_label(ladder_blocks: Any, scanned_ladder: Any) -> None:
    blocks = ladder_blocks
    assert blocks.dm_basis == tuple(scanned_ladder.dm_basis())
    assert blocks.dm_basis[blocks.state_index("10_imag")] == "10_imag"
    assert blocks.state_index("33_real") == 14
    with pytest.raises(ValueError, match="no state labelled '01_imag'"):
        blocks.state_index("01_imag")
    with pytest.raises(ValueError, match="no parameter labelled"):
        blocks.parameter_index("probe")


def test_extraction_leaves_the_sensor_alone() -> None:
    sensor = ladder(**SCAN)
    before = copy.deepcopy(dict(sensor.couplings.edges.items()))
    adapter.extract_blocks(sensor, doppler=True)
    after = dict(sensor.couplings.edges.items())
    assert before.keys() == after.keys()
    for states, data in before.items():
        assert data.keys() == after[states].keys()
        for key, value in data.items():
            np.testing.assert_array_equal(np.asarray(after[states][key]), np.asarray(value))
            assert np.shape(after[states][key]) == np.shape(value)


# --------------------------------------------------------------------- AD2


def steady_state(blocks: Any, p: np.ndarray) -> np.ndarray:
    """``-A^{-1} c`` at ``t = 0``, where RydIQule evaluates time dependence for a steady state."""
    a, c = blocks.assemble(blocks.coefficient_values(0.0, p))
    return np.linalg.solve(a, -c)


def test_ad2_steady_state_over_a_scan() -> None:
    """AD2 without Doppler: a 41 x 5 x 3 scan, every point.

    The scanned values are multiples of 2 pi, as detunings in MHz are. With
    values that are exact in binary the assembled matrix is bitwise
    RydIQule's and the difference is exactly zero, which tests less.
    """
    sensor = ladder(
        probe_detuning=TWO_PI * np.linspace(-6, 6, 41),
        couple_detuning=TWO_PI * np.linspace(-1.5, 1.5, 5),
        rf_rabi=TWO_PI * np.array([0.0, 0.8, 4.0]),
    )
    blocks = adapter.extract_blocks(sensor)
    sol = rq.solve_steady_state(sensor)
    assert sol.axis_labels[-1] == "density_matrix"
    assert tuple(sol.dm_basis) == blocks.dm_basis
    labels = sol.axis_labels[:-1]
    worst = 0.0
    for idx in np.ndindex(sol.rho.shape[:-1]):
        where = dict(zip(labels, idx, strict=True))
        p = np.full(blocks.n_params, np.nan)
        for q in blocks.parameters:
            # RydIQule's own record of the scanned values along the axis with this label.
            values = sol.axis_values[labels.index(q.axis_label)]
            p[blocks.parameter_index(q.label)] = values[where[q.axis_label]]
        np.testing.assert_array_equal(p, blocks.scan_point([where[a] for a in blocks.axis_labels]))
        worst = max(worst, float(np.abs(steady_state(blocks, p) - sol.rho[idx]).max()))
    print(f"AD2 (scan, {sol.rho[..., 0].size} points) measured: {worst:.2e}")
    assert worst <= AD2_TOL


def test_ad2_steady_state_per_doppler_class_and_averaged() -> None:
    """AD2 with RydIQule's default 561-class mesh: every class of a five-point
    scan, then the Doppler average as a weighted sum with RydIQule's weights."""
    sensor = ladder(probe_detuning=TWO_PI * np.linspace(-3, 3, 5), couple_detuning=TWO_PI * 0.7)
    blocks = adapter.extract_blocks(sensor, doppler=True)
    mesh = adapter.doppler_mesh(sensor)
    assert mesh.shape == (561,)
    assert mesh.velocities.shape == (561, 1)

    per_class = rq.solve_steady_state(
        sensor, doppler=True, sum_doppler=False, weight_doppler=False
    )
    assert per_class.axis_labels == ["doppler_0", "probe_detuning", "density_matrix"]
    np.testing.assert_array_equal(per_class.doppler_classes, mesh.classes)
    x = np.empty_like(per_class.rho)
    for m, i in np.ndindex(x.shape[:-1]):
        x[m, i] = steady_state(blocks, blocks.scan_point([i], mesh.velocities[m]))
    worst = float(np.abs(x - per_class.rho).max())
    print(f"AD2 (per Doppler class, {x[..., 0].size} members) measured: {worst:.2e}")
    assert worst <= AD2_TOL

    averaged = rq.solve_steady_state(sensor, doppler=True)
    assert averaged.axis_labels == ["probe_detuning", "density_matrix"]
    worst_avg = float(np.abs(np.tensordot(mesh.weights, x, axes=1) - averaged.rho).max())
    print(f"AD2 (Doppler average) measured: {worst_avg:.2e}")
    assert worst_avg <= AD2_TOL


# ------------------------------------------------- other shapes of sensor


def test_complex_and_lab_frame_time_dependence() -> None:
    """Both time blocks of a complex time dependence, a fixed phase, and a
    coupling outside the rotating frame, against RydIQule's stack."""

    def chirp(t: float) -> complex:
        return (1.0 + 0.2 * t) * np.exp(0.7j * t)

    def carrier(t: float) -> float:
        return np.cos(30.0 * t)

    s = rq.Sensor(3)
    s.add_coupling(
        (0, 1),
        detuning=np.array([-1.0, 0.5, 2.0]),
        rabi_frequency=np.array([1.5, 4.0]),
        phase=0.3,
        label="a",
        time_dependence=chirp,
    )
    s.add_coupling((1, 2), transition_frequency=30.0, rabi_frequency=2.0, time_dependence=carrier)
    s.add_decoherence((1, 0), 6.0)
    s.add_decoherence((2, 1), 0.5)
    s.add_transit_broadening(0.2)

    blocks = adapter.extract_blocks(s)
    assert [co.label for co in blocks.coefficients] == [
        "a_detuning", "a_rabi_frequency*a_time_real", "a_rabi_frequency*a_time_imag",
        "(1,2)_time_real", "(1,2)_time_imag",
    ]  # fmt: skip
    first, second = blocks.time_couplings
    assert (first.rotating_frame, second.rotating_frame) == (True, False)
    assert (second.rabi_parameter, second.rabi_frequency) == (None, 2.0)
    assert np.any(blocks.b[2])  # the imaginary block is not empty
    for t in (0.0, 0.9, 2.3):
        worst_a, worst_c = compare_whole_stack(blocks, s, None, t)
        assert worst_a <= AD1_TOL
        assert worst_c <= AD1_TOL


def test_zipped_parameters_share_an_axis() -> None:
    s = ladder(
        probe_detuning=np.linspace(-5, 5, 4),
        couple_detuning=np.linspace(3, -3, 4),
        couple_rabi=np.array([6.0, 9.0]),
    )
    s.zip_parameters({"probe": "detuning", "couple": "detuning"}, zip_label="two_photon")
    blocks = adapter.extract_blocks(s, doppler=True)
    assert list(blocks.axis_labels) == s.axis_labels() == ["two_photon", "couple_rabi_frequency"]
    assert blocks.scan_shape == (4, 2)
    zipped = [q for q in blocks.parameters if q.axis_label == "two_photon"]
    assert [q.label for q in zipped] == ["probe_detuning", "couple_detuning"]
    worst_a, worst_c = compare_whole_stack(blocks, s, [-0.4, 1.1], t=0.6)
    assert worst_a <= AD1_TOL
    assert worst_c <= AD1_TOL


def test_sensor_without_time_dependence_and_with_an_energy_shift() -> None:
    """A steady-state-only sensor (``solve_time`` would refuse it) with a
    scanned energy shift and a scanned dephasing."""
    s = rq.Sensor(3)
    s.add_coupling((0, 1), detuning=np.linspace(-3, 3, 7), rabi_frequency=1.2, label="p")
    s.add_coupling((1, 2), detuning=0.4, rabi_frequency=2.5, label="c")
    s.add_energy_shift(2, np.array([-0.5, 0.0, 0.8]))
    s.add_decoherence((1, 0), 6.0)
    s.add_decoherence((2, 1), np.array([0.1, 0.3]))
    s.add_transit_broadening(0.2)

    blocks = adapter.extract_blocks(s)
    assert blocks.time_couplings == ()
    assert blocks.n_coeff == blocks.n_params == 3
    sol = rq.solve_steady_state(s)
    assert list(blocks.axis_labels) == sol.axis_labels[:-1]
    worst = 0.0
    for idx in np.ndindex(sol.rho.shape[:-1]):
        x = steady_state(blocks, blocks.scan_point(idx))
        worst = max(worst, float(np.abs(x - sol.rho[idx]).max()))
    assert worst <= AD2_TOL


def test_sensor_without_scanned_parameters() -> None:
    blocks = adapter.extract_blocks(ladder(), doppler=True)
    assert blocks.scan_shape == ()
    assert [q.label for q in blocks.parameters] == ["doppler_0"]
    assert [co.label for co in blocks.coefficients] == [
        "doppler_0",
        "rf_time_real",
        "rf_time_imag",
    ]
    assert blocks.time_couplings[0].rabi_frequency == RABI_RF
    worst_a, worst_c = compare_whole_stack(blocks, ladder(), [0.0, 0.4, 2.0], t=3.1)
    assert worst_a <= AD1_TOL
    assert worst_c <= AD1_TOL


def test_zipped_transit_broadening_and_two_doppler_dimensions() -> None:
    """RydIQule zips a scanned transit broadening over its edges itself, and a
    sensor with wave vectors along two axes has a two-dimensional mesh."""
    s = rq.Sensor(3, vP=VP)
    s.add_coupling((0, 1), detuning=1.0, rabi_frequency=1.2, kvec=(K_PROBE, 0, 0), label="p")
    s.add_coupling((1, 2), detuning=0.4, rabi_frequency=2.5, kvec=(0, -K_COUPLE, 0), label="c")
    s.add_decoherence((1, 0), 6.0)
    s.add_transit_broadening(np.array([0.1, 0.25, 0.3]))

    blocks = adapter.extract_blocks(s, doppler=True)
    assert list(blocks.axis_labels) == s.axis_labels() == ["transit"]
    assert [q.label for q in blocks.parameters] == [
        "(0,0)_gamma_transit", "(1,0)_gamma_transit", "(2,0)_gamma_transit",
        "doppler_0", "doppler_1",
    ]  # fmt: skip
    method = {"method": "uniform", "n_uniform": 7}
    mesh = adapter.doppler_mesh(s, method)
    assert mesh.shape == (7, 7)
    assert mesh.velocities.shape == (49, 2)

    kwargs = {"doppler": True, "doppler_mesh_method": method}
    per_class = rq.solve_steady_state(s, sum_doppler=False, weight_doppler=False, **kwargs)
    assert per_class.axis_labels == ["doppler_0", "doppler_1", "transit", "density_matrix"]
    x = np.empty((49, 3, blocks.n_state))
    for m, i in np.ndindex(49, 3):
        x[m, i] = steady_state(blocks, blocks.scan_point([i], mesh.velocities[m]))
    assert np.abs(x.reshape(per_class.rho.shape) - per_class.rho).max() <= AD2_TOL
    averaged = rq.solve_steady_state(s, **kwargs)
    assert np.abs(np.tensordot(mesh.weights, x, axes=1) - averaged.rho).max() <= AD2_TOL


def test_scanned_phase_is_refused() -> None:
    s = rq.Sensor(2)
    s.add_coupling((0, 1), detuning=0.0, rabi_frequency=1.0, phase=np.linspace(0, 1, 3), label="a")
    s.add_decoherence((1, 0), 1.0)
    with pytest.raises(ValueError, match=r"'a_phase'.*not known to be affine"):
        adapter.extract_blocks(s)


def test_self_check_catches_a_parameter_that_is_not_affine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the refusal of ``phase`` lifted, the comparison at a further point
    is what stops the extraction."""
    monkeypatch.setattr(adapter, "_AFFINE_PARAMETERS", (*adapter._AFFINE_PARAMETERS, "phase"))
    s = rq.Sensor(2)
    s.add_coupling((0, 1), detuning=0.0, rabi_frequency=1.0, phase=np.linspace(0, 1, 3), label="a")
    s.add_decoherence((1, 0), 1.0)
    with pytest.raises(ValueError, match="not affine in this sensor's scanned parameters"):
        adapter.extract_blocks(s)


def test_doppler_needs_a_kvec() -> None:
    s = rq.Sensor(2, vP=VP)
    s.add_coupling((0, 1), detuning=0.0, rabi_frequency=1.0)
    s.add_decoherence((1, 0), 1.0)
    with pytest.raises(rq.RydiquleError):
        adapter.extract_blocks(s, doppler=True)
    with pytest.raises(ValueError, match="no coupling with a non-zero kvec"):
        adapter.doppler_mesh(s)
