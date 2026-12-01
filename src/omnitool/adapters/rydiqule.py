"""RydIQule adapter, extraction half (``docs/PHASE1_SPEC.md`` §9 item 1).

From a RydIQule ``Sensor`` this module builds the shared blocks of the
affine-linear front door,

    A(t, p) = a0 + sum_k g_k(t, p) * b[k]
    c(t, p) = c0 + sum_k g_k(t, p) * d[k]

as plain NumPy arrays, with a description of what every coefficient ``g_k``
is. It builds no ``AffineProblem`` and calls no solver (spec §11 step 9).

The physics is RydIQule's. Every number in the blocks is produced by
RydIQule 2.1.3 functions (ADR 0015):

- ``Sensor.get_hamiltonian``, ``Sensor.decoherence_matrix`` and
  ``rydiqule.sensor_utils.generate_eom`` give the real, ground-removed
  equations of motion of a copy of the sensor whose scanned parameters are
  set to scalars: all zero for ``a0, c0``, one of them to one for each unit
  perturbation.
- ``Sensor.get_time_hamiltonian_components`` and
  ``rydiqule.timesolvers.generate_eom_time`` give the blocks of every
  time-dependent coupling.
- ``Sensor.get_doppler_shifts`` and
  ``rydiqule.doppler_utils.generate_doppler_shift_eom`` give the block of
  the Doppler shift per unit normalised velocity; ``doppler_classes``,
  ``doppler_mesh`` and ``apply_doppler_weights`` give the classes and their
  weights.

These are the calls ``rydiqule.solve_steady_state`` and
``rydiqule.solve_time`` make themselves. ``generate_eom`` and its companions
are internal API, so the extra pins ``rydiqule==2.1.3`` and the adapter
tests (AD1, AD2) compare the blocks with what RydIQule hands its own
solvers.

Attribution. RydIQule (https://github.com/QTC-UMD/rydiqule) is Copyright
2023 Quantum Technology Center at the University of Maryland and is licensed
under the Apache License, Version 2.0. This module calls RydIQule and
contains none of its source. Work that uses it should cite RydIQule:
Miller et al., Comput. Phys. Commun. 294, 108952 (2024),
doi:10.1016/j.cpc.2023.108952.

This is the only module of ``omnitool`` that imports ``rydiqule``.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import rydiqule as rq  # type: ignore[import-not-found]
from rydiqule.doppler_utils import (  # type: ignore[import-not-found]
    generate_doppler_shift_eom,
)
from rydiqule.sensor_utils import generate_eom  # type: ignore[import-not-found]
from rydiqule.timesolvers import generate_eom_time  # type: ignore[import-not-found]

__all__ = [
    "RYDIQULE_VERSION",
    "Coefficient",
    "DopplerMesh",
    "Parameter",
    "SensorBlocks",
    "TimeCoupling",
    "doppler_mesh",
    "extract_blocks",
]

#: The release this adapter is written and tested against (spec §9).
RYDIQULE_VERSION = "2.1.3"

if rq.__version__ != RYDIQULE_VERSION:  # pragma: no cover - depends on the environment
    warnings.warn(
        f"omnitool.adapters.rydiqule is written and tested against rydiqule "
        f"{RYDIQULE_VERSION}; found {rq.__version__}. It relies on RydIQule internals "
        f"(generate_eom), so check the blocks before trusting them.",
        RuntimeWarning,
        stacklevel=2,
    )

# Scanned parameters in which RydIQule's equations of motion are affine. A
# scanned ``phase`` enters as exp(i*phase) and is refused; anything else a
# Sensor subclass makes scannable is refused until it is shown to be affine.
_AFFINE_PARAMETERS = ("detuning", "rabi_frequency", "e_shift")

# Largest deviation from affinity accepted by the self-check in
# ``extract_blocks``, relative to the largest entry compared. Unit
# perturbations reproduce an affine function to a few ulp.
_AFFINITY_TOL = 1e-12


@dataclass(frozen=True, eq=False)
class Parameter:
    """One per-member scalar, an entry of the member's parameter vector ``p``.

    ``kind == "scan"``: the value of one scanned RydIQule parameter, in
    RydIQule's units. ``states`` and ``name`` are the edge of the couplings
    graph and the key on it; ``label`` is RydIQule's own spelling,
    ``"<coupling label>_<name>"``; ``axis`` is its position among the stack
    axes of :meth:`rydiqule.Sensor.axis_labels` and ``axis_label`` that
    axis's label (the zip label when parameters are zipped, in which case
    several parameters share one axis); ``values`` are the scanned values
    along that axis.

    ``kind == "doppler"``: the member's velocity along one Doppler
    dimension in units of the most probable speed ``vP``, which is how
    RydIQule states its velocity classes. ``axis`` is the dimension and
    ``label`` is ``"doppler_<axis>"``, the label RydIQule gives that axis of
    an unsummed solution. ``values`` is ``None``: the classes are chosen with
    :func:`doppler_mesh`.
    """

    kind: Literal["scan", "doppler"]
    label: str
    axis: int
    axis_label: str
    states: tuple[Any, Any] | None = None
    name: str | None = None
    values: np.ndarray | None = None


@dataclass(frozen=True, eq=False)
class TimeCoupling:
    """One coupling that carries a RydIQule ``time_dependence`` callable.

    ``time_dependence`` is the user's callable, kept so that a C expression
    supplied later can be checked against it (spec §9 item 3). If the
    coupling's Rabi frequency is scanned, ``rabi_parameter`` is its index in
    :attr:`SensorBlocks.parameters` and the blocks are per unit Rabi
    frequency; otherwise ``rabi_frequency`` holds the fixed value, which is
    already inside the blocks. ``rotating_frame`` is ``False`` for a coupling
    given by ``transition_frequency``, whose time dependence carries the
    full oscillation.
    """

    states: tuple[Any, Any]
    label: str
    time_dependence: Callable[[float], complex]
    rotating_frame: bool
    rabi_parameter: int | None = None
    rabi_frequency: float | None = None


@dataclass(frozen=True, eq=False)
class Coefficient:
    """What one coefficient ``g_k(t, p)`` is.

    ``g_k = P * F`` with ``P = p[parameter]`` (or 1 when ``parameter`` is
    ``None``) and ``F`` the real or imaginary ``part`` of
    ``time_couplings[time].time_dependence(t)`` (or 1 when ``time`` is
    ``None``). ``description`` says the same in words.
    """

    label: str
    description: str
    parameter: int | None = None
    time: int | None = None
    part: Literal["real", "imag"] | None = None


@dataclass(frozen=True, eq=False)
class DopplerMesh:
    """RydIQule's Doppler classes for a sensor, flattened to members.

    ``velocities[m, j]`` is class ``m``'s velocity along Doppler dimension
    ``j`` in units of ``vP`` and ``weights[m]`` the weight RydIQule gives it
    in the Doppler average. Members are in C order over RydIQule's Doppler
    axes ``doppler_0, doppler_1, ...``, each of length ``len(classes)``, so
    ``x.reshape(shape + ...)`` restores RydIQule's layout.
    """

    classes: np.ndarray
    velocities: np.ndarray
    weights: np.ndarray
    shape: tuple[int, ...]


@dataclass(frozen=True, eq=False)
class SensorBlocks:
    """The shared blocks of a RydIQule sensor and what their coefficients mean.

    ``a0 (n, n)``, ``c0 (n,)``, ``b (K, n, n)`` and ``d (K, n)`` are float64
    and read-only, in the layout of ``AffineProblem`` (spec §2).
    ``coefficients[k]`` describes ``g_k``; ``parameters`` describes the
    member's parameter vector ``p``, scanned parameters first in RydIQule's
    axis order, then one normalised velocity per Doppler dimension.
    ``dm_basis`` labels the ``n`` states (RydIQule's real, ground-removed
    basis); select states with :meth:`state_index`, never by position.
    ``axis_labels`` and ``scan_shape`` are RydIQule's stack axes.
    ``doppler_shifts[j, i]`` is the Doppler shift of level ``i`` per unit
    normalised velocity along dimension ``j`` (Mrad/s), or ``None`` without
    Doppler.
    """

    a0: np.ndarray
    c0: np.ndarray
    b: np.ndarray
    d: np.ndarray
    coefficients: tuple[Coefficient, ...]
    parameters: tuple[Parameter, ...]
    time_couplings: tuple[TimeCoupling, ...]
    dm_basis: tuple[str, ...]
    axis_labels: tuple[str, ...]
    scan_shape: tuple[int, ...]
    doppler_shifts: np.ndarray | None
    rydiqule_version: str

    @property
    def n_state(self) -> int:
        return int(self.a0.shape[0])

    @property
    def n_coeff(self) -> int:
        return len(self.coefficients)

    @property
    def n_params(self) -> int:
        return len(self.parameters)

    @property
    def n_doppler(self) -> int:
        """Number of Doppler dimensions (0 when extracted without Doppler)."""
        return sum(1 for q in self.parameters if q.kind == "doppler")

    def state_index(self, label: str) -> int:
        """Index of the state RydIQule labels ``label`` in ``dm_basis``."""
        try:
            return self.dm_basis.index(label)
        except ValueError:
            raise ValueError(
                f"no state labelled {label!r}; dm_basis is {list(self.dm_basis)}"
            ) from None

    def parameter_index(self, label: str) -> int:
        """Index in ``p`` of the parameter labelled ``label``."""
        for i, q in enumerate(self.parameters):
            if q.label == label:
                return i
        raise ValueError(
            f"no parameter labelled {label!r}; parameters are {[q.label for q in self.parameters]}"
        )

    def scan_point(
        self, index: Sequence[int], velocity: Sequence[float] | np.ndarray = ()
    ) -> np.ndarray:
        """The parameter vector ``p`` of one member.

        ``index`` addresses RydIQule's stack, one entry per axis of
        ``axis_labels``; ``velocity`` gives the normalised velocity along
        each Doppler dimension.
        """
        if len(index) != len(self.scan_shape):
            raise ValueError(f"index needs {len(self.scan_shape)} entries, got {len(index)}")
        if len(velocity) != self.n_doppler:
            raise ValueError(f"velocity needs {self.n_doppler} entries, got {len(velocity)}")
        p = np.empty(self.n_params, dtype=np.float64)
        for i, q in enumerate(self.parameters):
            if q.kind == "scan":
                assert q.values is not None
                p[i] = q.values[index[q.axis]]
            else:
                p[i] = velocity[q.axis]
        return p

    def coefficient_values(self, t: float, p: np.ndarray) -> np.ndarray:
        """``g(t, p)``, evaluated with RydIQule's ``time_dependence`` callables.

        This is the host-side meaning of the coefficients. The device needs
        C expressions in their place (ADR 0009); those are checked against
        this in step 9.
        """
        g = np.empty(self.n_coeff, dtype=np.float64)
        value: dict[int, complex] = {}
        for k, co in enumerate(self.coefficients):
            gk = 1.0 if co.parameter is None else float(p[co.parameter])
            if co.time is not None:
                if co.time not in value:
                    value[co.time] = complex(self.time_couplings[co.time].time_dependence(t))
                f = value[co.time]
                gk *= f.real if co.part == "real" else f.imag
            g[k] = gk
        return g

    def assemble(self, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(a0 + sum_k g_k b[k], c0 + sum_k g_k d[k])`` for one member."""
        g = np.asarray(g, dtype=np.float64)
        return self.a0 + np.tensordot(g, self.b, axes=1), self.c0 + g @ self.d

    def describe(self) -> str:
        """A table of the parameters and coefficients, for people."""
        lines = [f"{self.n_state} states, {self.n_params} parameters, {self.n_coeff} coefficients"]
        for i, q in enumerate(self.parameters):
            lines.append(f"  p[{i}]  {q.label}  ({q.kind}, axis {q.axis}: {q.axis_label})")
        for k, co in enumerate(self.coefficients):
            lines.append(f"  g[{k}]  {co.label}  =  {co.description}")
        return "\n".join(lines)


def _frozen(x: Any) -> np.ndarray:
    out = np.array(x, dtype=np.float64)
    out.setflags(write=False)
    return out


def _rel_dev(x: np.ndarray, ref: np.ndarray) -> float:
    return float(np.max(np.abs(x - ref), initial=0.0) / max(1.0, np.max(np.abs(ref), initial=0.0)))


def extract_blocks(sensor: rq.Sensor, *, doppler: bool = False) -> SensorBlocks:
    """Build the shared blocks of ``sensor`` by unit perturbations.

    Every scanned (array-valued) parameter of the sensor becomes a member
    parameter and, through its unit perturbation, a block. Every coupling
    with a ``time_dependence`` contributes a block for the real part of the
    callable and one for the imaginary part. With ``doppler=True`` each
    spatial dimension that has a non-zero ``kvec`` contributes a parameter
    (the class's normalised velocity) and a block.

    The scanned Rabi frequency of a time-dependent coupling has no block of
    its own: it multiplies that coupling's two time blocks instead.

    The sensor is not modified. A sensor whose equations of motion are not
    affine in a scanned parameter (a scanned ``phase``) raises
    ``ValueError``; RydIQule's own errors (no ``kvec`` with
    ``doppler=True``) pass through.
    """
    variable = [
        (states, name, np.array(values, dtype=np.float64).ravel())
        for states, name, values, _ in sensor.variable_parameters()
    ]
    groups = sensor.group_variable_parameters()
    axis_labels = tuple(str(label) for label in sensor.axis_labels())
    edges = sensor.couplings.edges

    def edge_label(states: tuple[Any, Any]) -> str:
        return str(edges[states]["label"])

    # --- member parameters from the scanned parameters --------------------
    parameters: list[Parameter] = []
    for states, name, values in variable:
        label = f"{edge_label(states)}_{name}"
        if name not in _AFFINE_PARAMETERS and not name.startswith("gamma"):
            hint = (
                " A phase enters the Hamiltonian as exp(i*phase); scan the two quadratures as "
                "separate couplings, or extract one sensor per phase."
                if name == "phase"
                else ""
            )
            raise ValueError(
                f"scanned parameter {label!r}: the equations of motion are not known to be "
                f"affine in {name!r}, so it has no block.{hint}"
            )
        axis = next(
            i
            for i, group in enumerate(groups)
            if any(e[0] == states and e[1] == name for e in group)
        )
        parameters.append(
            Parameter(
                kind="scan",
                label=label,
                axis=axis,
                axis_label=axis_labels[axis],
                states=states,
                name=name,
                values=_frozen(values),
            )
        )
    n_scan = len(parameters)
    scan_shape = tuple(len(group[0][2]) for group in groups)

    # --- RydIQule's equations at a point of the scanned parameters --------
    time_dependent = sensor.couplings_with("time_dependence")
    time_edges = [states for states, data in time_dependent.items() if "rabi_frequency" in data]
    probe = copy.deepcopy(sensor)

    def eom_at(point: Sequence[float]) -> tuple[np.ndarray, np.ndarray, list[Any], list[Any]]:
        for (states, name, _), value in zip(variable, point, strict=True):
            probe.couplings.edges[states][name] = float(value)
        a, c = generate_eom(
            probe.get_hamiltonian(),
            probe.decoherence_matrix(),
            remove_ground_state=True,
            real_eom=True,
        )
        ham_r, ham_i = probe.get_time_hamiltonian_components()
        if a.ndim != 2 or c.shape != a.shape[:1] or len(ham_r) != len(time_edges):
            raise RuntimeError(
                "RydIQule returned equations of an unexpected shape for a sensor without "
                f"scanned parameters: {a.shape}, {c.shape}, {len(ham_r)} time components"
            )
        return a, c, ham_r, ham_i

    def unit(i: int) -> list[float]:
        return [1.0 if j == i else 0.0 for j in range(n_scan)]

    a0, c0, ham_r0, ham_i0 = eom_at([0.0] * n_scan)
    n = a0.shape[0]
    b_scan = np.zeros((n_scan, n, n))
    d_scan = np.zeros((n_scan, n))
    time_hams: dict[int, tuple[list[Any], list[Any]]] = {}
    for i in range(n_scan):
        a_i, c_i, ham_r, ham_i = eom_at(unit(i))
        b_scan[i] = a_i - a0
        d_scan[i] = c_i - c0
        time_hams[i] = (ham_r, ham_i)

    coefficients: list[Coefficient] = []
    blocks_b: list[np.ndarray] = []
    blocks_d: list[np.ndarray] = []

    # --- time-dependent couplings ----------------------------------------
    time_couplings: list[TimeCoupling] = []
    rabi_of_time: dict[int, int] = {}
    for tau, states in enumerate(time_edges):
        scanned_rabi = [
            i
            for i, q in enumerate(parameters)
            if q.states == states and q.name == "rabi_frequency"
        ]
        rabi = scanned_rabi[0] if scanned_rabi else None
        if rabi is not None:
            rabi_of_time[rabi] = tau
        data = edges[states]
        time_couplings.append(
            TimeCoupling(
                states=states,
                label=edge_label(states),
                time_dependence=data["time_dependence"],
                rotating_frame="transition_frequency" not in data,
                rabi_parameter=rabi,
                rabi_frequency=None if rabi is not None else float(data["rabi_frequency"]),
            )
        )

    # --- scanned parameters: one coefficient each, g = p[i] ---------------
    for i, q in enumerate(parameters):
        if i in rabi_of_time:
            if np.any(b_scan[i]) or np.any(d_scan[i]):
                raise RuntimeError(
                    f"{q.label!r} is the Rabi frequency of a time-dependent coupling but "
                    "changes RydIQule's time-independent equations"
                )
            continue
        coefficients.append(
            Coefficient(
                label=q.label,
                description=f"p[{i}], the scanned value of {q.label}",
                parameter=i,
            )
        )
        blocks_b.append(b_scan[i])
        blocks_d.append(d_scan[i])

    # --- Doppler: one parameter and one coefficient per dimension ---------
    doppler_shifts = None
    if doppler:
        shift_hams = np.asarray(sensor.get_doppler_shifts())
        shift_eoms = np.asarray(generate_doppler_shift_eom(shift_hams))
        doppler_shifts = _frozen(np.einsum("jii->ji", shift_hams).real)
        for j in range(shift_eoms.shape[0]):
            parameters.append(
                Parameter(kind="doppler", label=f"doppler_{j}", axis=j, axis_label=f"doppler_{j}")
            )
            coefficients.append(
                Coefficient(
                    label=f"doppler_{j}",
                    description=(
                        f"p[{len(parameters) - 1}], the velocity along Doppler dimension {j} "
                        "in units of vP"
                    ),
                    parameter=len(parameters) - 1,
                )
            )
            blocks_b.append(shift_eoms[j])
            blocks_d.append(np.zeros(n))

    # --- time blocks: two coefficients per coupling -----------------------
    time_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for tau, tc in enumerate(time_couplings):
        if tc.rabi_parameter is None:
            ham_r, ham_i = ham_r0, ham_i0
        else:
            ham_r, ham_i = time_hams[tc.rabi_parameter]
        b_r, d_r = generate_eom_time(ham_r[tau])
        b_i, d_i = generate_eom_time(ham_i[tau])
        time_blocks.append((b_r, d_r, b_i, d_i))
        scale = "" if tc.rabi_parameter is None else f"p[{tc.rabi_parameter}] * "
        prefix = "" if tc.rabi_parameter is None else f"{parameters[tc.rabi_parameter].label}*"
        parts: tuple[tuple[Literal["real", "imag"], str, np.ndarray, np.ndarray], ...] = (
            ("real", "Re", b_r, d_r),
            ("imag", "Im", b_i, d_i),
        )
        for part, word, blk_b, blk_d in parts:
            coefficients.append(
                Coefficient(
                    label=f"{prefix}{tc.label}_time_{part}",
                    description=f"{scale}{word} f(t), f the time_dependence of {tc.label}",
                    parameter=tc.rabi_parameter,
                    time=tau,
                    part=part,
                )
            )
            blocks_b.append(blk_b)
            blocks_d.append(blk_d)

    # --- self-check: the blocks reproduce RydIQule away from the unit points
    if n_scan:
        point = np.random.default_rng(20261201).uniform(0.5, 2.0, n_scan)
        a_p, c_p, ham_r, ham_i = eom_at(list(point))
        dev = max(
            _rel_dev(a0 + np.tensordot(point, b_scan, axes=1), a_p),
            _rel_dev(c0 + point @ d_scan, c_p),
        )
        for tau, tc in enumerate(time_couplings):
            factor = 1.0 if tc.rabi_parameter is None else point[tc.rabi_parameter]
            for ham, blk_b, blk_d in (
                (ham_r, time_blocks[tau][0], time_blocks[tau][1]),
                (ham_i, time_blocks[tau][2], time_blocks[tau][3]),
            ):
                b_p, d_p = generate_eom_time(ham[tau])
                dev = max(dev, _rel_dev(factor * blk_b, b_p), _rel_dev(factor * blk_d, d_p))
        if not dev <= _AFFINITY_TOL:
            raise ValueError(
                "RydIQule's equations of motion are not affine in this sensor's scanned "
                f"parameters {[q.label for q in parameters[:n_scan]]}: the unit-perturbation "
                f"blocks miss a test point by {dev:.1e} (relative)."
            )

    return SensorBlocks(
        a0=_frozen(a0),
        c0=_frozen(c0),
        b=_frozen(np.reshape(blocks_b, (len(blocks_b), n, n))),
        d=_frozen(np.reshape(blocks_d, (len(blocks_d), n))),
        coefficients=tuple(coefficients),
        parameters=tuple(parameters),
        time_couplings=tuple(time_couplings),
        dm_basis=tuple(str(s) for s in sensor.dm_basis()),
        axis_labels=axis_labels,
        scan_shape=scan_shape,
        doppler_shifts=doppler_shifts,
        rydiqule_version=str(rq.__version__),
    )


def doppler_mesh(sensor: rq.Sensor, doppler_mesh_method: Any = None) -> DopplerMesh:
    """RydIQule's Doppler classes and weights for ``sensor``, one row per class.

    ``doppler_mesh_method`` is RydIQule's own argument (``None`` gives its
    default 561-class split mesh). The classes come from
    ``rydiqule.doppler_utils.doppler_classes`` and ``doppler_mesh``; the
    weights are ``apply_doppler_weights`` applied to ones, so that
    ``sum_m weights[m] * x[m]`` is RydIQule's Doppler average.
    """
    classes = np.asarray(rq.doppler_utils.doppler_classes(method=doppler_mesh_method))
    spatial_dim = int(sensor.spatial_dim())
    if spatial_dim == 0:
        raise ValueError("the sensor has no coupling with a non-zero kvec, so no Doppler mesh")
    velocities, volumes = rq.doppler_utils.doppler_mesh(classes, spatial_dim)
    shape = tuple(int(s) for s in velocities.shape[1:])
    weights = rq.doppler_utils.apply_doppler_weights(np.ones(shape), velocities, volumes)
    return DopplerMesh(
        classes=_frozen(classes),
        velocities=_frozen(np.reshape(velocities, (spatial_dim, -1)).T),
        weights=_frozen(np.reshape(weights, -1)),
        shape=shape,
    )
