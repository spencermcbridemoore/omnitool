# ADR 0015: The RydIQule extraction calls `generate_eom`; the `solver=` hook is the test oracle

- Status: accepted (ruling of 2026-12-01), as proposed by the adapter session
  under spec §9 item 1
- Date: 2026-12-01

## Context

The adapter builds `a0, c0, b[k], d[k]` from a RydIQule `Sensor` by unit
perturbations. The pinned source (rydiqule 2.1.3) offers two entry points.

`solve_time(..., solver=callable)` is public and hands the callable the
equations RydIQule integrates. But it raises unless a coupling has a
`time_dependence`, so steady-state sensors cannot be extracted; it solves a
steady state first for the initial condition; and it delivers the whole
stack, every scan point times every Doppler class, already summed with the
Doppler shifts.

`rydiqule.sensor_utils.generate_eom(hamiltonian, gamma)` is what
`solve_steady_state` and `solve_time` both call. It is internal API.

## Decision

The extraction calls the functions RydIQule's solvers call, on a deep copy
of the sensor whose scanned parameters are set to scalars: `generate_eom` on
`get_hamiltonian()` and `decoherence_matrix()` for the base point and each
unit perturbation; `timesolvers.generate_eom_time` on
`get_time_hamiltonian_components()` for each time-dependent coupling;
`doppler_utils.generate_doppler_shift_eom` on `get_doppler_shifts()` for the
Doppler block. A scanned `phase` is refused: the equations are not affine in
it. The blocks are then checked against RydIQule at one further point.

The `solver=` hook is the oracle of AD1, and `solve_steady_state` of AD2.

## Consequences

- No stack is materialised and nothing is solved: one small evaluation per
  scanned parameter.
- Sensors with and without time dependence go through one path.
- The tests compare two routes through RydIQule rather than one with
  itself, so a change in how RydIQule composes its equations fails AD1.
- The adapter depends on three internal functions and writes to the copy's
  `couplings` graph. The pin and the adapter CI job carry that risk.
