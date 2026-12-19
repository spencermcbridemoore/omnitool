"""The project's four-level Rb ladder, defined once (ADR 0017, spec §10).

The adapter tests (``test_rydiqule_extraction.py``) and the baseline scripts
under ``benchmarks/baselines/`` import the ladder from here, so that they
solve the same problem. It needs ``rydiqule`` (``omnitool[rydiqule]``).

The research script ``docs/handoff/repo-seeds/stiffness_check.py`` takes its
rates from an ``rq_setup`` module that is not in the repository, so the five
constants marked "step 1's choice" below were chosen in step 1 of the spec's
order of work, with the adapter tests, and are the project's by ruling ("Use
step 1's rates"). They are typical of a room-temperature Rb ladder and are
not claimed to be the research phase's values. Everything else (four levels;
probe at 780 nm and coupling at 480 nm counter-propagating; ``vP = 242 m/s``;
an RF coupling of 5 Mrad/s with 30 % amplitude modulation at 0.5 MHz; decays
1→0, 2→1, 3→2 and transit broadening) is that script's. Units are
RydIQule's: Mrad/s, microseconds, Mrad/m.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import rydiqule as rq  # type: ignore[import-not-found]

TWO_PI = 2 * np.pi
K_PROBE = TWO_PI / 780e-9 * 1e-6  # Mrad/m, as in stiffness_check.py
K_COUPLE = TWO_PI / 480e-9 * 1e-6  # Mrad/m, as in stiffness_check.py
VP = 242.0  # m/s, as in stiffness_check.py
RABI_RF = 5.0  # Mrad/s, as in stiffness_check.py
RABI_PROBE = TWO_PI * 0.5  # step 1's choice: a weak probe
RABI_COUPLE = TWO_PI * 2.0  # step 1's choice
GAMMA_P = TWO_PI * 6.07  # step 1's choice: the Rb D2 linewidth to three figures
GAMMA_RYD = TWO_PI * 0.01  # step 1's choice: 10 kHz Rydberg decay
GAMMA_TRANSIT = TWO_PI * 0.1  # step 1's choice: 100 kHz transit broadening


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
