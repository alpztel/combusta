"""Cost and accuracy of the manufactured pre-chamber integration under round-off-sized perturbations.

The orifice flow is not Lipschitz at equal pressures. With the implicit LSODA a
relative change of 1e-12 in the initial pressure raised the cost of a manufactured
pre-chamber cycle by a factor of 100 (several minutes on CI). The test counts
right-hand-side evaluations, not seconds, so it does not depend on the machine.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.integrate

from combusta import HYDROGEN, SliderCrankGeometry, manufactured_pre_chamber_cycle
import combusta.synthetic as synthetic
from combusta.prechamber import PreChamberGeometry

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
PC = PreChamberGeometry(volume_m3=1.0e-6, orifice_count=6, orifice_diameter_m=1.2e-3, discharge_coefficient=0.7)
# Pre-chamber energy share and combustion efficiency per composition (the burned/unburned
# cycle can only burn the charge each volume holds, see test_25).
COMPOSITIONS = {"frozen": (None, 1.0), "burned_unburned": (0.01, 0.9)}
# RK45 needs about 3e4 evaluations and agrees with a DOP853 reference to 4e-8; LSODA needed
# 2.5e6 evaluations for the perturbed starts below.
MAX_EVALUATIONS = 1.0e5


@pytest.mark.strict_audit
@pytest.mark.parametrize("composition", list(COMPOSITIONS))
def test_cost_and_result_are_insensitive_to_round_off(monkeypatch, composition) -> None:
    evaluations: list[int] = []
    solve = scipy.integrate.solve_ivp

    def counting_solve_ivp(*args, **kwargs):
        sol = solve(*args, **kwargs)
        evaluations.append(int(sol.nfev))
        return sol

    monkeypatch.setattr(synthetic, "solve_ivp", counting_solve_ivp)
    share, efficiency = COMPOSITIONS[composition]
    cycles = [
        manufactured_pre_chamber_cycle(
            GEOM, PC, HYDROGEN, lambda_air=2.0, rpm=2000.0,
            composition="frozen" if composition == "frozen" else "burned_unburned",
            p_ivc_pa=1.0e5 * (1.0 + eps), pc_energy_fraction=share, combustion_efficiency=efficiency,
        )
        for eps in (0.0, -1e-12, 1e-12)
    ]
    assert len(evaluations) == 3 and max(evaluations) < MAX_EVALUATIONS, evaluations
    for other in cycles[1:]:
        for field in ("pre_chamber_pressure_pa", "main_chamber_pressure_pa"):
            np.testing.assert_allclose(getattr(other, field), getattr(cycles[0], field), rtol=1e-7)
