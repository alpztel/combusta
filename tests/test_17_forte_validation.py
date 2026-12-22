"""Validation of the Forte readers against the solver's own cycle summary (local data only).

Solver output is not stored in the repository. Set ``COMBUSTA_FORTE_DATA`` to a folder
that contains Forte run directories; every directory below it that holds both
``thermo.csv`` and ``engine_summary.csv`` is checked:

* the gross IMEP and the peak pressure computed from the trace agree with the summary,
* the integrated wall heat-transfer rate agrees with the reported wall heat loss and is
  positive (Combusta's sign convention, heat leaving the gas),
* the burn-point angles of the summary lie in (-360, 360] deg ATDC,
* the energy balance of the averages closes until ignition and loses energy afterwards.

Without the variable, the tests are skipped.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import trapezoid

from combusta import closed_cycle_energy_residual, compute_imep, parse_engine_summary, parse_thermo_csv

_ROOT = os.environ.get("COMBUSTA_FORTE_DATA")
_RUNS = (
    sorted(p.parent for p in Path(_ROOT).rglob("engine_summary.csv") if (p.parent / "thermo.csv").is_file())
    if _ROOT
    else []
)

pytestmark = pytest.mark.skipif(not _RUNS, reason="COMBUSTA_FORTE_DATA not set or no Forte runs found")


@pytest.mark.parametrize("run", _RUNS, ids=lambda p: p.parent.name if p.name == "Nominal" else p.name)
def test_trace_reproduces_solver_summary(run: Path) -> None:
    summary = parse_engine_summary(run / "engine_summary.csv")
    data = parse_thermo_csv(run / "thermo.csv")
    theta, p, v = data.crank_angle_deg, data.pressure_pa, data.volume_m3

    imep = compute_imep(theta, p, v, displaced_volume_m3=summary.si("Displacement Volume"),
                        gross_window_deg=(float(theta[0]), float(theta[-1])))
    assert imep.imep_gross_pa == pytest.approx(summary.imep_pa, rel=5.0e-3)
    assert float(np.max(p)) == pytest.approx(summary.p_max_pa, rel=1.0e-4)

    assert data.wall_heat_loss_j_per_deg is not None
    q_wall = float(trapezoid(data.wall_heat_loss_j_per_deg, theta))
    assert q_wall > 0.0
    assert q_wall == pytest.approx(summary.wall_heat_loss_j, rel=1.0e-2)

    burn = [summary.burn_angle_deg(x) for x in (10, 50, 90)]
    assert all(-360.0 < a <= 360.0 for a in burn)
    assert burn[0] < burn[1] < burn[2]


@pytest.mark.parametrize("run", _RUNS, ids=lambda p: p.parent.name if p.name == "Nominal" else p.name)
def test_energy_is_lost_after_combustion_only(run: Path) -> None:
    """The averages close during compression; the loss grows during the expansion (issue #54)."""
    import pandas as pd

    table = pd.read_csv(run / "thermo.csv", skipinitialspace=True)
    table.columns = table.columns.str.strip()
    data = parse_thermo_csv(run / "thermo.csv")
    assert data.trapped_mass_kg is not None and data.wall_heat_loss_j_per_deg is not None
    result = closed_cycle_energy_residual(
        data.crank_angle_deg, data.pressure_pa, data.volume_m3, data.trapped_mass_kg,
        table["Averaged specific enthalpy (J/Kg)"].to_numpy(), data.wall_heat_loss_j_per_deg)
    released = table["Accumulated chemical heat release (J)"].to_numpy()
    spark = float(data.crank_angle_deg[np.argmax(released > 1.0)])
    assert np.abs(result.residual_j[data.crank_angle_deg <= spark]).max() < 0.05 * -result.work_j.min()
    assert result.residual_j[-1] < -0.08 * released[-1]
