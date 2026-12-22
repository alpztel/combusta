"""Energy residual of the closed cycle from cylinder averages of a CFD solver.

Between intake valve closing and exhaust valve opening the cylinder is a closed system.
With the mass-averaged specific enthalpy $h$, including the enthalpy of formation, the
internal energy is $U = m h - p V$, and the First Law requires

$$R(\\theta) = U(\\theta) - U(\\theta_0) + \\int_{\\theta_0}^{\\theta} p\\,dV + Q_w(\\theta) = 0 .$$

Combustion does not appear, since it only converts enthalpy of formation. A negative $R$ is
energy that left the gas without being reported as work or wall heat. The crank angles at
which $R$ changes help to find the cause: a residual that grows during compression points to
the volume, the motion, or the wall heat; one that follows the heat release to the combustion
model; one that grows during the expansion to the treatment of the walls and the moving mesh.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import cumulative_trapezoid

FloatArray = NDArray[np.float64]

MAX_MASS_CHANGE: Final[float] = 0.005
"""Largest relative change of the cylinder mass that is accepted as a closed system."""


@dataclass(frozen=True, slots=True)
class EnergyResidual:
    """Terms of the closed-cycle energy balance, accumulated from the first crank angle [J].

    Attributes
    ----------
    crank_angle_deg : NDArray[np.float64]
        Crank angle [deg].
    internal_energy_change_j, work_j, wall_heat_loss_j : NDArray[np.float64]
        $U - U_0$, $\\int p\\,dV$, and $Q_w$ (positive for heat leaving the gas).
    residual_j : NDArray[np.float64]
        Sum of the three terms; zero if the averages conserve energy.
    """

    crank_angle_deg: FloatArray
    internal_energy_change_j: FloatArray
    work_j: FloatArray
    wall_heat_loss_j: FloatArray
    residual_j: FloatArray

    def change(self, start_deg: float, end_deg: float) -> float:
        """Change of the residual between two crank angles [J] (linear interpolation)."""
        theta = self.crank_angle_deg
        if not theta[0] - 1e-6 <= start_deg < end_deg <= theta[-1] + 1e-6:
            raise ValueError(f"start_deg < end_deg must lie inside the trace [{theta[0]:g}, {theta[-1]:g}] deg.")
        first, last = np.interp([start_deg, end_deg], theta, self.residual_j)
        return float(last - first)


def closed_cycle_energy_residual(
    crank_angle_deg: ArrayLike,
    pressure_pa: ArrayLike,
    volume_m3: ArrayLike,
    mass_kg: ArrayLike,
    specific_enthalpy_j_per_kg: ArrayLike,
    wall_heat_loss_j_per_deg: ArrayLike,
) -> EnergyResidual:
    """Energy balance of cylinder averages between the valve events (module docstring).

    Parameters
    ----------
    crank_angle_deg : ArrayLike
        Strictly increasing crank angle within the closed part of the cycle [deg].
    pressure_pa, volume_m3, mass_kg : ArrayLike
        Volume-averaged pressure [Pa], volume [m^3], and mass [kg] of the cylinder, with all
        volumes that are connected to it (pre-chamber, crevices).
    specific_enthalpy_j_per_kg : ArrayLike
        Mass-averaged specific enthalpy including the enthalpy of formation [J/kg].
    wall_heat_loss_j_per_deg : ArrayLike
        Wall heat-loss rate [J/deg], positive for heat leaving the gas.

    Raises
    ------
    ValueError
        Arrays of different length, or a mass that changes by more than
        :data:`MAX_MASS_CHANGE`: the flow would carry enthalpy that is not in the balance.
    """
    names = ("crank_angle_deg", "pressure_pa", "volume_m3", "mass_kg", "specific_enthalpy_j_per_kg", "wall_heat_loss_j_per_deg")
    given = (crank_angle_deg, pressure_pa, volume_m3, mass_kg, specific_enthalpy_j_per_kg, wall_heat_loss_j_per_deg)
    theta, p, v, m, h, loss = (np.asarray(values, dtype=np.float64) for values in given)
    if theta.ndim != 1 or theta.size < 2 or any(a.shape != theta.shape for a in (p, v, m, h, loss)):
        raise ValueError(f"{', '.join(names)} must be 1D arrays of the same length (at least 2).")
    if not all(np.all(np.isfinite(a)) for a in (theta, p, v, m, h, loss)):
        raise ValueError("All values must be finite.")
    if np.any(np.diff(theta) <= 0.0):
        raise ValueError("crank_angle_deg must be strictly increasing.")
    if np.any(m <= 0.0):
        raise ValueError("mass_kg must be > 0.")
    change = float(np.max(np.abs(m / m[0] - 1.0)))
    if change > MAX_MASS_CHANGE:
        raise ValueError(f"The mass changes by {100.0 * change:.2g} %: the cylinder is not closed. Use the part between "
                         "intake valve closing and exhaust valve opening.")
    energy = m * h - p * v
    work = np.asarray(cumulative_trapezoid(p, v, initial=0), dtype=np.float64)
    heat = np.asarray(cumulative_trapezoid(loss, theta, initial=0), dtype=np.float64)
    return EnergyResidual(theta, energy - energy[0], work, heat, energy - energy[0] + work + heat)
