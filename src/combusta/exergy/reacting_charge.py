"""Exergy budget of a premixed charge that burns from unburned to burned gas.

:func:`~combusta.exergy.second_law.compute_exergy_rates` treats combustion as heat
supplied to a gas of constant composition. Here the charge consists of unburned gas and
its complete-combustion products at a common temperature and pressure, as in the
heat-release analysis (:func:`~combusta.thermo.heat_release.composition_change_factor`),
and its composition changes with the burned mass fraction $x$.

**Properties.** With absolute (formation-inclusive) energies and entropies,

$$u = (1-x)\\,u_u(T) + x\\,u_b(T), \\qquad s = (1-x)\\,s_u(T, P) + x\\,s_b(T, P), \\qquad
  R = (1-x) R_u + x R_b .$$

Unburned and burned gas are not mixed with each other; each entropy contains the mixing of
its own species, $s_i(T,P) = \\sum_k y_k [s_k^\\circ(T) - R_u \\ln(y_k P/P^\\circ)] / W$.

**Thermomechanical exergy** relative to the dead state at the current composition:

$$E_{tm} = m\\left[u(T) - u(T_0) + P_0 (v - R T_0 / P_0) - T_0\\,(s(T,P) - s(T_0,P_0))\\right].$$

**Balance.** The First Law $dU = -P\\,dV - \\delta Q_w$ and the entropy balance
$dS = -\\delta Q_w/T_w + dS_{gen}$ give, with $g = h - T s$ and $\\Delta g = g_u - g_b$,

$$m\\,\\Delta g(T_0, P_0)\\,dx = (P - P_0)\\,dV + \\left(1 - \\frac{T_0}{T_w}\\right)\\delta Q_w
  + dE_{tm} + T_0\\,dS_{gen},$$

$$T_0\\,dS_{gen} = T_0\\left[\\frac{m\\,\\Delta g(T, P)}{T}\\,dx
  + \\left(\\frac{1}{T_w} - \\frac{1}{T}\\right)\\delta Q_w\\right].$$

The left side is the exergy released by the reaction. The second equation follows from the
Gibbs relation of the reacting charge and does not use the balance, so the residual of the
first one checks the inputs. The heat release $dQ_{ch} = m\\,\\Delta h_c\\,dx$ gives $x$. When
both gases have the same heat capacities and gas constants, the equations reduce to those
of :func:`~combusta.exergy.second_law.compute_exergy_rates` with
$\\varphi = \\Delta g(T_0,P_0)/\\Delta h_c$.

**Meaning of the reaction exergy.** $\\Delta g(T_0, P_0)$ is the exergy of turning the premixed
charge into its products at $(T_0, P_0)$, with water as vapour. It is smaller than the
chemical exergy of the pure fuel (:func:`~combusta.exergy.dead_state.compute_fuel_chemical_exergy`)
by the exergy lost in mixing fuel and air and by the chemical exergy that the products
still have relative to the environment.

Derived for Combusta from the First and Second Law and the ideal-gas relations. The
entropy constants are those of the GRI-Mech 3.0 polynomials.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import cumulative_trapezoid

from combusta.constants import R_UNIVERSAL, STD_ATM_PA
from combusta.exceptions import PhysicalBoundsError
from combusta.exergy.dead_state import DeadStateConditions
from combusta.exergy.second_law import ExergyRatesResult, assemble_exergy_rates
from combusta.thermo.fuels import Fuel, make_product_mixture, make_reactant_mixture, product_moles, reactant_moles
from combusta.thermo.heat_release import REFERENCE_TEMPERATURE_K
from combusta.thermo.nasa_polynomials import NASAGasMixture

FloatArray = NDArray[np.float64]

ENTROPY_REFERENCE_PRESSURE_PA: Final[float] = STD_ATM_PA
"""Reference pressure $P^\\circ$ of the standard entropies [Pa]."""

BURNED_FRACTION_MARGIN: Final[float] = 0.05
"""Accepted excursion of the burned fraction below 0 and above 1, for noise and small errors of the
measured heat release (a Combusta heuristic)."""


def _mixing_entropy(moles: Mapping[str, float], molar_mass_kg_per_mol: float) -> float:
    """$-(R_u / W) \\sum_k y_k \\ln y_k$ [J/(kg K)]."""
    total = sum(moles.values())
    return -R_UNIVERSAL / molar_mass_kg_per_mol * sum(
        n / total * math.log(n / total) for n in moles.values() if n > 0.0)


def _entropy(gas: NASAGasMixture, mixing: float, temperature_k: ArrayLike, pressure_pa: ArrayLike) -> FloatArray:
    t = np.asarray(temperature_k, dtype=np.float64)
    if not np.all((t >= 200.0) & (t <= 6000.0)):
        raise PhysicalBoundsError("Temperature outside NASA 7-term validity range [200 K, 6000 K] or non-finite.")

    def polynomial(c: tuple[float, ...]) -> FloatArray:
        return np.asarray(c[0] * np.log(t) + t * (c[1] + t * (c[2] / 2.0 + t * (c[3] / 3.0 + t * c[4] / 4.0))) + c[6])

    standard = np.where(t < gas.t_mid_k, polynomial(gas.low_coeffs), polynomial(gas.high_coeffs))
    ratio = np.asarray(pressure_pa, dtype=np.float64) / ENTROPY_REFERENCE_PRESSURE_PA
    return np.asarray(gas.specific_gas_constant * (standard - np.log(ratio)) + mixing, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class ReactingCharge:
    """Unburned charge and its combustion products with their entropies of mixing.

    Build it with :meth:`from_fuel`.

    Parameters
    ----------
    unburned, burned : NASAGasMixture
        Gas models of the charge and of its products; both hold the same chemical elements.
    unburned_mixing_entropy_j_per_kg_k, burned_mixing_entropy_j_per_kg_k : float
        Entropy of mixing of the species of each gas [J/(kg K)].
    """

    unburned: NASAGasMixture
    burned: NASAGasMixture
    unburned_mixing_entropy_j_per_kg_k: float
    burned_mixing_entropy_j_per_kg_k: float

    @classmethod
    def from_fuel(cls, fuel: Fuel, lambda_air: float, *, burned_gas_mass_fraction: float = 0.0,
                  humidity_kg_per_kg: float = 0.0) -> ReactingCharge:
        """Premixed charge of ``fuel`` and air at $\\lambda$ and its complete-combustion products.

        The fuel must be a gas with a ``vapor_species``: without the fuel in the charge the
        elements of both gases differ and their Gibbs energies cannot be compared. For
        liquid fuels use :func:`~combusta.exergy.second_law.compute_exergy_rates`.
        ``burned_gas_mass_fraction`` is the recirculated and residual gas in the charge and
        ``humidity_kg_per_kg`` the water per kg dry air, as in :func:`~combusta.thermo.fuels.reactant_moles`.
        """
        if not fuel.is_gaseous:
            raise PhysicalBoundsError(
                f"Fuel '{fuel.name}' has no vapor_species; the exergy of a burning charge needs the fuel vapour in "
                "the unburned gas. Use compute_exergy_rates with the burned gas as gas_mixture instead."
            )
        charge = {"burned_gas_mass_fraction": burned_gas_mass_fraction, "humidity_kg_per_kg": humidity_kg_per_kg}
        unburned = make_reactant_mixture(fuel, lambda_air, **charge)
        burned = make_product_mixture(fuel, lambda_air, humidity_kg_per_kg=humidity_kg_per_kg)
        return cls(
            unburned=unburned, burned=burned,
            unburned_mixing_entropy_j_per_kg_k=_mixing_entropy(reactant_moles(fuel, lambda_air, **charge),
                                                               unburned.molar_mass_kg_per_mol),
            burned_mixing_entropy_j_per_kg_k=_mixing_entropy(product_moles(fuel, lambda_air, humidity_kg_per_kg=humidity_kg_per_kg),
                                                             burned.molar_mass_kg_per_mol),
        )

    @property
    def heat_of_combustion_j_per_kg(self) -> float:
        """$\\Delta h_c = h_u - h_b$ at 298.15 K per unit mass of charge [J/kg]."""
        t = np.array([REFERENCE_TEMPERATURE_K])
        return float((self.unburned.enthalpy(t) - self.burned.enthalpy(t))[0])

    def unburned_entropy(self, temperature_k: ArrayLike, pressure_pa: ArrayLike) -> FloatArray:
        """Absolute entropy $s_u(T, P)$ of the unburned gas [J/(kg K)]."""
        return _entropy(self.unburned, self.unburned_mixing_entropy_j_per_kg_k, temperature_k, pressure_pa)

    def burned_entropy(self, temperature_k: ArrayLike, pressure_pa: ArrayLike) -> FloatArray:
        """Absolute entropy $s_b(T, P)$ of the burned gas [J/(kg K)]."""
        return _entropy(self.burned, self.burned_mixing_entropy_j_per_kg_k, temperature_k, pressure_pa)

    def gibbs_difference(self, temperature_k: ArrayLike, pressure_pa: ArrayLike) -> FloatArray:
        """$\\Delta g = g_u - g_b$ at $(T, P)$ per unit mass of charge [J/kg]."""
        t = np.asarray(temperature_k, dtype=np.float64)
        dh = self.unburned.enthalpy(t) - self.burned.enthalpy(t)
        ds = self.unburned_entropy(t, pressure_pa) - self.burned_entropy(t, pressure_pa)
        return np.asarray(dh - t * ds, dtype=np.float64)

    def reaction_exergy_j_per_kg(self, dead_state: DeadStateConditions) -> float:
        """Exergy released by burning unit mass of charge, $\\Delta g(T_0, P_0)$ [J/kg]."""
        return float(self.gibbs_difference(dead_state.t0_k, dead_state.p0_pa))

    def exergy_factor(self, dead_state: DeadStateConditions) -> float:
        """$\\varphi = \\Delta g(T_0, P_0) / \\Delta h_c$ [-], for :func:`~combusta.exergy.second_law.compute_exergy_cycle_budget`."""
        return self.reaction_exergy_j_per_kg(dead_state) / self.heat_of_combustion_j_per_kg

    def thermomechanical_exergy(
        self,
        temperature_k: FloatArray,
        pressure_pa: FloatArray,
        volume_m3: FloatArray,
        burned_fraction: FloatArray,
        dead_state: DeadStateConditions,
        trapped_mass_kg: float,
    ) -> FloatArray:
        """$E_{tm}$ [J] at the burned mass fraction ``burned_fraction`` (module docstring)."""
        t0, p0, x = dead_state.t0_k, dead_state.p0_pa, burned_fraction

        def part(gas: NASAGasMixture, s: FloatArray, s0: FloatArray) -> FloatArray:
            du = gas.internal_energy(temperature_k) - gas.internal_energy(t0)
            return np.asarray(du - gas.specific_gas_constant * t0 - t0 * (s - s0), dtype=np.float64)

        e_u = part(self.unburned, self.unburned_entropy(temperature_k, pressure_pa), self.unburned_entropy(t0, p0))
        e_b = part(self.burned, self.burned_entropy(temperature_k, pressure_pa), self.burned_entropy(t0, p0))
        return np.asarray(trapped_mass_kg * ((1.0 - x) * e_u + x * e_b) + p0 * volume_m3, dtype=np.float64)


def compute_reacting_exergy_rates(
    crank_angle_deg: ArrayLike,
    pressure_pa: ArrayLike,
    temperature_k: ArrayLike,
    volume_m3: ArrayLike,
    dvolume_dtheta_m3_per_deg: ArrayLike,
    gross_heat_release_rate_j_per_deg: ArrayLike,
    wall_heat_loss_rate_j_per_deg: ArrayLike,
    dead_state: DeadStateConditions,
    trapped_mass_kg: float,
    wall_temperature_k: float,
    *,
    charge: ReactingCharge,
) -> ExergyRatesResult:
    """Exergy rates of a premixed charge whose composition follows the heat release.

    The arguments are those of :func:`~combusta.exergy.second_law.compute_exergy_rates`, with
    ``charge`` in place of the exergy factor and the gas model. The gross heat release must
    be the chemical heat release at 298.15 K, as
    :func:`~combusta.thermo.heat_release.compute_heat_release` gives it with
    ``burned_mixture``. Pass ``charge.exergy_factor(dead_state)`` to
    :func:`~combusta.exergy.second_law.compute_exergy_cycle_budget`.

    Raises
    ------
    PhysicalBoundsError
        Non-physical inputs, or a heat release that exceeds the heat of combustion of the
        trapped charge by more than ``BURNED_FRACTION_MARGIN``.
    """
    theta, p, t, v, dv, dq, dq_w = (
        np.asarray(a, dtype=np.float64) for a in (
            crank_angle_deg, pressure_pa, temperature_k, volume_m3, dvolume_dtheta_m3_per_deg,
            gross_heat_release_rate_j_per_deg, wall_heat_loss_rate_j_per_deg))
    if theta.ndim != 1 or any(a.shape != theta.shape for a in (p, t, v, dv, dq, dq_w)):
        raise ValueError("All traces must be 1D arrays of the same length as crank_angle_deg.")
    if not (np.all(p > 0.0) and np.all(v > 0.0)):
        raise PhysicalBoundsError("Pressure and volume must be strictly positive.")
    if not (trapped_mass_kg > 0.0 and wall_temperature_k > 0.0):
        raise PhysicalBoundsError("trapped_mass_kg and wall_temperature_k must be > 0.")

    q_full = trapped_mass_kg * charge.heat_of_combustion_j_per_kg
    dx = dq / q_full
    x = np.asarray(cumulative_trapezoid(dx, theta, initial=0), dtype=np.float64)
    if float(x.max()) > 1.0 + BURNED_FRACTION_MARGIN or float(x.min()) < -BURNED_FRACTION_MARGIN:
        raise PhysicalBoundsError(
            f"The cumulative heat release spans {float(x.min()):.3f} to {float(x.max()):.3f} of the heat of combustion "
            f"of the trapped charge ({q_full:.4g} J). Check the trapped mass, lambda, and the heat release."
        )

    t0 = dead_state.t0_k
    return assemble_exergy_rates(
        theta,
        thermomechanical_exergy_j=charge.thermomechanical_exergy(t, p, v, x, dead_state, trapped_mass_kg),
        work=(p - dead_state.p0_pa) * dv,
        heat_loss=(1.0 - t0 / wall_temperature_k) * dq_w,
        source=trapped_mass_kg * charge.reaction_exergy_j_per_kg(dead_state) * dx,
        destruction=t0 * (trapped_mass_kg * charge.gibbs_difference(t, p) / t * dx
                          + (1.0 / wall_temperature_k - 1.0 / t) * dq_w),
    )
