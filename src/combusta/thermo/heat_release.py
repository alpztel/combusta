"""Single-zone First-Law AHRR, burn-fraction (CA10/50/90), IMEP, and knock metrics.

Implements Heywood (2018) single-zone Apparent & Gross Heat Release Rate with
variable $\\gamma(T)$, sub-degree cubic spline Mass Fraction Burned (MFB)
extraction, cycle-integrated IMEP, and MAPO / Eng (2002) Ringing Intensity.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from combusta.exceptions import PhysicalBoundsError
from combusta.signal.filtering import (
    DerivativeMethod,
    butterworth_zero_phase,
    compute_derivative,
)
from combusta.thermo.fuels import blend_burned_unburned
from combusta.thermo.nasa_polynomials import (
    DRY_AIR,
    GAS_TEMPERATURE_RANGE_K,
    NASAGasMixture,
)

FloatArray = NDArray[np.float64]

REFERENCE_TEMPERATURE_K: float = 298.15
"""Reference temperature of the heat of combustion [K] (standard state, as for the LHV)."""


def composition_change_factor(
    temperature_k: FloatArray,
    mass_fraction_burned: FloatArray,
    unburned: NASAGasMixture,
    burned: NASAGasMixture,
    reference_temperature_k: float = REFERENCE_TEMPERATURE_K,
    *,
    gamma: FloatArray | None = None,
) -> FloatArray:
    """Ratio of the chemical heat release to the classical gross heat release, $f(T, x_b)$.

    For a closed single-zone charge of unburned and burned ideal gas at a common
    temperature $T$, with absolute (formation-inclusive) internal energies $u_u(T)$,
    $u_b(T)$ and the burned fraction rising by $dx_b$, the First Law
    $d(m u) = -p\\,dV - \\delta Q_{ht}$ together with $pV = m R(x_b) T$ gives

    $$\\underbrace{\\frac{\\gamma}{\\gamma-1} p \\frac{dV}{d\\theta}
      + \\frac{1}{\\gamma-1} V \\frac{dp}{d\\theta} + \\frac{dQ_{ht}}{d\\theta}}_{
      \\text{classical gross rate}}
      = m D(T, x_b) \\frac{dx_b}{d\\theta}, \\qquad
      D = u_u(T) - u_b(T) + c_v T \\frac{R_b - R_u}{R}$$

    with $c_v$, $R$, $\\gamma$ blended at $x_b$. The chemical heat release at the
    reference state, $dQ_{ch} = m \\Delta h_c\\, dx_b$ with
    $\\Delta h_c = h_u(T_0) - h_b(T_0)$, is therefore the classical rate times

    $$f = \\frac{\\Delta h_c}{D(T, x_b)}.$$

    $f = 1$ when the two gases have equal $c_v(T)$ and $R$. The second term of $D$ is
    the change of the number of moles: hydrogen combustion reduces it (2 H2 + O2 ->
    2 H2O), so $R_b < R_u$, $D < \\Delta h_c$, and the classical rate underestimates
    the heat release, by 5-9 % for hydrogen at $\\lambda = 2$. Heywood (2018, Sec. 9.2.2)
    derives the classical rate neglecting the change of $R$, since burned and unburned
    gas usually have nearly the same molecular weight; for hydrogen they do not. The relation
    follows from the First Law and the ideal-gas law (derived for Combusta); it uses
    the same frozen-composition unburned and burned mixtures as the property blend.

    Parameters
    ----------
    temperature_k : NDArray[np.float64]
        Gas temperature $T$ [K].
    mass_fraction_burned : NDArray[np.float64]
        Burned mass fraction $x_b$ [-] used for the property blend.
    unburned, burned : NASAGasMixture
        Unburned charge and complete-combustion products.
    reference_temperature_k : float, default=298.15
        Reference temperature $T_0$ of the heat of combustion [K].
    gamma : NDArray[np.float64] | None, optional
        $\\gamma$ of the gas in the cylinder, if it is not the blend at $x_b$ because part of the
        fuel is still to be injected (:class:`FuelInjection`); then $c_v / R = 1/(\\gamma - 1)$.

    Returns
    -------
    NDArray[np.float64]
        Factor $f$ [-].
    """
    t = np.asarray(temperature_k, dtype=np.float64)
    r_u, r_b = unburned.specific_gas_constant, burned.specific_gas_constant
    t0 = np.array([reference_temperature_k])
    dh_ref = float((unburned.enthalpy(t0) - burned.enthalpy(t0))[0])
    if dh_ref <= 0.0:
        raise PhysicalBoundsError("Unburned and burned mixtures give no heat of combustion.")
    if gamma is None:
        props = blend_burned_unburned(t, mass_fraction_burned, unburned, burned)
        moles = props.cv_j_per_kg_k * t * (r_b - r_u) / props.r_specific_j_per_kg_k
    else:
        moles = t * (r_b - r_u) / (np.asarray(gamma, dtype=np.float64) - 1.0)
    d = unburned.internal_energy(t) - burned.internal_energy(t) + moles
    if np.any(d <= 0.0):
        raise PhysicalBoundsError("Composition-change factor undefined: D(T, x_b) <= 0.")
    return np.asarray(dh_ref / d, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class FuelInjection:
    """Fuel that enters the cylinder during the analysis, for :func:`compute_heat_release`.

    The composition of the closed system stays the reference: with the final mass $m$, the
    cylinder holds the blend of unburned and burned gas at $x_b$ without the fuel mass $m_r$ that
    is still to come, so $U = m\\,[(1 - x_b) u_u + x_b u_b] - m_r u_f$. The First Law of the open
    system then gives

    $$\\frac{dQ_{ch}}{d\\theta} = f \\left[\\frac{\\gamma}{\\gamma-1} p \\frac{dV}{d\\theta}
      + \\frac{1}{\\gamma-1} V \\frac{dp}{d\\theta} + \\frac{dQ_{ht}}{d\\theta}
      - \\left(h_{in} - u_f(T) + \\frac{R_f T}{\\gamma - 1}\\right) \\frac{dm_i}{d\\theta}\\right]$$

    with $\\gamma$ of the gas in the cylinder and $dm_i = -dm_r$. Derived for Combusta in
    ``docs/theory.md``, Section 3.

    Attributes
    ----------
    fuel : NASAGasMixture
        Gas model of the fuel. The unburned mixture must contain this fuel.
    injected_mass_kg : NDArray[np.float64]
        Mass injected until each crank angle [kg], from 0, not decreasing.
    total_mass_kg : float
        Mass that is injected in total [kg]. It is part of ``trapped_mass_kg``.
    enthalpy_j_per_kg : float
        Specific enthalpy $h_{in}$ of the fuel before the injector [J/kg], with the enthalpy of
        formation of ``fuel``; for an ideal gas ``fuel.enthalpy(temperature)``.
    """

    fuel: NASAGasMixture
    injected_mass_kg: FloatArray
    total_mass_kg: float
    enthalpy_j_per_kg: float

    def __post_init__(self) -> None:
        mass = np.asarray(self.injected_mass_kg, dtype=np.float64)
        if not (np.isfinite(self.total_mass_kg) and self.total_mass_kg > 0.0 and np.isfinite(self.enthalpy_j_per_kg)):
            raise PhysicalBoundsError("The injected mass must be > 0 kg and its enthalpy finite.")
        margin = 1e-9 * self.total_mass_kg
        if mass.ndim != 1 or not np.all(np.isfinite(mass)) or np.any(np.diff(mass) < -margin) or (
                mass.size and (mass[0] < -margin or mass[-1] > self.total_mass_kg + margin)):
            raise PhysicalBoundsError("injected_mass_kg must rise from >= 0 kg to at most total_mass_kg.")
        object.__setattr__(self, "injected_mass_kg", mass)

    @property
    def remaining_mass_kg(self) -> FloatArray:
        """Fuel mass $m_r$ that is still to be injected [kg]."""
        return np.asarray(self.total_mass_kg - self.injected_mass_kg, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class HeatReleaseResult:
    """First-Law Apparent and Gross Heat Release Rate results in strict SI units.

    Attributes
    ----------
    crank_angle_deg : NDArray[np.float64]
        Crank angle $\\theta$ [deg].
    gamma : NDArray[np.float64]
        Instantaneous specific heat ratio $\\gamma(T)$ [-].
    dp_dtheta_pa_per_deg : NDArray[np.float64]
        Pressure derivative $dP/d\\theta$ [$\\text{Pa/deg}$].
    dv_dtheta_m3_per_deg : NDArray[np.float64]
        Volume derivative $dV/d\\theta$ [$\\text{m}^3/\\text{deg}$].
    dq_net_j_per_deg : NDArray[np.float64]
        Apparent net heat-release rate $dQ_n/d\\theta$ [$\\text{J/deg}$].
    dq_ht_j_per_deg : NDArray[np.float64]
        Wall heat-transfer loss rate $dQ_{ht}/d\\theta$ [$\\text{J/deg}$].
    dq_gross_j_per_deg : NDArray[np.float64]
        Gross chemical heat-release rate $dQ_{\\text{gross}}/d\\theta$ [$\\text{J/deg}$].
    cumulative_net_j : NDArray[np.float64]
        Cumulative net heat release $Q_n(\\theta)$ [J].
    cumulative_gross_j : NDArray[np.float64]
        Cumulative gross heat release $Q_{\\text{gross}}(\\theta)$ [J].
    mass_fraction_burned : NDArray[np.float64] | None
        Mass fraction burned $x_b(\\theta)$ [-] used to blend unburned/burned gas
        properties, or ``None`` when a single mixture was used.
    property_iterations : int
        Fixed-point iterations needed for the $x_b$-dependent $\\gamma$ to converge
        (0 for a single mixture).
    composition_factor : NDArray[np.float64] | None
        Factor $f(T, x_b)$ of :func:`composition_change_factor` applied to the gross
        rate, or ``None`` when it was not applied.
    """

    crank_angle_deg: FloatArray
    gamma: FloatArray
    dp_dtheta_pa_per_deg: FloatArray
    dv_dtheta_m3_per_deg: FloatArray
    dq_net_j_per_deg: FloatArray
    dq_ht_j_per_deg: FloatArray
    dq_gross_j_per_deg: FloatArray
    cumulative_net_j: FloatArray
    cumulative_gross_j: FloatArray
    mass_fraction_burned: FloatArray | None = None
    property_iterations: int = 0
    composition_factor: FloatArray | None = None


@dataclass(frozen=True, slots=True)
class BurnFractionMetrics:
    """Sub-degree Mass Fraction Burned (MFB) combustion phasing metrics.

    Attributes
    ----------
    ca10_deg : float
        Crank angle at 10% cumulative heat release [deg].
    ca50_deg : float
        Crank angle at 50% cumulative heat release [deg].
    ca90_deg : float
        Crank angle at 90% cumulative heat release [deg].
    burn_duration_10_90_deg : float
        10%–90% combustion duration $\\Delta\\theta_{10\\text{--}90}$ [deg].
    total_heat_j : float
        Total integrated heat release across combustion window [J].
    crank_angle_deg : NDArray[np.float64]
        Window crank angle array [deg].
    mfb : NDArray[np.float64]
        Normalized cumulative burn fraction $x_b(\\theta)$ [-].
    """

    ca10_deg: float
    ca50_deg: float
    ca90_deg: float
    burn_duration_10_90_deg: float
    total_heat_j: float
    crank_angle_deg: FloatArray
    mfb: FloatArray


@dataclass(frozen=True, slots=True)
class IMEPResult:
    """Indicated Mean Effective Pressure and cycle work summary in SI units.

    Attributes
    ----------
    imep_gross_pa : float
        Closed compression/expansion ($[-180^\\circ, +180^\\circ]$) IMEP [Pa].
    imep_net_pa : float
        Full-domain net IMEP [Pa].
    pmep_pa : float
        Pumping Mean Effective Pressure $\\text{IMEP}_g - \\text{IMEP}_n$ [Pa].
    indicated_work_gross_j : float
        Closed compression/expansion indicated boundary work [J].
    indicated_work_net_j : float
        Full-domain net indicated boundary work $\\oint P\\,dV$ [J].
    """

    imep_gross_pa: float
    imep_net_pa: float
    pmep_pa: float
    indicated_work_gross_j: float
    indicated_work_net_j: float


@dataclass(frozen=True, slots=True)
class KnockMetrics:
    """Acoustic knock amplitude (MAPO) and Eng (2002) Ringing Intensity metrics.

    Attributes
    ----------
    mapo_pa : float
        Maximum Amplitude of Pressure Oscillations $\\max|\\Delta P_{\\text{knock}}|$ [Pa].
    ringing_intensity_w_m2 : float
        Eng (2002) acoustic Ringing Intensity $RI$ [$\\text{W/m}^2$].
    max_dp_dtheta_pa_per_deg : float
        Peak cylinder pressure-rise rate $(dP/d\\theta)_{\\max}$ [$\\text{Pa/deg}$].
    knock_pressure_pa : NDArray[np.float64] | None
        Zero-phase bandpass-isolated acoustic pressure oscillation trace [Pa],
        or ``None`` when ``use_prr_correlation=True``.
    method : str
        How ``mapo_pa`` was obtained: ``"bandpass"`` (measured oscillation) or
        ``"pressure_rise_correlation"`` (Eng's estimate from the pressure-rise rate).
    """

    mapo_pa: float
    ringing_intensity_w_m2: float
    max_dp_dtheta_pa_per_deg: float
    knock_pressure_pa: FloatArray | None = None
    method: Literal["bandpass", "pressure_rise_correlation"] = "bandpass"


def compute_heat_release(
    crank_angle_deg: FloatArray,
    pressure_pa: FloatArray,
    volume_m3: FloatArray,
    *,
    temperature_k: FloatArray | None = None,
    gamma: FloatArray | float | None = None,
    dv_dtheta_m3_per_deg: FloatArray | None = None,
    dq_ht_j_per_deg: FloatArray | Callable[[FloatArray], FloatArray] | None = None,
    mixture: NASAGasMixture = DRY_AIR,
    burned_mixture: NASAGasMixture | None = None,
    combustion_window_deg: tuple[float, float] | None = None,
    max_property_iterations: int = 50,
    property_tolerance: float = 1.0e-9,
    derivative_method: DerivativeMethod = "auto",
    trapped_mass_kg: float | None = None,
    composition_change: bool = True,
    injection: FuelInjection | None = None,
) -> HeatReleaseResult:
    """Compute single-zone Apparent & Gross Heat Release Rate (Heywood, 2018).

    Evaluates the First-Law closed-system energy balance (Heywood, 2018, Eq. 9.27):

    $$\\frac{dQ_n}{d\\theta} = \\frac{\\gamma(T)}{\\gamma(T) - 1} P \\frac{dV}{d\\theta}
      + \\frac{1}{\\gamma(T) - 1} V \\frac{dP}{d\\theta}$$

    $$\\frac{dQ_{\\text{gross}}}{d\\theta} = \\frac{dQ_n}{d\\theta} + \\frac{dQ_{ht}}{d\\theta}$$

    Parameters
    ----------
    crank_angle_deg : NDArray[np.float64]
        Strictly increasing crank angle $\\theta$ [deg].
    pressure_pa : NDArray[np.float64]
        In-cylinder absolute pressure $P(\\theta)$ [Pa] (optionally pre-filtered).
    volume_m3 : NDArray[np.float64]
        Instantaneous cylinder volume $V(\\theta)$ [$\\text{m}^3$].
    temperature_k : NDArray[np.float64] | None, optional
        Mass-averaged gas temperature $T(\\theta)$ [K] for NASA $\\gamma(T)$ evaluation;
        mandatory unless explicit ``gamma`` is provided.
    gamma : NDArray[np.float64] | float | None, optional
        Explicit specific heat ratio $\\gamma$ [-] (used for analytical polytropic
        verification where $\\gamma = \\kappa$). When ``None``, evaluated via NASA
        7-term polynomials from ``temperature_k``.
    dv_dtheta_m3_per_deg : NDArray[np.float64] | None, optional
        Analytical volume derivative $dV/d\\theta$ [$\\text{m}^3/\\text{deg}$]; computed
        numerically via 4th-order differentiation if omitted.
    dq_ht_j_per_deg : NDArray[np.float64] | Callable | None, optional
        Wall heat-loss rate $dQ_{ht}/d\\theta$ [$\\text{J/deg}$], or a function that returns it
        for a gas temperature [K]. The function is evaluated again whenever the iteration
        on $x_b$ changes the temperature.
    mixture : NASAGasMixture, default=DRY_AIR
        NASA polynomial gas model used when ``gamma is None``. When ``burned_mixture``
        is given, this is the unburned charge (e.g. from ``make_reactant_mixture``).
    burned_mixture : NASAGasMixture | None, optional
        Burned-gas model (e.g. from ``make_product_mixture``). When provided,
        $\\gamma(T, x_b)$ blends unburned and burned properties by mass fraction burned
        (``blend_burned_unburned``), with $x_b(\\theta)$ taken as the normalized
        cumulative gross heat release over ``combustion_window_deg``. Because $x_b$
        depends on the heat release it is resolved by fixed-point iteration
        (Gatowski et al., 1984, SAE 841359; Brunt et al., 1998, SAE 981052).
    combustion_window_deg : tuple[float, float] | None, optional
        Crank-angle window [deg] over which $x_b$ rises from 0 to 1; defaults to the
        full trace. $x_b = 0$ before and $x_b = 1$ after the window.
    max_property_iterations : int, default=50
        Maximum fixed-point iterations for $x_b$.
    property_tolerance : float, default=1e-9
        Convergence threshold on $\\max|\\Delta x_b|$ [-].
    derivative_method : {"auto", "central4", "spline"}, default="auto"
        Numerical differentiation scheme for $dP/d\\theta$ (and $dV/d\\theta$ if needed).
    trapped_mass_kg : float | None, optional
        Trapped mass $m$ [kg]. Used only when ``temperature_k`` is ``None``: the gas
        temperature is then reconstructed from the ideal-gas law $T = PV / (m R)$. With
        ``burned_mixture`` the gas constant follows the composition,
        $R = (1 - x_b) R_u + x_b R_b$, and $T$ is updated in every fixed-point
        iteration. A constant unburned $R_u$ would bias $T$ when combustion changes the
        number of moles, as it does for hydrogen (2 H2 + O2 -> 2 H2O, a 1/3 mole reduction).
    composition_change : bool, default=True
        With ``burned_mixture``, multiply the gross rate by the factor of
        :func:`composition_change_factor`, which accounts for the change of the gas
        constant and of the sensible energy as unburned gas turns into burned gas. The
        gross heat release is then the chemical heat release at 298.15 K, directly
        comparable with $m_f Q_{LHV}$; the net rate is gross minus wall heat loss.
        ``False`` gives the classical rates above. Ignored without ``burned_mixture``.
    injection : FuelInjection | None, optional
        Fuel that is injected during the trace. ``trapped_mass_kg`` is then required, also with
        ``temperature_k``, and includes all injected fuel; ``mixture`` contains it as well.
        Needs ``composition_change`` with ``burned_mixture``.

    Returns
    -------
    HeatReleaseResult
        Complete First-Law net/gross HRR and cumulative energy arrays in SI units.
    """
    theta = np.asarray(crank_angle_deg, dtype=np.float64)
    p_pa = np.asarray(pressure_pa, dtype=np.float64)
    v_m3 = np.asarray(volume_m3, dtype=np.float64)

    if theta.ndim != 1 or not (theta.shape == p_pa.shape == v_m3.shape):
        raise ValueError("crank_angle_deg, pressure_pa, and volume_m3 must be 1D arrays of identical length.")
    if not (np.all(p_pa > 0.0) and np.all(v_m3 > 0.0)):
        raise PhysicalBoundsError("pressure_pa and volume_m3 must be finite and strictly positive.")

    if trapped_mass_kg is not None:
        if not np.isfinite(trapped_mass_kg) or trapped_mass_kg <= 0.0:
            raise PhysicalBoundsError("trapped_mass_kg must be finite and > 0.")
        if gamma is not None:
            raise ValueError("trapped_mass_kg cannot be combined with an explicit gamma.")
    temperature_from_mass = temperature_k is None and trapped_mass_kg is not None
    if injection is not None:
        if trapped_mass_kg is None:
            raise ValueError("injection needs trapped_mass_kg, the mass after the injection.")
        if burned_mixture is not None and not composition_change:
            raise ValueError("injection needs composition_change=True.")
        if injection.injected_mass_kg.shape != theta.shape:
            raise ValueError("injected_mass_kg must match crank_angle_deg shape.")
        if injection.total_mass_kg >= trapped_mass_kg:
            raise PhysicalBoundsError("The injected mass must be smaller than trapped_mass_kg, which includes it.")
    # Gas constant and heat capacity [J/K] of the fuel that is still to be injected.
    missing_mr: FloatArray | float = 0.0 if injection is None else injection.remaining_mass_kg * injection.fuel.specific_gas_constant

    def check_range(t_vals: FloatArray) -> None:
        outside = ~((t_vals >= GAS_TEMPERATURE_RANGE_K[0]) & (t_vals <= GAS_TEMPERATURE_RANGE_K[1]))
        if temperature_from_mass and np.any(outside):
            i = int(np.argmax(outside))
            raise PhysicalBoundsError(
                f"The gas temperature p V / (m R) is {t_vals[i]:.4g} K at {theta[i]:g} deg (p = {p_pa[i] / 1e5:.4g} bar), "
                f"outside the range of the gas properties, {GAS_TEMPERATURE_RANGE_K[0]:g} to {GAS_TEMPERATURE_RANGE_K[1]:g} K. "
                "Check trapped_mass_kg, the pressure level (pegging, units), and the valve timings. A motored cycle "
                "with much blow-by has less mass during the expansion than the trapped mass.")

    def ideal_gas_temperature(r_specific: FloatArray | float) -> FloatArray:
        assert trapped_mass_kg is not None
        return np.asarray(p_pa * v_m3 / (trapped_mass_kg * r_specific - missing_mr), dtype=np.float64)

    def gamma_during_injection(t_vals: FloatArray, r_specific: FloatArray | float, cv: FloatArray) -> FloatArray:
        """$\\gamma$ of the blend with ``r_specific`` and ``cv`` without the fuel that is still to come."""
        assert injection is not None and trapped_mass_kg is not None
        capacity = trapped_mass_kg * cv - injection.remaining_mass_kg * injection.fuel.cv(t_vals)
        return np.asarray(1.0 + (trapped_mass_kg * r_specific - missing_mr) / capacity, dtype=np.float64)

    if temperature_from_mass:
        temperature_k = ideal_gas_temperature(mixture.specific_gas_constant)

    if gamma is None:
        if temperature_k is None:
            raise ValueError(
                "Provide temperature_k (or trapped_mass_kg) for NASA gamma(T), or explicit gamma."
            )
        t_arr = np.asarray(temperature_k, dtype=np.float64)
        if t_arr.shape != theta.shape:
            raise ValueError("temperature_k must share the same shape as crank_angle_deg.")
        check_range(t_arr)
        gamma_arr = mixture.gamma(t_arr) if injection is None else gamma_during_injection(
            t_arr, mixture.specific_gas_constant, mixture.cv(t_arr))
    elif isinstance(gamma, (int, float)):
        if not np.isfinite(gamma) or gamma <= 1.0:
            raise PhysicalBoundsError("Specific heat ratio gamma must be finite and > 1.0.")
        gamma_arr = np.full_like(theta, float(gamma))
    else:
        gamma_arr = np.asarray(gamma, dtype=np.float64)
        if gamma_arr.shape != theta.shape:
            raise ValueError("gamma array must share the same shape as crank_angle_deg.")
        if not np.all(gamma_arr > 1.0):
            raise PhysicalBoundsError("Specific heat ratio gamma must be finite and > 1.0 everywhere.")

    dp_dtheta = compute_derivative(theta, p_pa, method=derivative_method)
    if dv_dtheta_m3_per_deg is not None:
        dv_dtheta = np.asarray(dv_dtheta_m3_per_deg, dtype=np.float64)
        if dv_dtheta.shape != theta.shape:
            raise ValueError("dv_dtheta_m3_per_deg must match crank_angle_deg shape.")
    else:
        dv_dtheta = compute_derivative(theta, v_m3, method=derivative_method)

    def wall_loss(t_vals: FloatArray | None) -> FloatArray:
        if dq_ht_j_per_deg is None:
            return np.zeros_like(theta)
        if callable(dq_ht_j_per_deg):
            if t_vals is None:
                raise ValueError("A wall heat-loss function needs temperature_k or trapped_mass_kg.")
            loss = np.asarray(dq_ht_j_per_deg(t_vals), dtype=np.float64)
        else:
            loss = np.asarray(dq_ht_j_per_deg, dtype=np.float64)
        if loss.shape != theta.shape:
            raise ValueError("dq_ht_j_per_deg must match crank_angle_deg shape.")
        return loss

    def first_law(gamma_vals: FloatArray, loss: FloatArray) -> tuple[FloatArray, FloatArray]:
        inv_gm1 = 1.0 / (gamma_vals - 1.0)
        net = gamma_vals * inv_gm1 * p_pa * dv_dtheta + inv_gm1 * v_m3 * dp_dtheta
        return net, net + loss

    injection_rate = None if injection is None else compute_derivative(theta, injection.injected_mass_kg, method=derivative_method)

    def injected_energy(t_vals: FloatArray, gamma_vals: FloatArray) -> FloatArray:
        """Part of the classical gross rate that comes from the injected fuel [J/deg]."""
        assert injection is not None and injection_rate is not None
        fuel = injection.fuel
        return np.asarray(injection_rate * (injection.enthalpy_j_per_kg - fuel.internal_energy(t_vals)
                                            + fuel.specific_gas_constant * t_vals / (gamma_vals - 1.0)), dtype=np.float64)

    dq_ht = wall_loss(None if temperature_k is None else np.asarray(temperature_k, dtype=np.float64))
    dq_net, dq_gross = first_law(gamma_arr, dq_ht)
    if injection is not None:
        dq_gross = dq_gross - injected_energy(np.asarray(temperature_k, dtype=np.float64), gamma_arr)
        dq_net = dq_gross - dq_ht
    x_b_result: FloatArray | None = None
    composition_factor: FloatArray | None = None
    iterations = 0

    if burned_mixture is not None:
        if gamma is not None or temperature_k is None:
            raise ValueError("burned_mixture requires temperature_k and no explicit gamma.")
        if max_property_iterations < 1 or property_tolerance <= 0.0:
            raise ValueError("max_property_iterations must be >= 1 and property_tolerance > 0.")
        t_arr = np.asarray(temperature_k, dtype=np.float64)
        w_start, w_end = combustion_window_deg or (float(theta[0]), float(theta[-1]))
        if not (theta[0] <= w_start < w_end <= theta[-1]):
            raise ValueError("combustion_window_deg must be an increasing pair inside the trace.")

        x_b = np.zeros_like(theta)
        converged = False
        change = float("inf")
        r_u, r_b = mixture.specific_gas_constant, burned_mixture.specific_gas_constant
        burned_gas = burned_mixture

        def change_factor(t_vals: FloatArray, x_vals: FloatArray, g_vals: FloatArray) -> FloatArray:
            return composition_change_factor(t_vals, x_vals, mixture, burned_gas, gamma=None if injection is None else g_vals)

        def blended_rates(
            t_vals: FloatArray, x_vals: FloatArray, loss: FloatArray
        ) -> tuple[FloatArray, FloatArray, FloatArray]:
            props = blend_burned_unburned(t_vals, x_vals, mixture, burned_gas)
            g_vals = props.gamma if injection is None else gamma_during_injection(
                t_vals, props.r_specific_j_per_kg_k, props.cv_j_per_kg_k)
            net, gross = first_law(g_vals, loss)
            if not composition_change:
                return g_vals, net, gross
            if injection is not None:
                gross = gross - injected_energy(t_vals, g_vals)
            gross = change_factor(t_vals, x_vals, g_vals) * gross
            return g_vals, gross - loss, gross

        while iterations < max_property_iterations:
            iterations += 1
            if temperature_from_mass:
                t_arr = ideal_gas_temperature((1.0 - x_b) * r_u + x_b * r_b)
                dq_ht = wall_loss(t_arr)
            gamma_arr, dq_net, dq_gross = blended_rates(t_arr, x_b, dq_ht)
            x_b_new = _mass_fraction_burned(theta, dq_gross, w_start, w_end)
            change = float(np.max(np.abs(x_b_new - x_b)))
            x_b = x_b_new
            if change <= property_tolerance:
                converged = True
                break
        if not converged:
            raise PhysicalBoundsError(
                f"x_b-dependent gamma did not converge within {max_property_iterations} "
                f"iterations (last max|dx_b| = {change:.3e})."
            )
        if temperature_from_mass:
            t_arr = ideal_gas_temperature((1.0 - x_b) * r_u + x_b * r_b)
            dq_ht = wall_loss(t_arr)
        gamma_arr, dq_net, dq_gross = blended_rates(t_arr, x_b, dq_ht)
        if composition_change:
            composition_factor = change_factor(t_arr, x_b, gamma_arr)
        x_b_result = x_b

    net_anti = CubicSpline(theta, dq_net, bc_type="not-a-knot").antiderivative()
    gross_anti = CubicSpline(theta, dq_gross, bc_type="not-a-knot").antiderivative()
    cum_net = np.asarray(net_anti(theta) - net_anti(theta[0]), dtype=np.float64)
    cum_gross = np.asarray(gross_anti(theta) - gross_anti(theta[0]), dtype=np.float64)

    return HeatReleaseResult(
        crank_angle_deg=theta,
        gamma=gamma_arr,
        dp_dtheta_pa_per_deg=dp_dtheta,
        dv_dtheta_m3_per_deg=dv_dtheta,
        dq_net_j_per_deg=dq_net,
        dq_ht_j_per_deg=dq_ht,
        dq_gross_j_per_deg=dq_gross,
        cumulative_net_j=cum_net,
        cumulative_gross_j=cum_gross,
        mass_fraction_burned=x_b_result,
        property_iterations=iterations,
        composition_factor=composition_factor,
    )


def _mass_fraction_burned(
    theta: FloatArray, dq_gross: FloatArray, start_deg: float, end_deg: float
) -> FloatArray:
    """Normalized cumulative gross heat release, clipped to a monotone [0, 1] profile."""
    anti = CubicSpline(theta, dq_gross, bc_type="not-a-knot").antiderivative()
    lo = float(anti(start_deg))
    total = float(anti(end_deg)) - lo
    if total <= 0.0:
        raise PhysicalBoundsError(
            "Gross heat release over combustion_window_deg is <= 0 J; cannot define x_b."
        )
    q = (np.asarray(anti(np.clip(theta, start_deg, end_deg)), dtype=np.float64) - lo) / total
    return np.asarray(np.maximum.accumulate(np.clip(q, 0.0, 1.0)), dtype=np.float64)


def _solve_mfb_crossing(theta_w: FloatArray, mfb: FloatArray, target: float) -> float:
    spline = CubicSpline(theta_w, mfb - target, bc_type="not-a-knot")
    roots = spline.roots(extrapolate=False)
    if roots.size == 0:
        raise ValueError(f"MFB profile never crosses target fraction {target:.2f}.")
    slopes = np.asarray(spline.derivative(1)(roots), dtype=np.float64)
    rising = roots[slopes > 0.0]
    candidates = rising if rising.size > 0 else roots
    idx_approx = int(np.argmin(np.abs(mfb - target)))
    best = int(np.argmin(np.abs(candidates - theta_w[idx_approx])))
    return float(candidates[best])


def extract_burn_fractions(
    crank_angle_deg: FloatArray,
    dq_dtheta_j_per_deg: FloatArray,
    *,
    start_deg: float = -40.0,
    end_deg: float = 90.0,
) -> BurnFractionMetrics:
    """Extract sub-degree CA10, CA50, CA90, and burn duration via cubic splines.

    Integrates $dQ/d\\theta$ across ``[start_deg, end_deg]`` using exact cubic-spline
    antiderivatives and resolves continuous roots of $x_b(\\theta) - f = 0$ for
    $f \\in \\{0.10, 0.50, 0.90\\}$ (Heywood, 2018, Ch. 9).

    Parameters
    ----------
    crank_angle_deg : NDArray[np.float64]
        Crank angle $\\theta$ [deg].
    dq_dtheta_j_per_deg : NDArray[np.float64]
        Net or gross heat-release rate $dQ/d\\theta$ [$\\text{J/deg}$].
    start_deg : float, default=-40.0
        Start of combustion integration window [deg].
    end_deg : float, default=90.0
        End of combustion integration window [deg].

    Returns
    -------
    BurnFractionMetrics
        Sub-degree CA10, CA50, CA90, $\\Delta\\theta_{10\\text{--}90}$, and MFB curve.
    """
    theta = np.asarray(crank_angle_deg, dtype=np.float64)
    dq = np.asarray(dq_dtheta_j_per_deg, dtype=np.float64)
    if theta.ndim != 1 or theta.shape != dq.shape:
        raise ValueError("crank_angle_deg and dq_dtheta_j_per_deg must be 1D arrays of identical length.")
    if start_deg >= end_deg:
        raise ValueError("start_deg must be strictly less than end_deg.")

    mask = (theta >= start_deg) & (theta <= end_deg)
    theta_w = theta[mask]
    dq_w = dq[mask]
    if theta_w.size < 5:
        raise ValueError("Combustion window [start_deg, end_deg] contains fewer than 5 points.")

    anti = CubicSpline(theta_w, dq_w, bc_type="not-a-knot").antiderivative()
    q_cum = np.asarray(anti(theta_w) - anti(theta_w[0]), dtype=np.float64)
    total_q = float(q_cum[-1])
    if total_q <= 0.0:
        raise PhysicalBoundsError("Total integrated heat release over combustion window is <= 0 J.")

    mfb = q_cum / total_q
    ca10 = _solve_mfb_crossing(theta_w, mfb, 0.10)
    ca50 = _solve_mfb_crossing(theta_w, mfb, 0.50)
    ca90 = _solve_mfb_crossing(theta_w, mfb, 0.90)
    if not (ca10 < ca50 < ca90):
        raise PhysicalBoundsError(
            f"Non-monotonic burn-fraction crossings detected: CA10={ca10:.3f}, "
            f"CA50={ca50:.3f}, CA90={ca90:.3f} deg."
        )

    return BurnFractionMetrics(
        ca10_deg=ca10,
        ca50_deg=ca50,
        ca90_deg=ca90,
        burn_duration_10_90_deg=ca90 - ca10,
        total_heat_j=total_q,
        crank_angle_deg=theta_w,
        mfb=mfb,
    )


def compute_imep(
    crank_angle_deg: FloatArray,
    pressure_pa: FloatArray,
    volume_m3: FloatArray,
    *,
    displaced_volume_m3: float | None = None,
    dv_dtheta_m3_per_deg: FloatArray | None = None,
    gross_window_deg: tuple[float, float] = (-180.0, 180.0),
) -> IMEPResult:
    """Compute Gross & Net Indicated Mean Effective Pressure (Heywood, 2018, Eq. 2.14).

    $$\\text{IMEP} = \\frac{1}{V_d} \\int_{\\theta_1}^{\\theta_2} P(\\theta) \\frac{dV}{d\\theta}\\,d\\theta$$
    """
    theta = np.asarray(crank_angle_deg, dtype=np.float64)
    p_pa = np.asarray(pressure_pa, dtype=np.float64)
    v_m3 = np.asarray(volume_m3, dtype=np.float64)
    if theta.ndim != 1 or not (theta.shape == p_pa.shape == v_m3.shape):
        raise ValueError("crank_angle_deg, pressure_pa, and volume_m3 must be 1D arrays of identical length.")

    v_d = (
        displaced_volume_m3
        if displaced_volume_m3 is not None
        else float(np.max(v_m3) - np.min(v_m3))
    )
    if v_d <= 0.0:
        raise PhysicalBoundsError("Displaced volume V_d must be > 0 m^3.")

    dv_dtheta = (
        np.asarray(dv_dtheta_m3_per_deg, dtype=np.float64)
        if dv_dtheta_m3_per_deg is not None
        else compute_derivative(theta, v_m3)
    )
    integrand_spline = CubicSpline(theta, p_pa * dv_dtheta, bc_type="not-a-knot")

    work_net_j = float(integrand_spline.integrate(float(theta[0]), float(theta[-1])))
    g_start = max(float(theta[0]), gross_window_deg[0])
    g_end = min(float(theta[-1]), gross_window_deg[1])
    work_gross_j = (
        float(integrand_spline.integrate(g_start, g_end)) if g_end > g_start else work_net_j
    )

    imep_gross = work_gross_j / v_d
    imep_net = work_net_j / v_d
    return IMEPResult(
        imep_gross_pa=imep_gross,
        imep_net_pa=imep_net,
        pmep_pa=imep_gross - imep_net,
        indicated_work_gross_j=work_gross_j,
        indicated_work_net_j=work_net_j,
    )


GRID_TOLERANCE: Final[float] = 0.01
"""Largest distance of a sample from an even crank-angle grid, as a fraction of the step (rounded angles pass)."""


def sampling_frequency(crank_angle_deg: FloatArray, rpm: float) -> float:
    """Sampling frequency [Hz] of an evenly spaced crank-angle trace at constant engine speed.

    Raises
    ------
    ValueError
        Uneven grid. A band-pass filter needs even steps, and interpolating would change the oscillation.
    """
    if not (math.isfinite(rpm) and rpm > 0.0):
        raise PhysicalBoundsError("Engine speed rpm must be > 0.")
    theta = np.asarray(crank_angle_deg, dtype=np.float64)
    if theta.ndim != 1 or theta.size < 5 or not theta[-1] > theta[0]:
        raise ValueError("crank_angle_deg must be increasing with at least 5 samples.")
    step = float(theta[-1] - theta[0]) / (theta.size - 1)
    if float(np.max(np.abs(theta - np.linspace(theta[0], theta[-1], theta.size)))) > GRID_TOLERANCE * step:
        raise ValueError("The crank-angle grid is uneven; the band-pass filter for knock needs equal steps.")
    return 6.0 * rpm / step


def knock_oscillation(pressure_pa: FloatArray, sampling_hz: float, band_hz: tuple[float, float]) -> FloatArray:
    """Pressure oscillation [Pa] within ``band_hz``: zero-phase Butterworth filter, 4th order in each direction.

    Raises
    ------
    ValueError
        Band that is not below half the sampling frequency. The limits are never changed.
    """
    low, high = band_hz
    if not (math.isfinite(high) and 0.0 < low < high):
        raise ValueError(f"The knock band needs 0 < low < high, got {low:g} to {high:g} Hz.")
    if high >= 0.5 * sampling_hz:
        raise ValueError(
            f"The knock band ends at {high * 1e-3:.4g} kHz, but a trace sampled at {sampling_hz * 1e-3:.4g} kHz holds no "
            f"frequencies above {sampling_hz * 0.5e-3:.4g} kHz. Record in finer crank-angle steps or choose a lower limit.")
    return butterworth_zero_phase(pressure_pa, fs=sampling_hz, cutoff=(low, high), btype="bandpass")


def ringing_intensity(amplitude_pa: FloatArray, peak_pressure_pa: FloatArray, gamma: float,
                      speed_of_sound_m_s: float) -> FloatArray:
    """Eng's (2002) ringing intensity [W/m²] $\\Delta P^2 c / (2 \\gamma P_{\\max})$ of pressure waves of an amplitude [Pa]."""
    return np.asarray(np.square(amplitude_pa) * speed_of_sound_m_s / (2.0 * gamma * np.asarray(peak_pressure_pa)),
                      dtype=np.float64)


def compute_knock_metrics(
    crank_angle_deg: FloatArray,
    pressure_pa: FloatArray,
    temperature_k: FloatArray,
    rpm: float,
    *,
    mixture: NASAGasMixture,
    band_hz: tuple[float, float] | None = None,
    use_prr_correlation: bool = False,
    beta_s: float = 5.0e-5,
) -> KnockMetrics:
    """Compute MAPO [Pa] and Eng (2002) Ringing Intensity $RI$ [$\\text{W/m}^2$] of one cycle.

    Implements Eng (2002, SAE Paper 2002-01-2859, Eq. 5 & Eq. 7):

    $$RI = \\frac{\\Delta P_{\\max}^2}{2 \\gamma_{\\max} P_{\\max}} \\sqrt{\\gamma_{\\max} R_{\\text{spec}} T_{\\max}}$$

    $\\Delta P_{\\max}$ is the MAPO of the zero-phase band-pass filtered pressure, or, with
    ``use_prr_correlation=True``, Eng's estimate $\\beta (dP/dt)_{\\max}$ ($\\beta = 0.05\\,\\text{ms}$).
    The function never replaces one by the other. :func:`combusta.knock.analyze_knock` evaluates many cycles.

    Parameters
    ----------
    crank_angle_deg, pressure_pa, temperature_k : NDArray[np.float64]
        Trace of one cycle [deg], [Pa], [K].
    rpm : float
        Engine speed [rev/min].
    mixture : NASAGasMixture
        Burned gas of the case, for example from :func:`combusta.thermo.fuels.make_product_mixture`.
    band_hz : tuple[float, float] | None
        Limits of the band [Hz]; needed without ``use_prr_correlation``, not used with it. They depend on
        the bore and the gas temperature (:func:`combusta.knock.derive_knock_band`).
    use_prr_correlation : bool, default=False
        Estimate the amplitude from the pressure-rise rate instead of measuring it.
    beta_s : float, default=5e-5
        $\\beta$ [s] of that estimate.

    Raises
    ------
    ValueError
        No band, a band that the sampling does not resolve, or an uneven crank-angle grid.

    Notes
    -----
    MAPO needs a *local* pressure signal (a transducer or a CFD monitor point).
    A spatially averaged CFD cylinder pressure, such as the one in ANSYS Forte
    ``thermo.csv``, averages out the acoustic modes, so its MAPO and bandpass-based
    ringing intensity are not meaningful.
    """
    if use_prr_correlation == (band_hz is not None):
        raise ValueError("Give band_hz for the measured oscillation or use_prr_correlation=True for the estimate, not both.")
    if rpm <= 0.0:
        raise PhysicalBoundsError("Engine speed rpm must be > 0.")
    if beta_s < 0.0:
        raise PhysicalBoundsError("Correlation constant beta_s must be >= 0 s.")

    theta = np.asarray(crank_angle_deg, dtype=np.float64)
    p_pa = np.asarray(pressure_pa, dtype=np.float64)
    t_k = np.asarray(temperature_k, dtype=np.float64)
    if theta.ndim != 1 or not (theta.shape == p_pa.shape == t_k.shape):
        raise ValueError("crank_angle_deg, pressure_pa, and temperature_k must match in shape.")
    if not (np.all(p_pa > 0.0) and np.all(t_k > 0.0)):
        raise PhysicalBoundsError("pressure_pa and temperature_k must be strictly positive.")

    dp_dtheta = compute_derivative(theta, p_pa)
    max_dp_dtheta = float(np.max(dp_dtheta))

    knock_trace: FloatArray | None = None
    if band_hz is not None:
        knock_trace = knock_oscillation(p_pa, sampling_frequency(theta, rpm), band_hz)
        mapo_pa = float(np.max(np.abs(knock_trace)))
    else:
        mapo_pa = beta_s * max(6.0 * rpm * max_dp_dtheta, 0.0)

    p_max = float(np.max(p_pa))
    t_max = float(np.max(t_k))
    gamma_max = float(mixture.gamma(np.array([t_max], dtype=np.float64))[0])
    speed_of_sound = float(np.sqrt(gamma_max * mixture.specific_gas_constant * t_max))
    ri_w_m2 = float(ringing_intensity(np.array(mapo_pa), np.array(p_max), gamma_max, speed_of_sound))

    return KnockMetrics(
        mapo_pa=mapo_pa,
        ringing_intensity_w_m2=ri_w_m2,
        max_dp_dtheta_pa_per_deg=max_dp_dtheta,
        knock_pressure_pa=knock_trace,
        method="pressure_rise_correlation" if knock_trace is None else "bandpass",
    )
