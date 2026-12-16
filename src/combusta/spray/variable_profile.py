"""Steady fuel-jet mixing and penetration with a variable radial profile.

Implements the analytical steady-injection solutions of the variable-profile jet model
of Musculus and Kattke as given by Pickett et al. (2011, SAE 2011-01-0686, Eqs. 1-3,
11, 12 and Appendix A, Eqs. A4-A8). Fuel liquid-volume fraction and velocity share the
radial profile

$$\\frac{\\bar\\chi_f}{\\bar\\chi_{f,c}} = \\frac{\\bar u}{\\bar u_c} = (1 - \\xi^\\alpha)^2,
  \\qquad \\xi = r / R, \\qquad R = \\tan(\\theta/2)\\,x',$$

with full spreading angle $\\theta$ (the outer jet edge, where the fuel vanishes) and
$x' = x + x_0$ measured from the virtual origin, $x_0 = \\sqrt{C_a}\\,d_0 / (2\\tan(\\theta/2))$,
at which the cone area equals the effective nozzle area $A_0 = C_a \\pi d_0^2/4$
(Pickett et al., 2011, Appendix B). Mass and momentum conservation give the
cross-section-averaged fuel liquid-volume fraction (Eq. A6)

$$\\bar{\\bar\\chi}_f = \\frac{2\\rho_a/\\rho_f}{-(1 - \\rho_a/\\rho_f)
  + \\sqrt{(1 - \\rho_a/\\rho_f)^2 + 16\\beta\\,\\dfrac{\\rho_a}{\\rho_f}
    \\dfrac{(\\tan(\\theta/2)\\,x')^2}{C_a d_0^2}}},
  \\qquad \\beta = \\frac{6(\\alpha+1)(\\alpha+2)}{(3\\alpha+2)(2\\alpha+1)}.$$

The model has no droplet slip and no temperature input: mixing depends on the ambient
density only. It holds for a steady injection rate, downstream of the short transition
region near the nozzle (a few millimetres) in which the profile develops; the
fully developed profile has $\\alpha = 1.5$, $\\beta = 105/52$ (Pickett et al., 2011).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from combusta.exceptions import PhysicalBoundsError

FloatArray = NDArray[np.float64]

FULLY_DEVELOPED_ALPHA: float = 1.5
"""Radial profile exponent of a fully developed jet (Pickett et al., 2011)."""


def profile_momentum_factor(alpha: float) -> float:
    """Profile factor $\\beta(\\alpha) = 6(\\alpha+1)(\\alpha+2)/((3\\alpha+2)(2\\alpha+1))$ (Eq. 11).

    $\\beta = \\langle f^2 \\rangle / \\langle f \\rangle^2$ for the profile
    $f = (1 - \\xi^\\alpha)^2$ averaged over the jet cross-section; $\\beta \\to 1$ for a
    uniform profile ($\\alpha \\to \\infty$) and $\\beta = 105/52$ for $\\alpha = 1.5$.
    """
    if not (alpha > 0.0 and math.isfinite(alpha)):
        raise PhysicalBoundsError("Profile exponent alpha must be finite and > 0.")
    return 6.0 * (alpha + 1.0) * (alpha + 2.0) / ((3.0 * alpha + 2.0) * (2.0 * alpha + 1.0))


@dataclass(frozen=True, slots=True)
class SteadyJetMixing:
    """Local mixing state of a steady variable-profile fuel jet.

    Attributes
    ----------
    axial_distance_m, radial_distance_m : NDArray[np.float64]
        Distance from the orifice exit $x$ and from the jet axis $r$ [m] (broadcast).
    jet_radius_m : NDArray[np.float64]
        Jet outer radius $R = \\tan(\\theta/2)(x + x_0)$ [m].
    mean_volume_fraction : NDArray[np.float64]
        Cross-section-averaged fuel liquid-volume fraction $\\bar{\\bar\\chi}_f$ [-] (Eq. A6).
    centerline_volume_fraction : NDArray[np.float64]
        Centreline value $\\bar\\chi_{f,c} = \\bar{\\bar\\chi}_f (\\alpha+1)(\\alpha+2)/\\alpha^2$ [-] (Eq. A8).
    volume_fraction : NDArray[np.float64]
        Local fuel liquid-volume fraction $\\bar\\chi_f$ [-] (Eq. 1); 0 outside the jet.
    fuel_ambient_ratio : NDArray[np.float64]
        Local fuel-ambient mass ratio $F/A = \\rho_f\\bar\\chi_f / (\\rho_a(1 - \\bar\\chi_f))$ [-] (Eq. 2).
    mixture_fraction : NDArray[np.float64]
        Local mixture fraction $Z = (F/A)/(F/A + 1)$ [-] (Eq. 3).
    virtual_origin_m : float
        Distance $x_0$ of the virtual origin upstream of the orifice exit [m].
    beta : float
        Profile factor $\\beta$ [-].
    """

    axial_distance_m: FloatArray
    radial_distance_m: FloatArray
    jet_radius_m: FloatArray
    mean_volume_fraction: FloatArray
    centerline_volume_fraction: FloatArray
    volume_fraction: FloatArray
    fuel_ambient_ratio: FloatArray
    mixture_fraction: FloatArray
    virtual_origin_m: float
    beta: float

    def equivalence_ratio(self, stoichiometric_fuel_air_ratio: float) -> FloatArray:
        """Local equivalence ratio $\\phi = (F/A)/(F/A)_{st}$ for an inert jet in air."""
        if stoichiometric_fuel_air_ratio <= 0.0:
            raise PhysicalBoundsError("stoichiometric_fuel_air_ratio must be > 0.")
        return np.asarray(self.fuel_ambient_ratio / stoichiometric_fuel_air_ratio, dtype=np.float64)


def _check_jet_inputs(nozzle_diameter_m: float, ca: float, rho_fuel: float, rho_ambient: float,
                      spreading_angle_deg: float) -> None:
    if not (nozzle_diameter_m > 0.0 and math.isfinite(nozzle_diameter_m)):
        raise PhysicalBoundsError("nozzle_diameter_m must be finite and > 0.")
    if not (0.0 < ca <= 1.0):
        raise PhysicalBoundsError("Area-contraction coefficient ca must be in (0, 1].")
    if not (0.0 < spreading_angle_deg < 180.0):
        raise PhysicalBoundsError("spreading_angle_deg must satisfy 0 < angle < 180 deg.")
    if not (rho_fuel > rho_ambient > 0.0):
        raise PhysicalBoundsError("Densities must satisfy rho_fuel > rho_ambient > 0.")


def steady_jet_mixing(
    axial_distance_m: ArrayLike,
    radial_distance_m: ArrayLike = 0.0,
    *,
    nozzle_diameter_m: float,
    rho_fuel_kg_m3: float,
    rho_ambient_kg_m3: float,
    spreading_angle_deg: float,
    ca: float = 1.0,
    alpha: float = FULLY_DEVELOPED_ALPHA,
) -> SteadyJetMixing:
    """Local fuel volume fraction and mixture fraction of a steady fuel jet.

    Pickett et al. (2011, SAE 2011-01-0686), Eqs. 1-3, 11, A6, A8; see the module notes.

    Parameters
    ----------
    axial_distance_m : ArrayLike
        Distance from the orifice exit along the jet axis $x \\ge 0$ [m].
    radial_distance_m : ArrayLike, default=0
        Distance from the jet axis $r \\ge 0$ [m]; broadcast against ``axial_distance_m``.
    nozzle_diameter_m : float
        Nominal orifice diameter $d_0$ [m].
    rho_fuel_kg_m3, rho_ambient_kg_m3 : float
        Liquid fuel density $\\rho_f$ and ambient gas density $\\rho_a$ [kg/m^3].
    spreading_angle_deg : float
        Full spreading angle $\\theta$ of the outer jet edge [deg]. Schlieren angles
        depend on the optical setup; Pickett et al. (2011) recommend choosing the
        angle that reproduces the measured vapour penetration
        (:func:`variable_profile_penetration`).
    ca : float, default=1
        Orifice area-contraction coefficient $C_a$ [-].
    alpha : float, default=1.5
        Radial profile exponent $\\alpha$ (1.5: fully developed jet).

    Returns
    -------
    SteadyJetMixing
    """
    _check_jet_inputs(nozzle_diameter_m, ca, rho_fuel_kg_m3, rho_ambient_kg_m3, spreading_angle_deg)
    x, r = np.broadcast_arrays(np.asarray(axial_distance_m, dtype=np.float64),
                               np.asarray(radial_distance_m, dtype=np.float64))
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(r))) or np.any(x < 0.0) or np.any(r < 0.0):
        raise PhysicalBoundsError("Axial and radial distances must be finite and >= 0.")
    beta = profile_momentum_factor(alpha)
    tan_half = math.tan(math.radians(0.5 * spreading_angle_deg))
    x0 = math.sqrt(ca) * nozzle_diameter_m / (2.0 * tan_half)
    x_prime = x + x0
    radius = tan_half * x_prime
    density_ratio = rho_ambient_kg_m3 / rho_fuel_kg_m3
    c1 = 1.0 - density_ratio
    root = np.sqrt(c1**2 + 16.0 * beta * density_ratio * (tan_half * x_prime) ** 2
                   / (ca * nozzle_diameter_m**2))
    chi_mean = 2.0 * density_ratio / (root - c1)
    chi_c = chi_mean * (alpha + 1.0) * (alpha + 2.0) / alpha**2
    xi = r / radius
    shape = np.where(xi < 1.0, (1.0 - np.minimum(xi, 1.0) ** alpha) ** 2, 0.0)
    chi = np.minimum(chi_c * shape, 1.0)
    # Eqs. 2-3 combined, Z = rho_f chi / (rho_f chi + rho_a (1 - chi)), finite at chi = 1.
    z = chi / (chi + density_ratio * (1.0 - chi))
    with np.errstate(divide="ignore"):
        fa = np.where(chi < 1.0, chi / np.maximum(1.0 - chi, 1e-300) / density_ratio, np.inf)
    return SteadyJetMixing(
        axial_distance_m=np.asarray(x, dtype=np.float64),
        radial_distance_m=np.asarray(r, dtype=np.float64),
        jet_radius_m=np.asarray(radius, dtype=np.float64),
        mean_volume_fraction=np.asarray(chi_mean, dtype=np.float64),
        centerline_volume_fraction=np.asarray(chi_c, dtype=np.float64),
        volume_fraction=np.asarray(chi, dtype=np.float64),
        fuel_ambient_ratio=np.asarray(fa, dtype=np.float64),
        mixture_fraction=np.asarray(z, dtype=np.float64),
        virtual_origin_m=x0,
        beta=beta,
    )


@dataclass(frozen=True, slots=True)
class VariableProfilePenetration:
    """Vapour-jet penetration of the constant-$\\beta$ variable-profile model.

    Attributes
    ----------
    time_s, penetration_m : NDArray[np.float64]
        Time after start of injection $t$ [s] and penetration $S$ [m].
    t_tilde, s_tilde : NDArray[np.float64]
        $\\tilde t = t/t^+$ and $\\tilde S = S/x^+$ [-].
    x_plus_m, t_plus_s : float
        Length and time scales $x^+$ [m] and $t^+$ [s] (Eqs. 5 and 9 with $a = m = 1$).
    u0_m_s : float
        Cross-section-averaged velocity at the orifice exit $\\bar{\\bar u}_0$ [m/s].
    beta : float
        Profile factor $\\beta$ [-].
    """

    time_s: FloatArray
    penetration_m: FloatArray
    t_tilde: FloatArray
    s_tilde: FloatArray
    x_plus_m: float
    t_plus_s: float
    u0_m_s: float
    beta: float


def variable_profile_time(s_tilde: ArrayLike, beta: float) -> FloatArray:
    """Dimensionless time $\\tilde t(\\tilde S)$ of Pickett et al. (2011), Eq. 12.

    $$\\tilde t = \\frac{\\tilde S}{2\\beta} + \\frac{\\tilde S}{4\\beta}\\sqrt{1 + 16\\beta\\tilde S^2}
      + \\frac{1}{16\\beta^{3/2}} \\ln\\left(4\\sqrt\\beta\\,\\tilde S + \\sqrt{1 + 16\\beta\\tilde S^2}\\right)$$

    For $\\beta = 1$ this is the uniform-profile result of Naber and Siebers (1996).
    """
    s = np.asarray(s_tilde, dtype=np.float64)
    root = np.sqrt(1.0 + 16.0 * beta * s**2)
    return np.asarray(
        s / (2.0 * beta) + s * root / (4.0 * beta) + np.arcsinh(4.0 * math.sqrt(beta) * s) / (16.0 * beta**1.5),
        dtype=np.float64,
    )


def variable_profile_penetration(
    time_s: ArrayLike,
    *,
    delta_p_pa: float,
    nozzle_diameter_m: float,
    rho_fuel_kg_m3: float,
    rho_ambient_kg_m3: float,
    spreading_angle_deg: float,
    ca: float = 1.0,
    cv: float = 1.0,
    alpha: float = FULLY_DEVELOPED_ALPHA,
) -> VariableProfilePenetration:
    """Steady-injection jet penetration of the variable-profile model (constant $\\beta$).

    Pickett et al. (2011, SAE 2011-01-0686), Eq. 12, with the scales of Eqs. 5 and 9 for
    $a = m = 1$ (no empirical reduction of the spreading angle; the liquid area is kept):

    $$x^+ = \\tilde\\rho^{1/2}\\,\\frac{\\tilde\\rho - 1}{\\tilde\\rho}\\,\\frac{\\sqrt{C_a}\\,d_0}{\\tan(\\theta/2)},
      \\qquad t^+ = \\frac{\\tilde\\rho - 1}{\\tilde\\rho}\\,\\frac{x^+}{\\bar{\\bar u}_0},
      \\qquad \\tilde\\rho = \\rho_f/\\rho_a,$$

    with $\\bar{\\bar u}_0 = C_v\\sqrt{2\\Delta p/\\rho_f}$. Eq. 12 integrates the penetration
    rate from the virtual origin with a constant $\\beta$; Pickett et al. (2011, Fig. 2)
    report less than 0.5 mm difference from the exact variable-$\\beta$ solution over the
    first 30 mm at their conditions. $\\tilde S(\\tilde t)$ is found by Newton iteration.

    Parameters
    ----------
    time_s : ArrayLike
        Time after start of injection [s] (>= 0).
    delta_p_pa : float
        Pressure drop across the orifice [Pa].
    nozzle_diameter_m, rho_fuel_kg_m3, rho_ambient_kg_m3, spreading_angle_deg, ca, alpha
        As in :func:`steady_jet_mixing`.
    cv : float, default=1
        Orifice velocity coefficient $C_v = C_d / C_a$ [-].

    Returns
    -------
    VariableProfilePenetration
    """
    _check_jet_inputs(nozzle_diameter_m, ca, rho_fuel_kg_m3, rho_ambient_kg_m3, spreading_angle_deg)
    if not (delta_p_pa > 0.0) or not (0.0 < cv <= 1.0):
        raise PhysicalBoundsError("delta_p_pa must be > 0 and cv in (0, 1].")
    t = np.asarray(time_s, dtype=np.float64)
    if not np.all(np.isfinite(t)) or np.any(t < 0.0):
        raise PhysicalBoundsError("time_s must be finite and >= 0.")
    beta = profile_momentum_factor(alpha)
    rho_t = rho_fuel_kg_m3 / rho_ambient_kg_m3
    c1 = (rho_t - 1.0) / rho_t
    tan_half = math.tan(math.radians(0.5 * spreading_angle_deg))
    x_plus = math.sqrt(rho_t) * c1 * math.sqrt(ca) * nozzle_diameter_m / tan_half
    u0 = cv * math.sqrt(2.0 * delta_p_pa / rho_fuel_kg_m3)
    t_plus = c1 * x_plus / u0
    t_tilde = t / t_plus

    # Start from the asymptotes (t ~ S/beta near the origin, t ~ S^2/sqrt(beta) far away)
    # and refine by Newton steps; dt/dS = (1 + sqrt(1 + 16 beta S^2)) / (2 beta) > 0.
    s = np.minimum(beta * t_tilde, np.sqrt(np.sqrt(beta) * t_tilde))
    for _ in range(50):
        root = np.sqrt(1.0 + 16.0 * beta * s**2)
        step = (variable_profile_time(s, beta) - t_tilde) / ((1.0 + root) / (2.0 * beta))
        s = np.maximum(s - step, 0.0)
        if np.all(np.abs(step) <= 1.0e-14 * np.maximum(s, 1.0)):
            break
    return VariableProfilePenetration(
        time_s=t,
        penetration_m=np.asarray(x_plus * s, dtype=np.float64),
        t_tilde=np.asarray(t_tilde, dtype=np.float64),
        s_tilde=np.asarray(s, dtype=np.float64),
        x_plus_m=x_plus,
        t_plus_s=t_plus,
        u0_m_s=u0,
        beta=beta,
    )
