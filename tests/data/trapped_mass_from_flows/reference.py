"""Reference cycles and sensitivities for a trapped mass from the flows, without any code of Combusta.

Gas properties come from Cantera (GRI-Mech 3.0 data), which Combusta neither uses nor depends on. A
cycle is integrated with the internal energy as the state; the wall loses 1.3 times the heat of the
Hohenberg correlation. The same first law is then solved for the heat release of the recorded pressure
with wrong inputs: fuel mass 1 % and lambda 3 % too high and too low, with a trapped mass that
follows them or keeps its value.

Run ``python reference.py`` (Cantera 3.2) to write ``cycles.csv`` and ``expected.csv`` again.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cantera as ct  # pyrefly: ignore[missing-import]
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

FOLDER = Path(__file__).parent
GAS = ct.Solution("gri30.yaml")
SPECIES = ("H2", "O2", "N2", "H2O", "CO2", "AR", "CH4")
INDEX = [GAS.species_index(s) for s in SPECIES]
MOLAR_MASS = GAS.molecular_weights[INDEX] * 1e-3  # kg/mol
R = ct.gas_constant * 1e-3  # J/(mol K)
AIR = {"N2": 0.78084, "O2": 0.20946, "AR": 0.00934}
AIR_MASS = sum(x * MOLAR_MASS[SPECIES.index(s)] for s, x in AIR.items())
FUELS = {"H2": (0.5, 0.0, 1.0), "CH4": (2.0, 1.0, 2.0)}  # mol O2, CO2, and H2O per mol of fuel

BORE, STROKE, ROD, RATIO, RPM = 0.086, 0.086, 0.145, 12.0, 1500.0
WALL_K, WALL_FACTOR = 430.0, 1.3
START_P, START_T = 1.2e5, 340.0
BURN_START, BURN_DURATION = -10.0, 45.0
WINDOW = (-40.0, 90.0)
THETA = np.arange(-150.0, 140.01, 0.5)

POINTS = {"hydrogen": ("H2", 2.0, 0.0, 0.0), "methane": ("CH4", 1.4, 0.10, 0.01)}  # fuel, lambda, residual gas, humidity


@dataclass(frozen=True)
class Cycle:
    """Pressure [Pa], fuel and trapped mass [kg], and chemical energy [J]."""

    pressure: np.ndarray
    fuel_mass: float
    trapped_mass: float
    energy: float


def enthalpy(t: float) -> np.ndarray:
    """Molar enthalpies with the energy of formation [J/mol]."""
    GAS.TP = t, 1e5
    return GAS.standard_enthalpies_RT[INDEX] * R * t


def cylinder(theta: Any) -> tuple[Any, Any, Any]:
    """Volume, its derivative per degree, and the wall area."""
    x, crank = np.radians(theta), STROKE / 2.0
    rod = np.sqrt(ROD**2 - (crank * np.sin(x)) ** 2)
    area = np.pi * BORE**2 / 4.0
    clearance = STROKE / (RATIO - 1.0)
    depth = clearance + crank + ROD - crank * np.cos(x) - rod
    slope = crank * np.sin(x) * (1.0 + crank * np.cos(x) / rod) * np.pi / 180.0
    return area * depth, area * slope, 2.0 * area + np.pi * BORE * depth


def charge(fuel: str, lam: float, residual: float, humidity: float) -> tuple[np.ndarray, np.ndarray]:
    """Moles per mole of fuel before and after the combustion."""
    oxygen, carbon_dioxide, water = FUELS[fuel]
    air = lam * oxygen / AIR["O2"]
    fresh = np.array([AIR.get(s, 0.0) * air for s in SPECIES])
    fresh[SPECIES.index("H2O")] += air * humidity * AIR_MASS / MOLAR_MASS[SPECIES.index("H2O")]
    burned = fresh.copy()
    burned[SPECIES.index("O2")] -= oxygen
    burned[SPECIES.index("CO2")] += carbon_dioxide
    burned[SPECIES.index("H2O")] += water
    fresh[SPECIES.index(fuel)] += 1.0
    kept = residual / (1.0 - residual)
    return fresh + kept * burned, (1.0 + kept) * burned


def mass_from_flows(fuel: str, fuel_mass: float, lam: float, residual: float, humidity: float) -> float:
    """Fuel, humid air, and residual gas [kg]."""
    air = lam * FUELS[fuel][0] / AIR["O2"] * AIR_MASS / MOLAR_MASS[SPECIES.index(fuel)]
    return fuel_mass * (1.0 + air * (1.0 + humidity)) / (1.0 - residual)


def wall_loss(p: Any, v: Any, t: Any, area: Any, factor: float) -> Any:
    """Hohenberg (1979), SAE 790825 [J/deg]."""
    speed = 2.0 * STROKE * RPM / 60.0
    return factor * 130.0 * v**-0.06 * (p * 1e-5) ** 0.8 * t**-0.4 * (speed + 1.4) ** 0.8 * area * (t - WALL_K) / (6.0 * RPM)


def cycle(fuel: str, lam: float, residual: float, humidity: float) -> Cycle:
    """A cycle with complete combustion."""
    before, after = charge(fuel, lam, residual, humidity)
    fuel_moles = START_P * float(cylinder(THETA[0])[0]) / (R * START_T) / before.sum()

    def moles(theta: float) -> np.ndarray:
        z = max(theta - BURN_START, 0.0) / BURN_DURATION
        x = 1.0 - np.exp(-6.908 * z**3)
        return fuel_moles * ((1.0 - x) * before + x * after)

    def temperature(energy: float, n: np.ndarray, guess: float) -> float:
        t = guess
        for _ in range(60):
            h = enthalpy(t)
            step = float((energy - n @ (h - R * t)) / (n @ (GAS.standard_cp_R[INDEX] - 1.0) * R))
            t += step
            if abs(step) < 1e-9:
                break
        return t

    def rate(theta: float, state: np.ndarray) -> list[float]:
        n = moles(theta)
        t = temperature(state[0], n, 1000.0)
        v, dv, area = cylinder(theta)
        p = n.sum() * R * t / v
        return [float(-p * dv - wall_loss(p, v, t, area, WALL_FACTOR))]

    state, energies = [float(moles(THETA[0]) @ (enthalpy(START_T) - R * START_T))], []
    for a, b in ((THETA[0], BURN_START), (BURN_START, THETA[-1])):
        angles = THETA[(THETA >= a) & (THETA <= b)]
        solution = solve_ivp(rate, (a, b), state, t_eval=angles, rtol=1e-9, atol=1e-9, max_step=1.0)
        energies.append(solution.y[0])
        state = [float(solution.y[0, -1])]
    energy = np.concatenate([energies[0][:-1], energies[1]])
    n = np.array([moles(x) for x in THETA])
    t = np.array([temperature(e, m, 1000.0) for e, m in zip(energy, n)])
    fuel_mass = fuel_moles * MOLAR_MASS[SPECIES.index(fuel)]
    return Cycle(n.sum(axis=1) * R * t / cylinder(THETA)[0], fuel_mass, fuel_moles * float(before @ MOLAR_MASS),
                 fuel_moles * float(enthalpy(298.15) @ (before - after)))


def released(pressure: np.ndarray, before: np.ndarray, after: np.ndarray, mass: float, factor: float) -> tuple[float, float]:
    """Heat release in the window and wall loss of the closed cycle [J], first law with sensible energies above 298.15 K.

    The charge turns from unburned to burned gas in proportion to the heat release.
    """
    v, dv, area = cylinder(THETA)
    fuel_moles = mass / float(before @ MOLAR_MASS)
    work = CubicSpline(THETA, pressure * dv).antiderivative()(THETA)
    first, last = (int(np.searchsorted(THETA, x)) for x in WINDOW)
    reference = enthalpy(298.15)
    burned = np.zeros(THETA.size)
    while True:
        n = fuel_moles * (np.outer(1.0 - burned, before) + np.outer(burned, after))
        t = pressure * v / (n.sum(axis=1) * R)
        loss = CubicSpline(THETA, wall_loss(pressure, v, t, area, factor)).antiderivative()(THETA)
        sensible = np.array([m @ (enthalpy(x) - reference - R * x) for m, x in zip(n, t)])
        heat = sensible + work + loss
        heat -= heat[first]
        new = np.clip(heat / heat[last], 0.0, 1.0)
        new[:first], new[last:] = 0.0, 1.0
        if np.max(np.abs(new - burned)) < 1e-10:
            return float(heat[last]), float(loss[-1])
        burned = new


def expected(name: str) -> tuple[dict[str, float | str], np.ndarray]:
    """Stated values of a cycle and the effects of the errors, and its pressure."""
    fuel, lam, residual, humidity = POINTS[name]
    result = cycle(fuel, lam, residual, humidity)
    pressure, mass, energy, fuel_mass = result.pressure, result.trapped_mass, result.energy, result.fuel_mass
    before, after = charge(fuel, lam, residual, humidity)
    assert abs(mass_from_flows(fuel, fuel_mass, lam, residual, humidity) / mass - 1.0) < 1e-9
    heat, loss = released(pressure, before, after, mass, WALL_FACTOR)
    assert abs(heat / energy - 1.0) < 1e-5

    def factor(error: float, follows: bool) -> float:
        used = mass * (1.0 + error) if follows else mass
        return float(brentq(lambda c: released(pressure, before, after, used, c)[0] - energy * (1.0 + error), 0.8, 1.9, xtol=1e-7))

    def of_lambda(follows: bool) -> tuple[float, float]:
        values = []
        for error in (0.03, -0.03):
            wrong = lam * (1.0 + error)
            used = mass_from_flows(fuel, fuel_mass, wrong, residual, humidity) if follows else mass
            values.append(released(pressure, *charge(fuel, wrong, residual, humidity), used, WALL_FACTOR))
        (a, b), (c, d) = values
        return (a - c) / (2.0 * heat), (b - d) / (2.0 * loss)

    def half(follows: bool) -> float:
        return (factor(0.01, follows) - factor(-0.01, follows)) / 2.0

    row: dict[str, float | str] = {
        "cycle": name, "lambda_air": lam, "residual_mass_fraction": residual, "humidity": humidity, "fuel_mass_kg": fuel_mass, "trapped_mass_kg": mass,
        "factor_per_1pct_fuel": half(True), "factor_per_1pct_fuel_mass_kept": half(False)}
    for suffix, follows in (("", True), ("_mass_kept", False)):
        row[f"q_gross_per_3pct_lambda{suffix}"], row[f"wall_loss_per_3pct_lambda{suffix}"] = of_lambda(follows)
    return row, pressure


if __name__ == "__main__":
    rows, pressures = zip(*(expected(name) for name in POINTS))
    with (FOLDER / "expected.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: v if isinstance(v, str) else f"{v:.6g}" for k, v in row.items()} for row in rows)
    np.savetxt(FOLDER / "cycles.csv", np.column_stack([THETA, *pressures]), delimiter=",", comments="", fmt=["%.1f"] + ["%.2f"] * len(rows),
               header="crank_angle [deg]," + ",".join(f"{name} [Pa]" for name in POINTS))
