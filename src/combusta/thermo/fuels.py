"""Fuel-agnostic fuel definitions, stoichiometry, and reactant/product gas mixtures.

Any fuel of the form $\\text{C}_x\\text{H}_y\\text{O}_z$ (including pure hydrogen,
$x = z = 0$) is described by its atomic composition and lower heating value.
Stoichiometry follows the global reaction for complete combustion in dry air
(Heywood, 2018, Sec. 3.3; Turns, 2012, Ch. 2):

$$\\text{C}_x\\text{H}_y\\text{O}_z + \\lambda a_s\\,(\\text{O}_2 + \\dots)
  \\rightarrow x\\,\\text{CO}_2 + \\tfrac{y}{2}\\,\\text{H}_2\\text{O}
  + (\\lambda - 1) a_s\\,\\text{O}_2 + \\dots,
  \\qquad a_s = x + \\frac{y}{4} - \\frac{z}{2}$$

Burned-gas compositions assume complete combustion without dissociation, which is
the standard engineering approximation for heat-release analysis below roughly
2200 K (Heywood, 2018, Sec. 4.7). Rich mixtures ($\\lambda < 1$) are supported
only for carbon-free fuels, where the excess fuel ($\\text{H}_2$) is the sole
additional product; rich hydrocarbon products require a water-gas shift
equilibrium and are rejected.

**Burned gas in the charge.** Recirculated exhaust gas and residual gas are burned gas of
the same fuel at the same $\\lambda$, which is the composition the exhaust reaches in steady
operation. With the burned-gas mass fraction $y$ of the charge, one mole of fuel is
accompanied by $y / (1 - y)$ times its product moles, since fresh charge and products have
the same mass. Burning adds more gas of that composition, so the burned gas does not depend
on $y$; only the unburned charge does.

**Humid air.** $\\lambda$ refers to dry air. A humidity $\\omega$ [kg water / kg dry air] adds
$\\omega W_\\mathrm{air} / W_{\\mathrm{H_2O}}$ moles of water per mole of dry air to the unburned and
to the burned gas.

**Blends.** :func:`blend_fuels` gives the average molecule of a blend. Its heating value and
air demand are the mass-weighted values of the components.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from combusta.exceptions import PhysicalBoundsError
from combusta.thermo.nasa_polynomials import NASAGasMixture, SPECIES_DB, mix_nasa_species

FloatArray = NDArray[np.float64]

# IUPAC standard atomic weights [kg/mol]
ATOMIC_MASS_C: Final[float] = 12.0107e-3
ATOMIC_MASS_H: Final[float] = 1.00794e-3
ATOMIC_MASS_O: Final[float] = 15.9994e-3

# Dry air composition by mole fraction (same basis as ``DRY_AIR``)
AIR_MOLE_FRACTIONS: Final[Mapping[str, float]] = {
    "N2": 0.78084,
    "O2": 0.20946,
    "AR": 0.00934,
    "CO2": 0.00036,
}


def _air_molar_mass() -> float:
    return sum(y * SPECIES_DB[sp].molar_mass_kg_per_mol for sp, y in AIR_MOLE_FRACTIONS.items())


AIR_MOLAR_MASS_KG_PER_MOL: Final[float] = _air_molar_mass()
MOLES_AIR_PER_MOLE_O2: Final[float] = 1.0 / AIR_MOLE_FRACTIONS["O2"]

MAX_HUMIDITY_KG_PER_KG: Final[float] = 0.1
"""Upper limit of the intake humidity [kg water / kg dry air] (a Combusta plausibility limit).

Air at 1 atm holds this much water only when saturated above about 50 deg C; a larger value usually
is a humidity in g/kg."""

BlendBasis: TypeAlias = Literal["mass", "energy", "mole"]
"""Quantity the shares of a blend refer to; energy means mass times lower heating value."""

SHARE_SUM_TOLERANCE: Final[float] = 1.0e-6


@dataclass(frozen=True, slots=True)
class Fuel:
    """Fuel of global composition $\\text{C}_x\\text{H}_y\\text{O}_z$ with its lower heating value.

    Parameters
    ----------
    name : str
        Identifier.
    carbon_atoms, hydrogen_atoms, oxygen_atoms : float
        Atoms per (average) fuel molecule $x, y, z$ [-]. Non-integer values describe
        surrogate or average formulas.
    lhv_j_per_kg : float
        Lower heating value [J/kg].
    vapor_species : str | None, default=None
        Key in ``SPECIES_DB`` for the gaseous fuel. Required to include fuel vapor in a
        premixed unburned charge (e.g. port-injected hydrogen or natural gas).
    reference : str, default=""
        Source of the composition and heating value.
    components : tuple[tuple[Fuel, float], ...], default=()
        Pure fuels of a blend with their mole fractions, set by :func:`blend_fuels`. Empty
        for a single fuel.
    """

    name: str
    carbon_atoms: float
    hydrogen_atoms: float
    lhv_j_per_kg: float
    oxygen_atoms: float = 0.0
    vapor_species: str | None = None
    reference: str = ""
    components: tuple[tuple[Fuel, float], ...] = ()

    def __post_init__(self) -> None:
        if min(self.carbon_atoms, self.hydrogen_atoms, self.oxygen_atoms) < 0.0:
            raise PhysicalBoundsError("Fuel atom counts must be non-negative.")
        if self.carbon_atoms + self.hydrogen_atoms <= 0.0:
            raise PhysicalBoundsError("Fuel must contain carbon and/or hydrogen.")
        if not np.isfinite(self.lhv_j_per_kg) or self.lhv_j_per_kg <= 0.0:
            raise PhysicalBoundsError("Lower heating value must be finite and > 0 J/kg.")
        if self.stoich_o2_moles <= 0.0:
            raise PhysicalBoundsError("Fuel requires a positive stoichiometric oxygen demand.")
        if self.vapor_species is not None and self.vapor_species not in SPECIES_DB:
            raise KeyError(f"vapor_species '{self.vapor_species}' not found in SPECIES_DB.")
        if self.components:
            if self.vapor_species is not None:
                raise ValueError("The vapor species of a blend follow from its components.")
            fractions = [x for _, x in self.components]
            if min(fractions) <= 0.0 or abs(sum(fractions) - 1.0) > SHARE_SUM_TOLERANCE:
                raise PhysicalBoundsError("The mole fractions of a blend must be > 0 and add up to 1.")

    @property
    def vapor_moles(self) -> dict[str, float]:
        """Gaseous species in the premixed charge per mole of fuel [mol]; empty for liquid fuels.

        A blend of a gaseous and a liquid fuel, such as hydrogen with a diesel pilot, contributes
        its gaseous part only.
        """
        if not self.components:
            return {} if self.vapor_species is None else {self.vapor_species: 1.0}
        moles: dict[str, float] = {}
        for fuel, x in self.components:
            if fuel.vapor_species is not None:
                moles[fuel.vapor_species] = moles.get(fuel.vapor_species, 0.0) + x
        return moles

    @property
    def is_gaseous(self) -> bool:
        """``True`` if the whole fuel is gas of known properties (every component has a ``vapor_species``)."""
        if not self.components:
            return self.vapor_species is not None
        return all(fuel.vapor_species is not None for fuel, _ in self.components)

    @property
    def gases_without_species(self) -> tuple[str, ...]:
        """Names of the fuels that are gases at ambient conditions but have no ``vapor_species``.

        Hydrogen and hydrocarbons with up to four carbon atoms count as gases. The unburned charge is
        then taken without their vapor, as for a liquid fuel.
        """
        fuels = [fuel for fuel, _ in self.components] or [self]
        return tuple(f.name for f in fuels if f.vapor_species is None and f.oxygen_atoms == 0.0 and f.carbon_atoms <= 4.0)

    @property
    def molar_mass_kg_per_mol(self) -> float:
        """Fuel molar mass $W_f$ [kg/mol]."""
        return (
            self.carbon_atoms * ATOMIC_MASS_C
            + self.hydrogen_atoms * ATOMIC_MASS_H
            + self.oxygen_atoms * ATOMIC_MASS_O
        )

    @property
    def stoich_o2_moles(self) -> float:
        """Stoichiometric oxygen demand $a_s = x + y/4 - z/2$ [mol O2 / mol fuel]."""
        return self.carbon_atoms + 0.25 * self.hydrogen_atoms - 0.5 * self.oxygen_atoms

    @property
    def stoichiometric_afr(self) -> float:
        """Stoichiometric air-fuel mass ratio $(A/F)_s$ [-]."""
        moles_air = self.stoich_o2_moles * MOLES_AIR_PER_MOLE_O2
        return moles_air * AIR_MOLAR_MASS_KG_PER_MOL / self.molar_mass_kg_per_mol

    @property
    def is_carbon_free(self) -> bool:
        """``True`` for carbon-free fuels such as hydrogen."""
        return self.carbon_atoms == 0.0


HYDROGEN: Final[Fuel] = Fuel(
    name="hydrogen",
    carbon_atoms=0.0,
    hydrogen_atoms=2.0,
    lhv_j_per_kg=119.96e6,
    vapor_species="H2",
    reference="H2; LHV from NIST-JANAF enthalpy of formation of H2O(g)",
)
METHANE: Final[Fuel] = Fuel(
    name="methane",
    carbon_atoms=1.0,
    hydrogen_atoms=4.0,
    lhv_j_per_kg=50.03e6,
    vapor_species="CH4",
    reference="CH4; Heywood (2018) App. D",
)
ISO_OCTANE: Final[Fuel] = Fuel(
    name="iso-octane",
    carbon_atoms=8.0,
    hydrogen_atoms=18.0,
    lhv_j_per_kg=44.3e6,
    reference="C8H18; Heywood (2018) App. D",
)
N_DODECANE: Final[Fuel] = Fuel(
    name="n-dodecane",
    carbon_atoms=12.0,
    hydrogen_atoms=26.0,
    lhv_j_per_kg=44.11e6,
    reference="C12H26; ECN Spray A fuel, LHV from NIST heat of combustion",
)
DIESEL_SURROGATE: Final[Fuel] = Fuel(
    name="diesel (C12H23 surrogate)",
    carbon_atoms=12.0,
    hydrogen_atoms=23.0,
    lhv_j_per_kg=42.8e6,
    reference="Average formula C12H23; typical EN 590 LHV. Override with the fuel certificate.",
)
JET_A1_SURROGATE: Final[Fuel] = Fuel(
    name="Jet A-1 / JP-8 (C12H23 surrogate)",
    carbon_atoms=12.0,
    hydrogen_atoms=23.0,
    lhv_j_per_kg=43.2e6,
    reference="Average formula C12H23 (NASA CEA 'Jet-A'); typical LHV, ASTM D1655 minimum 42.8 MJ/kg.",
)

FUEL_LIBRARY: Final[Mapping[str, Fuel]] = {
    fuel.name: fuel
    for fuel in (HYDROGEN, METHANE, ISO_OCTANE, N_DODECANE, DIESEL_SURROGATE, JET_A1_SURROGATE)
}


def blend_fuels(
    components: Sequence[tuple[Fuel, float]], basis: BlendBasis, *, name: str | None = None
) -> Fuel:
    """Average fuel of a blend, for example hydrogen in methane, ethanol in gasoline, or a pilot fuel.

    With mass fractions $Y_i$ and mole fractions $X_i = (Y_i / W_i) / \\sum_j Y_j / W_j$, the atoms per
    average molecule are $\\sum_i X_i (x_i, y_i, z_i)$, and

    $$Q_\\mathrm{LHV} = \\sum_i Y_i Q_{\\mathrm{LHV},i}, \\qquad (A/F)_s = \\sum_i Y_i (A/F)_{s,i}.$$

    All components burn at the same time in the heat-release analysis; a pilot fuel is not
    given a phase of its own.

    Parameters
    ----------
    components : Sequence[tuple[Fuel, float]]
        Fuels and their shares [-], which must add up to 1. Components that are blends are resolved.
    basis : {"mass", "energy", "mole"}
        Quantity the shares refer to: fuel mass, fuel energy (mass times lower heating value), or
        amount of substance (equal to the volume share of ideal gases).
    name : str | None, default=None
        Identifier; by default the shares and names of the components.
    """
    if basis not in ("mass", "energy", "mole"):
        raise ValueError(f"basis must be 'mass', 'energy', or 'mole', got {basis!r}.")
    shares = [float(share) for _, share in components]
    if len(shares) < 2:
        raise ValueError("A blend needs at least two components.")
    if not all(np.isfinite(s) and s > 0.0 for s in shares) or abs(sum(shares) - 1.0) > SHARE_SUM_TOLERANCE:
        raise PhysicalBoundsError(f"The shares of a blend must be > 0 and add up to 1, got {shares}.")
    amounts: list[tuple[Fuel, float]] = []  # moles, not normalized
    for (fuel, _), share in zip(components, shares):
        moles = share
        if basis != "mole":
            moles /= fuel.molar_mass_kg_per_mol * (fuel.lhv_j_per_kg if basis == "energy" else 1.0)
        amounts += [(part, x * moles) for part, x in fuel.components] if fuel.components else [(fuel, moles)]
    total = sum(n for _, n in amounts)
    parts: dict[Fuel, float] = {}
    for fuel, n in amounts:
        parts[fuel] = parts.get(fuel, 0.0) + n / total
    mass = sum(x * fuel.molar_mass_kg_per_mol for fuel, x in parts.items())
    label = " + ".join(f"{100.0 * s:g} % {fuel.name}" for (fuel, _), s in zip(components, shares))
    return Fuel(
        name=name or f"{label} (by {basis})",
        carbon_atoms=sum(x * fuel.carbon_atoms for fuel, x in parts.items()),
        hydrogen_atoms=sum(x * fuel.hydrogen_atoms for fuel, x in parts.items()),
        oxygen_atoms=sum(x * fuel.oxygen_atoms for fuel, x in parts.items()),
        lhv_j_per_kg=sum(x * fuel.molar_mass_kg_per_mol * fuel.lhv_j_per_kg for fuel, x in parts.items()) / mass,
        reference="Blend of its components",
        components=tuple(parts.items()),
    )


def _check_lambda(lambda_air: float) -> float:
    lam = float(lambda_air)
    if not np.isfinite(lam) or lam <= 0.0:
        raise PhysicalBoundsError(f"Air-excess ratio lambda must be finite and > 0, got {lam}.")
    return lam


def _check_burned_gas(fraction: float) -> float:
    if not (np.isfinite(fraction) and 0.0 <= fraction < 1.0):
        raise PhysicalBoundsError(f"The burned-gas mass fraction must lie in [0, 1), got {fraction}.")
    return float(fraction)


def _air_moles(fuel: Fuel, lam: float, humidity_kg_per_kg: float) -> dict[str, float]:
    """Moles of the intake air with its water per mole of fuel."""
    if not (np.isfinite(humidity_kg_per_kg) and 0.0 <= humidity_kg_per_kg < MAX_HUMIDITY_KG_PER_KG):
        raise PhysicalBoundsError(
            f"The intake humidity must lie in [0, {MAX_HUMIDITY_KG_PER_KG:g}) kg water per kg dry air, "
            f"got {humidity_kg_per_kg}; 10 g/kg is 0.010.")
    dry = lam * fuel.stoich_o2_moles * MOLES_AIR_PER_MOLE_O2
    water = dry * humidity_kg_per_kg * AIR_MOLAR_MASS_KG_PER_MOL / SPECIES_DB["H2O"].molar_mass_kg_per_mol
    return {**{sp: y * dry for sp, y in AIR_MOLE_FRACTIONS.items()}, "H2O": water}


def reactant_moles(
    fuel: Fuel,
    lambda_air: float,
    *,
    include_fuel_vapor: bool | None = None,
    burned_gas_mass_fraction: float = 0.0,
    humidity_kg_per_kg: float = 0.0,
) -> dict[str, float]:
    """Species moles of the unburned charge per mole of fuel [mol].

    Parameters
    ----------
    fuel : Fuel
        Fuel definition.
    lambda_air : float
        Air-excess ratio $\\lambda = (A/F) / (A/F)_s$ [-].
    include_fuel_vapor : bool | None, default=None
        Include gaseous fuel in the charge. ``None`` includes the part of the fuel with a
        ``vapor_species`` (premixed gaseous fuel); direct-injected liquid fuels then
        contribute air only during compression.
    burned_gas_mass_fraction : float, default=0
        Mass of recirculated and residual gas divided by the mass of the whole charge,
        including the fuel [-]. It has the composition of :func:`product_moles`.
    humidity_kg_per_kg : float, default=0
        Water in the intake air [kg / kg dry air].
    """
    lam = _check_lambda(lambda_air)
    y = _check_burned_gas(burned_gas_mass_fraction)
    moles = _air_moles(fuel, lam, humidity_kg_per_kg)
    if include_fuel_vapor and not fuel.is_gaseous:
        raise PhysicalBoundsError(
            f"Fuel '{fuel.name}' has no vapor_species; cannot include fuel vapor."
        )
    if include_fuel_vapor is not False:
        for species, n in fuel.vapor_moles.items():
            moles[species] = moles.get(species, 0.0) + n
    if y > 0.0:
        for species, n in product_moles(fuel, lam, humidity_kg_per_kg=humidity_kg_per_kg).items():
            moles[species] = moles.get(species, 0.0) + y / (1.0 - y) * n
    return moles


def product_moles(fuel: Fuel, lambda_air: float, *, humidity_kg_per_kg: float = 0.0) -> dict[str, float]:
    """Complete-combustion product moles per mole of fuel [mol] (no dissociation).

    Lean and stoichiometric mixtures ($\\lambda \\ge 1$) are supported for every fuel.
    Rich mixtures ($\\lambda < 1$) are supported for carbon-free fuels, where all
    oxygen forms water and the excess hydrogen remains as $\\text{H}_2$. Water of the
    intake air (``humidity_kg_per_kg``, per kg dry air) passes through.
    """
    lam = _check_lambda(lambda_air)
    a_s = fuel.stoich_o2_moles
    air = _air_moles(fuel, lam, humidity_kg_per_kg)

    products: dict[str, float] = {
        "N2": air["N2"],
        "AR": air["AR"],
        "CO2": air["CO2"] + fuel.carbon_atoms,
    }
    if lam >= 1.0:
        products["H2O"] = 0.5 * fuel.hydrogen_atoms + air["H2O"]
        products["O2"] = (lam - 1.0) * a_s
        return products
    if not fuel.is_carbon_free:
        raise PhysicalBoundsError(
            "Rich (lambda < 1) products of carbon-containing fuels need a water-gas shift "
            "equilibrium and are not supported."
        )
    o_available = 2.0 * air["O2"] + fuel.oxygen_atoms
    products["H2O"] = o_available + air["H2O"]
    products["H2"] = 0.5 * fuel.hydrogen_atoms - o_available
    products["O2"] = 0.0
    return products


def element_moles(species_moles: Mapping[str, float], fuel: Fuel | None = None) -> dict[str, float]:
    """Count C, H, O, N, and Ar atoms in a species mixture [mol].

    Fuel molecules without a ``SPECIES_DB`` entry can be counted by passing their
    moles under the key ``"FUEL"`` together with ``fuel``.
    """
    atoms = {
        "N2": {"N": 2.0},
        "O2": {"O": 2.0},
        "AR": {"AR": 1.0},
        "CO2": {"C": 1.0, "O": 2.0},
        "H2O": {"H": 2.0, "O": 1.0},
        "H2": {"H": 2.0},
        "CH4": {"C": 1.0, "H": 4.0},
        "CH3OH": {"C": 1.0, "H": 4.0, "O": 1.0},
    }
    totals = {"C": 0.0, "H": 0.0, "O": 0.0, "N": 0.0, "AR": 0.0}
    for species, n in species_moles.items():
        if species == "FUEL":
            if fuel is None:
                raise ValueError("Pass 'fuel' to count atoms of the 'FUEL' pseudo-species.")
            composition = {"C": fuel.carbon_atoms, "H": fuel.hydrogen_atoms, "O": fuel.oxygen_atoms}
        else:
            composition = atoms[species]
        for element, count in composition.items():
            totals[element] += n * count
    return totals


def _nonzero(moles: Mapping[str, float]) -> dict[str, float]:
    return {sp: n for sp, n in moles.items() if n > 0.0}


def make_reactant_mixture(
    fuel: Fuel,
    lambda_air: float,
    *,
    include_fuel_vapor: bool | None = None,
    burned_gas_mass_fraction: float = 0.0,
    humidity_kg_per_kg: float = 0.0,
) -> NASAGasMixture:
    """NASA ideal-gas mixture of the unburned charge: air with its water, premixed fuel vapor,
    and recirculated and residual gas (see :func:`reactant_moles`)."""
    moles = reactant_moles(fuel, lambda_air, include_fuel_vapor=include_fuel_vapor,
                           burned_gas_mass_fraction=burned_gas_mass_fraction, humidity_kg_per_kg=humidity_kg_per_kg)
    return mix_nasa_species(f"reactants_{fuel.name}_lambda_{lambda_air:.3f}", _nonzero(moles))


def make_product_mixture(fuel: Fuel, lambda_air: float, *, humidity_kg_per_kg: float = 0.0) -> NASAGasMixture:
    """NASA ideal-gas mixture of complete-combustion products (no dissociation).

    It does not depend on the burned gas already in the charge, which has the same composition.
    """
    moles = product_moles(fuel, lambda_air, humidity_kg_per_kg=humidity_kg_per_kg)
    return mix_nasa_species(f"products_{fuel.name}_lambda_{lambda_air:.3f}", _nonzero(moles))


def make_fuel_gas(fuel: Fuel) -> NASAGasMixture:
    """NASA ideal-gas model of the pure gaseous fuel or gas blend."""
    if not fuel.is_gaseous:
        raise PhysicalBoundsError(f"Fuel '{fuel.name}' has no vapor_species; there is no gas model of the fuel.")
    return mix_nasa_species(f"fuel_{fuel.name}", fuel.vapor_moles)


@dataclass(frozen=True, slots=True)
class BlendedProperties:
    """Mass-weighted properties of a partially burned single-zone charge.

    Attributes
    ----------
    cp_j_per_kg_k, cv_j_per_kg_k : NDArray[np.float64]
        Specific heats $c_p, c_v$ [J/(kg K)].
    r_specific_j_per_kg_k : NDArray[np.float64]
        Specific gas constant $R$ [J/(kg K)].
    gamma : NDArray[np.float64]
        Specific heat ratio $\\gamma = c_p / c_v$ [-].
    """

    cp_j_per_kg_k: FloatArray
    cv_j_per_kg_k: FloatArray
    r_specific_j_per_kg_k: FloatArray
    gamma: FloatArray


def blend_burned_unburned(
    temperature_k: ArrayLike,
    mass_fraction_burned: ArrayLike,
    unburned: NASAGasMixture,
    burned: NASAGasMixture,
) -> BlendedProperties:
    """Blend unburned and burned gas properties by mass fraction burned $x_b$.

    A single-zone charge is treated as an ideal mixture of unburned and burned gas
    at the common temperature $T$; mass-specific properties mix linearly in mass
    fraction (Gatowski et al., 1984, SAE 841359; Heywood, 2018, Sec. 9.2):

    $$c_p = (1 - x_b) c_{p,u}(T) + x_b c_{p,b}(T), \\qquad
      R = (1 - x_b) R_u + x_b R_b, \\qquad \\gamma = \\frac{c_p}{c_p - R}$$
    """
    t = np.asarray(temperature_k, dtype=np.float64)
    x_b = np.asarray(mass_fraction_burned, dtype=np.float64)
    if not np.all(np.isfinite(x_b)) or np.any((x_b < 0.0) | (x_b > 1.0)):
        raise PhysicalBoundsError("Mass fraction burned x_b must lie within [0, 1].")
    x_b = np.broadcast_to(x_b, t.shape)
    cp = (1.0 - x_b) * unburned.cp(t) + x_b * burned.cp(t)
    r_mix = (1.0 - x_b) * unburned.specific_gas_constant + x_b * burned.specific_gas_constant
    cv = cp - r_mix
    return BlendedProperties(
        cp_j_per_kg_k=np.asarray(cp, dtype=np.float64),
        cv_j_per_kg_k=np.asarray(cv, dtype=np.float64),
        r_specific_j_per_kg_k=np.asarray(r_mix, dtype=np.float64),
        gamma=np.asarray(cp / cv, dtype=np.float64),
    )
