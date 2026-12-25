# Mathematical formulation

Every equation that Combusta evaluates, with its source and range of validity. The [verification](verification.md) page lists how each one is tested.

Notation: $`\theta`$ crank angle [deg], $`P`$ pressure [Pa], $`V`$ volume [m³], $`T`$ temperature [K], $`m`$ trapped mass [kg], $`N`$ engine speed [rev/min], $`R_u = 8.314462618`$ J/(mol·K). Derivatives with respect to crank angle are per degree.

## 1. Slider-crank kinematics

For bore $`B`$, crank radius $`a = S/2`$, connecting-rod length $`l`$, wrist-pin offset $`e`$, compression ratio $`r_c`$, and piston area $`A_p = \pi B^2/4`$ (Heywood, 2018, Ch. 2):

```math
s(\theta) = \sqrt{(l+a)^2 - e^2} - a\cos\theta - \sqrt{l^2 - (a\sin\theta - e)^2},
\qquad V(\theta) = V_c + A_p\, s(\theta)
```

```math
\frac{dV}{d\theta} = \frac{\pi}{180}\, A_p \left[ a\sin\theta + \frac{a\cos\theta\,(a\sin\theta - e)}{\sqrt{l^2 - (a\sin\theta - e)^2}} \right]
```

```math
V_d = A_p\left[\sqrt{(l+a)^2 - e^2} - \sqrt{(l-a)^2 - e^2}\right], \qquad V_c = \frac{V_d}{r_c - 1},
\qquad A_w(\theta) = 2 c_A A_p + \pi B\left(\frac{V_c}{A_p} + s(\theta)\right)
```

where $`c_A`$ scales the head and piston-crown area relative to a flat bore. The crank angle $`\theta`$ in these equations is the crank position measured from the cylinder axis. With a pin offset, TDC (minimum volume, crank and rod aligned) lies at $`\theta_0 = \arcsin\big(e/(l+a)\big)`$, and Combusta evaluates the geometry at $`\theta + \theta_0`$ so that crank angles are measured from TDC, as in engine solvers such as ANSYS Forte. Without this shift, a 1.57 mm offset moved TDC by 0.43° and the traced volume of a Forte export deviated from the geometry by 1.5 %.

## 2. Gas properties, fuels, and stoichiometry

Species properties use the NASA 7-coefficient polynomials (Gordon & McBride, 1994; McBride et al., 2002) with GRI-Mech 3.0 coefficients, on two temperature ranges joined at 1000 K:

```math
\frac{c_p^\circ}{R_u} = a_1 + a_2 T + a_3 T^2 + a_4 T^3 + a_5 T^4,
\qquad
\frac{h^\circ}{R_u T} = a_1 + \frac{a_2}{2}T + \frac{a_3}{3}T^2 + \frac{a_4}{4}T^3 + \frac{a_5}{5}T^4 + \frac{a_6}{T}
```

A mixture with mole fractions $`y_k`$ uses mole-weighted coefficients and molar mass $`W = \sum_k y_k W_k`$; mass-specific values follow from division by $`W`$, and $`\gamma = c_p/(c_p - R)`$ with $`R = R_u/W`$.

For a fuel $`\mathrm{C}_x\mathrm{H}_y\mathrm{O}_z`$ burning in dry air with oxygen mole fraction $`x_{\mathrm{O_2}} = 0.20946`$:

```math
a_s = x + \frac{y}{4} - \frac{z}{2},
\qquad
\left(\frac{A}{F}\right)_s = \frac{a_s}{x_{\mathrm{O_2}}}\,\frac{W_\mathrm{air}}{W_f},
\qquad
\lambda = \frac{A/F}{(A/F)_s}
```

Burned gas is taken as complete combustion without dissociation (Heywood, 2018, Sec. 4.7): per mole of fuel, $`x`$ CO<sub>2</sub>, $`y/2`$ H<sub>2</sub>O and $`(\lambda - 1)a_s`$ O<sub>2</sub> for $`\lambda \ge 1`$. For carbon-free fuels at $`\lambda < 1`$, all oxygen forms water and the excess hydrogen remains as H<sub>2</sub>; rich hydrocarbon mixtures are rejected because they require a water-gas shift equilibrium.

**Fuel blends.** A blend with mass fractions $`Y_i`$ is one fuel with the average molecule of its components (`blend_fuels`). Heating value and air demand are mass-weighted:

```math
Q_\mathrm{LHV} = \sum_i Y_i\,Q_{\mathrm{LHV},i},
\qquad
\left(\frac{A}{F}\right)_s = \sum_i Y_i \left(\frac{A}{F}\right)_{s,i},
\qquad
Y_i = \frac{e_i / Q_{\mathrm{LHV},i}}{\sum_j e_j / Q_{\mathrm{LHV},j}} = \frac{X_i W_i}{\sum_j X_j W_j}
```

with energy shares $`e_i`$ or mole fractions $`X_i`$. All components burn at the same time; a pilot fuel has no burn phase of its own. Only gaseous components are part of the unburned gas, as for single fuels.

**Recirculated and residual gas.** The recirculated fraction refers to the mass that enters the cylinder, the residual fraction to the whole charge (Heywood, 2018, Ch. 4). Together they give the burned-gas fraction $`y`$ of the charge:

```math
y_\mathrm{EGR} = \frac{m_\mathrm{EGR}}{m_\mathrm{air} + m_f + m_\mathrm{EGR}},
\qquad
y_\mathrm{res} = \frac{m_\mathrm{res}}{m},
\qquad
y = 1 - (1 - y_\mathrm{EGR})(1 - y_\mathrm{res}),
\qquad
m = \frac{m_f\left[1 + \lambda (A/F)_s (1 + \omega)\right]}{1 - y}
```

$`\lambda`$ is the ratio of the fresh air and the fuel. In steady operation the exhaust has the same $`\lambda`$, so the recirculated gas has the composition of the burned gas above. One mole of fuel then comes with $`y/(1-y)`$ times its product moles. The burned gas does not depend on $`y`$, and $`\Delta h_c`$ per mass of charge ([Section 3](#3-first-law-heat-release)) falls by the factor $`1 - y`$. An EGR rate measured with CO<sub>2</sub> is a mole fraction and must be converted.

Leaving the recirculated gas out changes the heat release of manufactured cycles ($`r_c = 12`$, adiabatic, right trapped mass, temperature from the ideal-gas law) by:

| Charge | $`y`$ = 10 % | 20 % | 30 % |
| :--- | ---: | ---: | ---: |
| Hydrogen, $`\lambda`$ = 2 | −0.7 % | −1.4 % | −2.1 % |
| Hydrogen, $`\lambda`$ = 1.2 | −1.1 % | −2.2 % | −3.2 % |
| Iso-octane, $`\lambda`$ = 1 | −0.9 % | −1.7 % | −2.6 % |
| Methane, $`\lambda`$ = 1 | +0.1 % | +0.3 % | +0.4 % |

CA50 moves by less than 0.2°. A diesel pilot with 10 % of the energy that is treated as methanol changes the heat release by 0.1 % ($`\lambda`$ = 1.8, $`r_c`$ = 14).

**Humid air.** $`\lambda`$ and $`(A/F)_s`$ refer to dry air. A humidity $`\omega`$ in kg water per kg dry air adds $`\omega W_\mathrm{air}/W_\mathrm{H_2O}`$ moles of water per mole of dry air to unburned and burned gas.

A partially burned single-zone charge at mass fraction burned $`x_b`$ blends unburned (u) and burned (b) properties by mass (Gatowski et al., 1984):

```math
c_p = (1 - x_b)\,c_{p,u}(T) + x_b\,c_{p,b}(T),
\qquad
R = (1 - x_b)\,R_u + x_b\,R_b,
\qquad
\gamma = \frac{c_p}{c_p - R}
```

## 3. First-Law heat release

The closed-system single-zone energy equation gives the apparent (net) heat-release rate; adding the wall heat loss gives the gross rate (Heywood, 2018, Ch. 9):

```math
\frac{dQ_n}{d\theta} = \frac{\gamma}{\gamma - 1}\,P\,\frac{dV}{d\theta} + \frac{1}{\gamma - 1}\,V\,\frac{dP}{d\theta},
\qquad
\frac{dQ_g}{d\theta} = \frac{dQ_n}{d\theta} + \frac{dQ_{w}}{d\theta}
```

$`dP/d\theta`$ uses five-point fourth-order central differences with fourth-order one-sided stencils at the boundaries (Fornberg, 1988) on uniform grids, and cubic-spline derivatives otherwise. When $`\gamma`$ depends on $`x_b`$, and $`x_b`$ itself is the normalized cumulative gross heat release over the combustion window $`[\theta_s, \theta_e]`$, the pair is solved by fixed-point iteration (Gatowski et al., 1984; Brunt et al., 1998):

```math
x_b^{(k+1)}(\theta) = \frac{\displaystyle\int_{\theta_s}^{\theta} \frac{dQ_g}{d\theta'}\Big[\gamma\big(T, x_b^{(k)}\big)\Big]\,d\theta'}{\displaystyle\int_{\theta_s}^{\theta_e} \frac{dQ_g}{d\theta'}\Big[\gamma\big(T, x_b^{(k)}\big)\Big]\,d\theta'},
\qquad
\max_\theta \left| x_b^{(k+1)} - x_b^{(k)} \right| \le 10^{-9}
```

When no temperature trace is available (typical for test-bench data), the temperature is reconstructed from the ideal-gas law with the trapped mass $`m`$ and a composition-dependent gas constant, updated in every iteration:

```math
T^{(k)}(\theta) = \frac{P\,V}{m\left[\big(1 - x_b^{(k)}\big) R_u + x_b^{(k)} R_b\right]}
```

A constant unburned $`R_u`$ would overestimate the post-combustion temperature when combustion reduces the number of moles; for hydrogen ($`2\,\mathrm{H_2} + \mathrm{O_2} \to 2\,\mathrm{H_2O}`$) at $`\lambda = 2`$ it overstates the gross heat release of the manufactured test case by 0.4 %.

The equation for $`dQ_n/d\theta`$ above treats the charge as one gas whose composition does not change: Heywood (2018, Sec. 9.2.2) derives it from the ideal-gas law "neglecting the change in gas constant $`R`$", on the grounds that the molecular weights of burned and unburned gas are essentially the same. For hydrogen they are not. When unburned gas turns into burned gas, the gas constant and the sensible energy change as well. With absolute (formation-inclusive) internal energies $`u_u(T)`$, $`u_b(T)`$, the First Law $`d(mu) = -P\,dV - \delta Q_w`$ and $`PV = mR(x_b)T`$ give the chemical heat release at the reference state, $`dQ_{ch} = m\,\Delta h_c\,dx_b`$ with $`\Delta h_c = h_u(T_0) - h_b(T_0)`$ and $`T_0 = 298.15`$ K:

```math
\frac{dQ_{ch}}{d\theta} = f\,\frac{dQ_g}{d\theta},
\qquad
f = \frac{\Delta h_c}{u_u(T) - u_b(T) + c_v\,T\,(R_b - R_u)/R}
```

with $`c_v`$ and $`R`$ blended at $`x_b`$. The factor is derived for Combusta from the First Law and the ideal-gas law. It equals 1 when both gases have the same $`c_v(T)`$ and $`R`$. Hydrogen combustion reduces the number of moles ($`R_b < R_u`$), so $`f > 1`$ and grows with temperature. At $`\lambda = 2`$ it is 1.02 at compression temperatures and 1.16 at the peak temperature of the manufactured test cycle. There the classical rate underestimates the heat release by 8.8 %, and on the four Forte runs by 5.7–7.3 %. For stoichiometric methane, which nearly conserves moles, $`f`$ stays within 0.975–1.003 and the classical bias is 1.1 %. Combusta applies $`f`$ whenever burned-gas properties are used (`composition_change=True`, the default), and the gross heat release is then directly comparable with $`m_f Q_\mathrm{LHV}`$. A forward model that integrates the energy equation in temperature, independently of the closed form of $`f`$, verifies the recovered heat release to 0.02 %.

**Direct injection of gaseous fuel.** Fuel that enters the closed cylinder adds mass and enthalpy, $`dU = -P\,dV - \delta Q_w + h_\mathrm{in}\,dm_i`$ (Depcik et al., 2023, Eq. 2). Combusta keeps the premixed charge of mass $`m`$ as reference and takes away the fuel $`m_r`$ that is still to come. With the gas model of the fuel (index f), the cylinder then holds

```math
U = m\,\big[(1 - x_b)\,u_u + x_b\,u_b\big] - m_r\,u_f,
\qquad
m_\mathrm{cyl} R = m\,\big[(1 - x_b)\,R_u + x_b\,R_b\big] - m_r R_f,
```

and in the same way $`m_\mathrm{cyl} c_v`$. Before the injection this is the air with its residual gas. With $`PV = m_\mathrm{cyl} R\,T`$, $`dm_r = -dm_i`$, and $`\gamma = 1 + R/c_v`$ of the gas in the cylinder, the First Law becomes

```math
\frac{dQ_{ch}}{d\theta} = f \left[\frac{dQ_g}{d\theta} - \left(h_\mathrm{in} - u_f(T) + \frac{R_f T}{\gamma - 1}\right)\frac{dm_i}{d\theta}\right],
\qquad
f = \frac{\Delta h_c}{u_u(T) - u_b(T) + T\,(R_b - R_u)/(\gamma - 1)}
```

This is derived for Combusta and holds for ideal gases that mix at once. $`h_\mathrm{in} = h_f(T_\mathrm{in})`$ is the enthalpy of the gas at rest before the injector, so it contains the flow work and the kinetic energy of the jet. $`dm_i/d\theta`$ is differentiated like the pressure. After the end of the injection, both equations are those of the premixed charge.

Without this term, the analysis reads the injection as heat release. Manufactured hydrogen cycles ($`r_c = 12`$, $`\lambda`$ = 2 and 3, gas at 330 K) give:

| Injection [deg ATDC] | Error of the heat release, window from −130° | Error, window from −40° |
| :--- | ---: | ---: |
| −140 to −110 | +3.2 % | 0.0 % |
| −70 to −50 | +4.3 % | 0.0 % |
| −25 to −10 | +4.3 % | +4.5 % |

Where there is an error, CA50 is 0.2 to 0.4° too early. An injection that ends before the combustion window does no harm. With the injection in the balance, the heat release of these cycles is recovered within 0.02 %. The input that matters is the gas temperature: 50 K change the heat release by 0.65 % of the fuel energy. Timing (2°) and shape of an injection inside the window change it by less than 0.05 %; if the injection crosses the start of the window, by 0.3 to 0.4 %. For comparison, a wall heat loss of 17 to 19 % of the fuel energy, as in these cycles, that is uncertain by 25 to 50 % ([Section 4](#4-wall-heat-transfer)) means 4 to 9 %. The error of the injection is systematic and can be removed, so gaseous fuel has the option. The ideal-gas enthalpy of hydrogen is too low by 0.16 % of the heating value at 300 bar and 0.4 % at 700 bar (CoolProp; Bell et al., 2014).

**Liquid fuel** has no such option; it is analysed as a closed charge of constant mass whose unburned gas is air. Three estimates support this. They let the fuel evaporate and mix at once, which Depcik et al. (2023) report to exaggerate the effect as an "injection artifact".

- Manufactured diesel cycles ($`\lambda`$ = 1.5 to 4, vapour of n-dodecane): the closed charge overestimates the heat release by 0.8 to 1.0 %, and its CA50 is 0.8 to 1.4° late.
- Five measured points of the [TNO diesel engine](validation.md#energy-balance), with assumed injection timings: the injection changes the heat release by −0.1 to +0.4 % of the fuel energy and CA50 by −1.2 to +0.2° compared with the closed charge. The 4 to 18 % that are missing there are not explained by it.
- The wall-loss factor that would close the balance of these points (1.4 to 2.2 instead of 1) moves the heat release by 4 to 18 % and CA50 by 0.3 to 1.3°. For direct-injection diesel engines, Brunt and Platts (1999) also name the wall heat loss as the largest uncertainty in most cases.

So the heat release of liquid fuel is not limited by the injection. For CA50, both errors can be of the same size.

Burn fractions CA10, CA50 and CA90 are the roots of $`x_b(\theta) = 0.1, 0.5, 0.9`$ on a cubic-spline interpolant. Burn fractions are reported only for cycles that burn. A cycle counts as burning if the heat release $`\Delta Q`$ of intervals of 5° satisfies $`\sum \Delta Q \ge 0.4 \sum |\Delta Q|`$ in the window, or if the expansion work is at least 1.2 times the compression work between crank angles symmetric to TDC. In the second case the notes say that the energy balance does not close. Both limits are Combusta heuristics that prevent spurious CA50 values on motored or misfiring traces.

## 4. Wall heat transfer

```math
\frac{dQ_w}{d\theta} = \frac{h\,A_w\,(T - T_w)}{6N}
```

Woschni (1967), with $`P`$ in bar, mean piston speed $`\bar S_p`$, swirl velocity $`v_u`$, and the motored pressure $`P_m`$ referenced to a state $`(P_r, V_r, T_r)`$:

```math
h = 130\,B^{-0.2} P^{0.8} T^{-0.53} w^{0.8},
\qquad
w = \left(2.28 + 0.308\,\frac{v_u}{\bar S_p}\right)\bar S_p + 3.24\times10^{-3}\,\frac{V_d T_r}{P_r V_r}\,(P - P_m)
```

Hohenberg (1979), with $`V`$ in m³ and $`P`$ in bar:

```math
h = 130\,V^{-0.06} P^{0.8} T^{-0.4} \left(\bar S_p + 1.4\right)^{0.8}
```

A traced wall heat loss is always preferred. Without one, a case can name a correlation (`WallHeatTransfer`, or `[wall_heat_transfer]` in the case file), which is evaluated at the gas temperature of the heat-release analysis. When that temperature is reconstructed from the trapped mass, it depends on $`x_b`$, so the loss is updated in the same fixed-point iteration. For Woschni, $`P_m = P_r (V_r/V)^n`$ with a required exponent $`n`$ and the reference state at a given crank angle, by default the start of the closed cycle.

The constants were fitted to other engines. A multiplier scales $`h`$; its default of 1 means *not calibrated*, and the reports say so. As an indication, on two ANSYS Forte runs of an open-chamber hydrogen engine ($`\lambda = 2`$, 1500 rpm) both correlations gave 25–50 % less wall heat loss than the solver, for wall temperatures of 400–500 K. The gross heat release was then 5–13 % below the value with the solver's own loss, against 19–27 % when the loss was left out.

**Heat release and fuel energy.** The gross heat release cannot exceed the fuel energy. `compute_cycle_metrics` adds a note if it exceeds 105 % of it, or if it is below 80 % although a wall loss is included. The limits are a heuristic of Combusta: 5 % allows for measurement errors, and 80 % lies just below the smallest value of 59 [measured operating points](validation.md#energy-balance) with the uncalibrated Hohenberg correlation (81 %). A heat release between the limits does not confirm the inputs, because errors can cancel.

**Calibration from the fuel energy.** The heat-transfer sub-model of a one-zone analysis is calibrated for the engine at hand (Cheung & Heywood, 1993). `calibrate_wall_heat_transfer` uses the First Law of the closed cycle for this: the factor $`C_i`$ of operating point $`i`$ makes the gross heat release equal to the fuel energy that was converted, with the combustion efficiency $`\eta_c`$ from the exhaust gas,

```math
Q_{g,i}(C_i) = \eta_{c,i}\,E_i, \qquad E_i = m_{f,i}\,Q_\mathrm{LHV}
```

Over several points, one common factor minimizes the sum of the squared residuals $`r_i(C) = \eta_{c,i} - Q_{g,i}(C)/E_i`$. Because $`Q_g`$ is almost linear in $`C`$, this is a weighted mean,

```math
C = \sum_i w_i\,C_i, \qquad w_i = \frac{s_i^2}{\sum_j s_j^2}, \qquad s_i = \frac{1}{E_i}\frac{\partial Q_{g,i}}{\partial C}
```

An input error that changes the converted fuel energy by $`\delta_E`$ and the heat release at a fixed factor by $`\delta_Q`$ changes the factor by $`c = (\delta_E - \delta_Q)/(\partial Q_g/\partial C)`$ (JCGM 100:2008, Sec. 5). Fuel mass, combustion efficiency, trapped mass, pressure level, gain, TDC position, and wall temperature are propagated. A trapped mass that was computed from the flows is proportional to the fuel mass, so an error of the fuel mass then has both parts, $`\delta_E`$ and $`\delta_Q`$; in two reference cycles this makes its contribution 1.3 times as large as with a stated trapped mass. An error shared by all points, such as the gain of one transducer, does not average out:

```math
u^2(C) = \sum_{k\,\mathrm{shared}} \Big(\sum_i w_i c_{i,k}\Big)^2 + \sum_{k\,\mathrm{independent}} \sum_i (w_i c_{i,k})^2
```

All sources are shared by default. The fit absorbs the common part of these errors, so a residual $`r_i = s_i (C_i - C)`$ is known better than the balance of its point:

```math
u^2(r_i) = s_i^2 \Big[\sum_{k\,\mathrm{shared}} \Big(c_{i,k} - \sum_j w_j c_{j,k}\Big)^2 + \sum_{k\,\mathrm{independent}} \sum_j \big((\delta_{ij} - w_j)\,c_{j,k}\big)^2\Big]
```

A residual above twice this value is reported: one factor does not describe the points. The standard deviation of the single factors is reported separately. Le Guen et al. (2018) found that simple correlations cannot cover a whole engine map with one set of constants when they are calibrated on the compression stroke, and the [measured points](validation.md#energy-balance) need factors from 0.4 to 2.2. A common factor therefore holds at most for the load range of its data. Factors outside 0.5 to 2 (a Combusta heuristic) are reported and not applied by default.

The fit assigns *every* missing joule to the wall. Blow-by, crevices, and errors of the compression ratio, the heating value, the air-excess ratio, or the gas properties are hidden in the factor and are not part of its uncertainty. On a manufactured hydrogen cycle, a compression ratio of 13 instead of 12 raises the factor from 1.40 to 1.49 while the balance still closes. The check of the compression line ([Section 16](#16-compression-ratio-from-the-compression-stroke)) runs for every case, but finds only larger errors: on this cycle it reports stated ratios up to 10 and from 16 if the case has an ignition timing, and misses even 18 without one. A ratio of 15, which it misses in both cases, gives a factor of 1.65. The recovery of a known factor is verified on manufactured cycles.

To see how well the factor predicts a point that it was not fitted to, no second fit is needed. The common factor without point $`i`$ is $`(C - w_i C_i)/(1 - w_i)`$, so, with $`Q_g`$ linear in $`C`$, the residual of the point with that factor is

```math
s_i\left(C_i - \frac{C - w_i C_i}{1 - w_i}\right) = \frac{r_i}{1 - w_i}
```

The report lists $`r_i`$ and $`w_i`$. On [two measured engines](validation.md#does-a-calibrated-wall-loss-predict-other-points) this residual is 1.5 to 5.0 % of the fuel energy (RMS). A factor fitted at another load or with another fuel can predict worse than the published constants.

## 5. Cycle metrics

```math
\mathrm{IMEP}_g = \frac{1}{V_d}\int_{-180^\circ}^{180^\circ} P\,\frac{dV}{d\theta}\,d\theta,
\qquad
P_{ig} = \frac{W_{c,ig}\,N}{60\,n_R},
\qquad
\eta_{f,ig} = \frac{W_{c,ig}}{m_f\,Q_\mathrm{LHV}},
\qquad
\mathrm{isfc}_g = \frac{m_f}{W_{c,ig}}
```

with $`W_{c,ig} = \mathrm{IMEP}_g V_d`$ and $`n_R = 2`$ for four-stroke engines (Heywood, 2018, Eqs. 2.13–2.24). The net IMEP integrates over the full trace.

## 6. Exhaust emissions

The exhaust amount per cycle follows from complete combustion of the fuel mass $`m_f`$ at the global $`\lambda`$, with product moles $`\nu_i`$ per mole of fuel:

```math
n_\mathrm{exh} = \frac{m_f}{W_f}\sum_i \nu_i,
\qquad
m_i = x_{i,\mathrm{wet}}\; n_\mathrm{exh}\; W_i,
\qquad
x_{i,\mathrm{wet}} = x_{i,\mathrm{dry}}\,\big(1 - x_{\mathrm{H_2O}}\big)
```

Water of the intake air counts in $`\nu_\mathrm{H_2O}`$ if the humidity is given, as in the chemical balance of 40 CFR 1065.655. At 10 g/kg it lowers a mass from a wet-basis mole fraction by about 1.5 % when it is left out; a mass from a dry-basis value does not depend on it. Recirculated gas has the composition of the exhaust but does not leave the engine, so it does not enter $`n_\mathrm{exh}`$.

NO<sub>x</sub> is converted with the molar mass of NO<sub>2</sub>, the reporting convention of exhaust-emission regulations (ISO 8178; 40 CFR Part 1065). Specific emission, emission index, and combustion efficiency (Heywood, 2018, Eq. 4.69):

```math
\mathrm{is}_i = \frac{m_i}{W_{c,ig}},
\qquad
\mathrm{EI}_i = \frac{m_i}{m_f},
\qquad
\eta_c = 1 - \frac{\sum_i m_i\,Q_{\mathrm{LHV},i}}{m_f\,Q_{\mathrm{LHV},f}}
```

where the sum runs over combustible species in the exhaust (H<sub>2</sub>, CO, CH<sub>4</sub>, and unburned hydrocarbons at the fuel heating value). Case files accept species either as mass per cycle (`[emissions_kg_per_cycle]`) or as mole fractions in ppm with a wet or dry basis (`[emissions_ppm]`), which are converted with the relations above; the reports list the unit each species was given in. Hydrocarbons in ppm are not accepted because their carbon basis (ppm C<sub>1</sub>, C<sub>3</sub>, …) must be stated.

## 7. Verification: Grid Convergence Index

For three systematically refined grids with representative spacing $`h_i = (V/N_i)^{1/3}`$, $`h_1 < h_2 < h_3`$, refinement ratios $`r_{21} = h_2/h_1`$, $`r_{32} = h_3/h_2`$ (recommended $`\ge 1.3`$), and solutions $`\phi_i`$ (Celik et al., 2008; Roache, 1998):

```math
\varepsilon_{21} = \phi_2 - \phi_1,\quad \varepsilon_{32} = \phi_3 - \phi_2,\quad
s = \mathrm{sgn}\left(\frac{\varepsilon_{32}}{\varepsilon_{21}}\right),\quad
R = \frac{\varepsilon_{21}}{\varepsilon_{32}}
```

```math
p = \frac{1}{\ln r_{21}}\left|\,\ln\left|\frac{\varepsilon_{32}}{\varepsilon_{21}}\right| + q(p)\right|,
\qquad
q(p) = \ln\left(\frac{r_{21}^{\,p} - s}{r_{32}^{\,p} - s}\right)
```

The apparent order $`p`$ is found by fixed-point iteration with Aitken acceleration, falling back to bracketed Brent root finding. Then

```math
\phi_\mathrm{ext}^{21} = \frac{r_{21}^{\,p}\phi_1 - \phi_2}{r_{21}^{\,p} - 1},
\qquad
e_a^{21} = \left|\frac{\phi_1 - \phi_2}{\phi_1}\right|,
\qquad
\mathrm{GCI}_\mathrm{fine}^{21} = \frac{F_s\,e_a^{21}}{r_{21}^{\,p} - 1},\quad F_s = 1.25
```

The convergence regime is monotonic for $`0 < R < R_0`$, oscillatory for $`R < 0`$, and divergent for $`R \ge R_0`$; a divergent triplet raises a warning because its GCI is not a valid uncertainty. $`R_0 = \ln r_{21}/\ln r_{32}`$ is the value of $`R`$ at which the order $`p`$ passes through zero. For equal refinement ratios it is the usual limit 1; with unequal ratios a second-order solution on $`h = 1, 2, 2.6`$ has $`R = 1.09`$ and still converges. When a formal order $`p_f`$ is given and $`p > p_f`$, $`p_f`$ replaces $`p`$ in the extrapolation and the GCI, which avoids an optimistic uncertainty (Roache, 1998). The absolute uncertainty of the fine-grid value is $`U_\mathrm{num} = \mathrm{GCI}_\mathrm{fine}^{21}\,|\phi_1|`$.

**Four or more grids with scatter.** A grid triplet gives exactly one value of $`p`$, and small perturbations of the data change it strongly. Unstructured or adaptive meshes, flux limiters, and turbulence-model switches produce such scatter (Eça & Hoekstra, 2014). `least_squares_uncertainty` follows their procedure: the power series

```math
\delta_{RE} = \alpha h_i^{\,p},
\qquad
\delta_1 = \alpha h_i,
\qquad
\delta_2 = \alpha h_i^{2},
\qquad
\delta_{12} = \alpha_1 h_i + \alpha_2 h_i^{2}
```

of $`\phi_i - \phi_0`$ are fitted in the least-squares sense, without weights and with $`w_i \propto 1/h_i`$, and the fit with the smallest standard deviation $`\sigma`$ is selected. $`\delta_{RE}`$ is used when its observed order lies in $`0.5 \le p \le 2`$; for $`p > 2`$ the fixed-order fits $`\delta_1`$ and $`\delta_2`$ replace it, and for $`p < 0.5`$ or for data without a fit with $`p > 0`$ the fits $`\delta_1`$, $`\delta_2`$, and $`\delta_{12}`$. With the data range $`\Delta_\phi = (\phi_\max - \phi_\min)/(n_g - 1)`$ and the error estimate $`\epsilon_\phi = |\delta(h_i)|`$,

```math
U_\phi = F_s\,\epsilon_\phi + \sigma + |\phi_i - \phi_\mathrm{fit}| \quad (\sigma < \Delta_\phi),
\qquad
U_\phi = 3\,\frac{\sigma}{\Delta_\phi}\left(\epsilon_\phi + \sigma + |\phi_i - \phi_\mathrm{fit}|\right) \quad (\sigma \ge \Delta_\phi),
```

with $`F_s = 1.25`$ if $`0.5 \le p < 2.1`$ and $`\sigma < \Delta_\phi`$, otherwise $`F_s = 3`$. $`U_\phi`$ is meant to contain the exact solution with 95 % coverage; for monotonic data without scatter it equals the GCI. The procedure assumes a discretization of at most second order, geometrically similar grids characterized by one cell size, and negligible iterative and round-off errors. Where the paper's Section 2.4 and its summary (Appendix A) differ in the choice between the weighted and unweighted fits of $`\delta_{RE}`$, Appendix A is followed. `numerical_uncertainty_from_least_squares` divides $`U_\phi`$ by a coverage factor of the user's choice for V&V 20.

**Time step.** For a transient computation the error has separate spatial and temporal terms (Oberkampf & Roy, 2010, Eqs. 5.27 and 8.87; Roy, 2005),

```math
f(h, \Delta t) = \tilde f + g_x h^{\,p} + g_t\,\Delta t^{\,q} + \ldots
```

A grid study at a fixed time step carries the constant term $`g_t \Delta t^{q}`$, which cancels from the observed order; it estimates the spatial error and extrapolates to $`\tilde f + g_t \Delta t^{q}`$. A time-step study on a fixed grid is the same analysis with $`\Delta t`$ in place of $`h`$: for unsteady RANS the time step "is treated just as another mesh parameter" (Celik et al., 2006). Both studies therefore use `compute_gci` or `least_squares_uncertainty` unchanged, with the time-step sizes as `h` and the temporal order as the formal order. The time step must be controlled explicitly: disable adaptive time stepping (Oberkampf & Roy, Sec. 5.5.3), or store the time-step sequence the adaptive algorithm produced and repeat the run with the whole sequence scaled by a factor, analogous to grid refinement (Roache, 2009, Sec. 8.11). When runs are expensive, `space_time_error_terms` estimates both terms from three solutions with assumed formal orders, $`g_x h^{p} = (f_2 - f_1)/(r_x^{p} - 1)`$ and $`g_t \Delta t^{q} = (f_3 - f_1)/(r_t^{q} - 1)`$ (Eqs. 8.91–8.92), which shows where refinement pays off; because each term rests on two solutions and an assumed order, its uncertainty uses the two-grid factor of safety $`F_s = 3`$ (Roache, 2009, Sec. 5.9). For runs on arbitrary grids and time steps (at least two of each), `space_time_least_squares` fits $`\phi_i = \phi_0 + \alpha_x (h_i/h_1)^{p_x} + \alpha_t (\tau_i/\tau_1)^{p_t}`$ in the least-squares sense (Eça et al., 2019, Eq. 4): five runs determine both orders, three suffice with the formal orders fixed. The errors of a grid study at time step $`\tau_m`$ and a time-step study on grid $`h_n`$ add up to the error of the shared run $`(h_n, \tau_m)`$ (their Eq. 10); `matched_time_refinement_ratio` gives $`r_t = r_x^{p/q}`$, which reduces both terms by the same factor when space and time are refined together (Eq. 5.35). `combine_numerical_uncertainties` adds the contributions,

```math
U_N = |U_S| + |U_T| + |U_I|,
```

as Oberkampf & Roy (2010, Eq. 13.24) and NIST IR 8298 (Eq. 14) recommend because the contributions cannot be assumed independent; the root-sum-square of Stern et al. (2001) is available with `method="rss"` and is never larger. Roache (2009, Sec. 5.10.2) likewise adds directional GCI contributions, and Eça et al. (2019, Sec. 4.4) show with manufactured solutions that iterative and discretization errors are not independent, so the root-sum-square is not conservative while the sum is. All contributions must share units and coverage. The iterative contribution can be estimated without a solution converged to machine accuracy from four or more runs that differ only in the convergence criterion $`\varepsilon`$ applied at each time step: `iterative_error_estimate` fits $`\phi = \phi_o + \alpha \exp(H(\varepsilon)\beta)`$ with $`H = \ln\varepsilon`$ or $`H = -1/\varepsilon^{p}`$, $`0.1 \le p \le 3`$, and keeps the form with the smaller standard deviation (Eça et al., 2019, Eq. 3). Celik et al. (2006) found in practice that the safer route is to make the time-step error small first, checked on the finest grid, and then to run the grid study at that time step.

**Whole cases.** `grid_study` and `combusta grid` apply this to every cycle metric of runs that differ in cell size, time step, or both, and give the uncertainty of the finest run. Three runs use the GCI with the formal order as upper limit (default 2), four or more the least-squares procedure. The runs form one of these studies:

- Only the cell size or only the time step varies.
- A grid study at the smallest time step and a time-step study on the finest grid share the finest run. Their uncertainties are added, $`U = |U_S| + |U_T|`$.
- Cell size and time step are refined together, $`\Delta t \propto h^k`$, for example at a constant Courant number. The error $`g_x h^p + g_t \Delta t^q`$ is then a power series of $`h`$ alone. One study in $`h`$ covers both terms without separating them; the formal order in $`h`$ is $`\min(p_f, k\,q_f)`$. The time steps may deviate from the power law by 5 % (a heuristic).

Other combinations are rejected, because Eça et al. (2019) give no uncertainty for the general fit. A diverging metric gets no uncertainty. This includes three runs whose oscillation grows under refinement, $`R \le -1`$, for which Stern et al. (2006, Eq. 19) state that errors and uncertainties cannot be estimated; `compute_gci` itself reports such a triplet as oscillatory. A metric that is identical in all runs (relative spread below $`10^{-6}`$, a heuristic) gets no uncertainty either, because a value of 0 would claim an exact result.

## 8. Validation: ASME V&V 20

A simulation result $`S`$ is compared with an experimental value $`D`$ (ASME V&V 20-2009):

```math
E = S - D,
\qquad
u_\mathrm{val} = \sqrt{u_\mathrm{num}^2 + u_\mathrm{input}^2 + u_D^2},
\qquad
\delta_\mathrm{model} \in \left[E - k\,u_\mathrm{val},\; E + k\,u_\mathrm{val}\right]
```

If $`|E| \le k\,u_\mathrm{val}`$, the model error cannot be distinguished from the validation uncertainty. The three standard uncertainties are built as follows:

```math
u_\mathrm{num} = \frac{U_\mathrm{num}}{k_\mathrm{GCI}},
\qquad
u_\mathrm{input} = \sqrt{\sum_i \left(\frac{\partial S}{\partial X_i}\,u_{X_i}\right)^2},
\quad
\frac{\partial S}{\partial X_i} \approx \frac{S(X_i + \Delta X_i) - S(X_i - \Delta X_i)}{2\,\Delta X_i},
\qquad
u_D = \sqrt{\frac{s^2}{n} + u_B^2}
```

$`u_D`$ combines the Type A uncertainty of a mean of $`n`$ repeated measurements with a Type B (systematic) contribution (JCGM 100:2008). The default $`k_\mathrm{GCI} = 1.15`$ follows the range summarized in NIST IR 8298 for V&V 20 (about 2 for a Gaussian error distribution, 1.1–1.15 for a shifted one); it is a user choice and should be reported.

**Validation of two cases.** `validate_cases` and `combusta validate` apply this to every cycle metric with

```math
u_\mathrm{val}^2 = \left(\frac{U_\mathrm{num}}{k_\mathrm{GCI}}\right)^2 + \sum_i (c_i u_i)^2 + u_B^2 + u(\bar x)^2
```

where $`c_i u_i`$ are the systematic errors of the pressure measurement and of the other analysis inputs described below, $`u_B`$ a further systematic uncertainty (fuel flow, exhaust-gas analysis), and $`u(\bar x)`$ the uncertainty of the mean of the measured cycles: corrected for their correlation if the cycles are recorded (Section 15), and $`s/\sqrt{n}`$ for a stated standard deviation $`s`$ of $`n`$ cycles. Four rules keep the result honest. The sample noise of the pressure signal is not added, because the measured cycle-to-cycle scatter already contains it (JCGM 100:2008, Sec. 4.3.10). An estimated thermal-shock correction is added to $`D`$, because its residual uncertainty belongs to the corrected value (Sec. 3.2.4). A part that was not stated is not taken as zero: the metric gets no verdict; the inputs of the heat-release analysis are an exception, the report names those that were taken as exact. And $`u_\mathrm{input}`$ is not evaluated, so the interval contains the model error together with the effect of input errors; the report says so.

**Several operating points.** `validation_sweep` and `combusta validate-sweep` validate the points $`i = 1 \ldots n`$ of a sweep one by one and evaluate two linear functions $`\sum_i w_i E_i`$ of the errors: the mean, $`w_i = 1/n`$, and the slope of the least-squares line over the varied quantity $`x`$, $`w_i = (x_i - \bar x)/\sum_j (x_j - \bar x)^2`$, which needs three different values of $`x`$. Their standard uncertainty is

```math
u^2\Big(\sum_i w_i E_i\Big) = \sum_s \Big(\sum_i w_i c_{i,s} u_s\Big)^2 + \sum_{b} \Big(\sum_i |w_i|\,u_{i,b}\Big)^2 + \sum_i w_i^2\, u^2(\bar x_i)
```

The first sum contains the errors of the pressure measurement and of the other analysis inputs, with their signs. One transducer and one engine measure all points, so each is one error of the whole sweep, and more points do not reduce it (JCGM 100:2008, Sec. 5.2). A pegging offset, for example, shifts the peak pressure at all points equally: it is fully contained in the mean and cancels in the slope. Sources that differ from point to point can be named; their terms are then added as squares. The second sum contains the numerical uncertainty and $`u_B`$, whose correlation between the points is not known. For these the sum of the absolute values is used, the largest standard uncertainty that any correlation can give, so the total is cautious and not a best estimate. The third sum is the cycle-to-cycle scatter, which is independent between the points.

The slope describes the given points. It does not show that the errors lie on a line; the report gives the largest distance from it. The uncertainty of $`x`$ is neglected. If the measured load is chosen as $`x`$, an error of $`D`$ moves $`x`$ and $`E`$ of the same point together, which alone gives the errors of the work metrics a slope. There is no verdict for the sweep as a whole: the verdicts of points and metrics share errors, and the method for a joint assessment, ASME VVUQ 20.1 (*Multivariate Metric for Validation*), is not implemented.

**Pressure-measurement uncertainty.** The systematic part of $`u_D`$ for pressure-derived metrics comes from the measurement chain. Crank-angle phasing and transducer sensitivity are among the main sources of IMEP error (Brunt & Emtage, 1996), and piezoelectric transducers need absolute referencing, or pegging (Randolph, 1990). `pressure_measurement_uncertainty` models the measured trace as

```math
p_\mathrm{meas}(\theta) = (1 + \varepsilon_g)\,p(\theta + \delta_\theta) + \Delta p_0 + n(\theta)
```

with independent, normally distributed TDC phasing error $`\delta_\theta`$, gain error $`\varepsilon_g`$, pegging offset $`\Delta p_0`$, and sample noise $`n`$. The budget gives each systematic contribution $`|c_i u_i| = |y(x_i = u_i) - y(x_i = -u_i)|/2`$ and their root-sum-square (JCGM 100:2008); a Monte Carlo propagation of all four sources (JCGM 101:2008) checks linearity and adds noise. Its standard deviation is reported with the standard error $`u_\mathrm{MC}/\sqrt{2(M-1)}`$; the number of trials is too small for the coverage intervals of JCGM 101, so none are given. Two exact properties serve as tests: a pegging offset leaves gross IMEP integrated from BDC to BDC unchanged, and $`d\,\mathrm{IMEP}/d\delta_\theta = V_d^{-1}\int (dp/d\theta)(dV/d\theta)\,d\theta`$. Encoder resolution and errors of bore, stroke, and connecting rod are not modeled.

**Uncertainty of the other analysis inputs.** The heat release and the burn angles also depend on the compression ratio $`r_c`$, the wall heat loss, the wall temperature, the trapped mass, and $`\lambda`$. `AnalysisInputUncertainty` states their standard uncertainties; they are propagated like the pressure errors and enter the same sum. Peak pressure, IMEP, and efficiency do not depend on them: an error of $`r_c`$ adds the constant $`V_d/(r_c' - 1) - V_d/(r_c - 1)`$ to the volume, and $`\oint p\,dV`$ stays the same. Changes of a manufactured hydrogen cycle ($`\lambda = 2`$, $`r_c = 12`$, Hohenberg correlation, 155 J wall loss and 832 J heat release):

| Input | Change | Heat release | CA50 | CA90 |
| :--- | ---: | ---: | ---: | ---: |
| Wall heat loss | +30 % | +5.0 % | +0.32° | +1.31° |
| Compression ratio | +0.2 | −0.2 % | +0.35° | +0.92° |
| Trapped mass | +5 % | −1.7 % | +0.04° | +0.10° |
| Wall temperature | +50 K | −0.8 % | −0.02° | −0.15° |
| $`\lambda`$, trapped mass stated | +5 % | +0.4 % | +0.01° | +0.08° |
| $`\lambda`$, trapped mass from the flows | +5 % | −1.4 % | +0.04° | +0.18° |

A trapped mass that was computed from the flows (`trapped_mass_kg = "from_flows"`) is a function of $`\lambda`$ and the fuel mass, $`m = m_f\,[1 + \lambda (A/F)_s (1 + \omega)]/[(1 - y_\mathrm{EGR})(1 - y_\mathrm{res})]`$, and is computed again for every error of $`\lambda`$. The sensitivity to $`\lambda`$ is then the sum of the direct one and the one through the mass (JCGM 100:2008, Sec. 5.1.3), which here have opposite signs. The uncertainty of the trapped mass stands for all other errors in it.

The inputs count as independent of each other (JCGM 100:2008, Sec. 5.1). A factor on the wall loss that was calibrated with the same trapped mass and wall temperature (Section 4) is not: in this cycle, independent treatment of a 3 % trapped-mass error gave an uncertainty of the heat release of 13 J where the calibration removes the error, and an uncertainty of CA50 and CA90 that was 19 % and 16 % too small. The pegging of a recording with a polytropic exponent uses $`r_c`$ and is not repeated; for $`r_c + 0.2`$ this changed the level by less than 1 kPa and the effect on CA50 and CA90 by up to 8 %, but the effect on the heat release from −0.2 % to between −0.1 % and −0.3 %.

**Thermal shock.** Flame contact deforms the diaphragm of a piezoelectric transducer within each cycle, so the transducer reads low from combustion into the exhaust stroke. In a spark-ignition engine the resulting gross-IMEP error was −2 % to −5 % for a Kistler 6125A and −7 % to −20 % for a Kistler 6123 (Rai et al., 1999). Rai et al. correlate the error of 300-cycle averages with peak pressure and speed,

```math
\mathrm{IMEP}_\mathrm{corr} = \mathrm{IMEP}_\mathrm{meas} + F\,p_\mathrm{max} + O,
\qquad
F = f_2 n^2 + f_1 n + f_0,
\qquad
O = o_1 n,
\qquad
n = N / 1000
```

(IMEP and $`p_\mathrm{max}`$ in bar, $`N`$ in rev/min), with residuals of −1.5 % to +1.4 % (6123) and −0.4 % to +0.8 % (6125A) after correction. `PressureMeasurementUncertainty(thermal_shock=RAI_1999_KISTLER_6125A)` reports this correction for the gross-work metrics without applying it, and adds the residual as a rectangular source, $`u = (r_\mathrm{high} - r_\mathrm{low})/\sqrt{12}`$ (JCGM 100:2008, 4.3.7). The coefficients belong to one engine (1000–5000 rpm, peak pressure up to about 65 bar); for the same transducer type in another spark-ignition engine, Lee et al. (2005, Fig. 17) estimated IMEP errors about 30 % smaller than the correlation gives at 2000 rpm. Another engine or transducer needs its own calibration against a water-cooled reference transducer. When the diaphragm surface temperature is measured, `thermal_shock_pressure_error` gives the crank-angle-resolved error of Lee et al. (2005, Eq. 3),

```math
\Delta p = -\sqrt{A\,\Delta T^2 + B\,\Delta T},
```

with $`\Delta T`$ the rise above the cycle minimum and $`A = 62.7`$ kPa²/K², $`B = 3.5`$ kPa²/K fitted for an uncooled Kistler 6125A in a diesel engine; the corrected trace $`p_\mathrm{meas} - \Delta p`$ then serves every metric.

## 9. Case comparison

For a metric with values $`\phi_a`$ (baseline) and $`\phi_b`$ and expanded numerical uncertainties $`U_a`$, $`U_b`$:

```math
\Delta = \phi_b - \phi_a,
\qquad
U_\Delta = \sqrt{U_a^2 + U_b^2},
\qquad
\text{significant if } |\Delta| > U_\Delta
```

Combining in quadrature assumes independent numerical errors. Designs meshed with the same strategy usually have positively correlated errors, which makes the test conservative.

**Measured cases.** `combusta compare --measurement` adds the errors of the pressure measurement and of the other analysis inputs (Section 8). With $`s_{a,i}`$ the standard uncertainty of a metric of case $`a`$ from error source $`i`$, carrying the sign of the sensitivity, and the coverage factor $`k`$ (default 2):

```math
U_\Delta^2 = U_a^2 + U_b^2 + k^2\left[\sum_{i\,\text{shared}} (s_{b,i} - s_{a,i})^2 + \sum_{i\,\text{independent}} \left(s_{a,i}^2 + s_{b,i}^2\right)\right]
```

A source is shared when the same error acts on both cases, for example the gain of one transducer that recorded both (fully correlated inputs, JCGM 100:2008, Sec. 5.2). It then largely cancels in the difference. By default all sources are independent, and noise always is. The choice can decide the result: for two manufactured cycles with 0.1° TDC, 5 kPa offset, 1 % gain, and 1 kPa noise uncertainty, $`U_\Delta`$ of the gross IMEP is 0.26 bar with independent and 0.004 bar with shared errors. Share a source only if the instrument and its setting did not change between the recordings. The error of the compression ratio is shared by cases of one engine, but not by two pistons; the error of a wall-loss correlation is the same only as far as the correlation misses both cases by the same factor.

**Matched conditions.** Configurations with different burn rates reach different combustion phasing at the same spark timing. `compare_matched` therefore compares spark-timing sweeps either at a common CA50, interpolating every metric with a monotone cubic Hermite interpolant (PCHIP; Fritsch & Carlson, 1980) without extrapolation, or at each configuration's MBT timing. MBT is the vertex of a least-squares parabola $`y = a + b\,\theta + c\,\theta^2`$ fitted to gross IMEP around the sweep maximum, with first-order uncertainty from the coefficient covariance $`\boldsymbol{\Sigma} = s^2(\mathbf{X}^\mathsf{T}\mathbf{X})^{-1}`$ (JCGM 100:2008):

```math
\theta_\mathrm{MBT} = -\frac{b}{2c},
\qquad
u^2(\theta_\mathrm{MBT}) = \mathbf{g}^\mathsf{T}\boldsymbol{\Sigma}\,\mathbf{g},
\qquad
\mathbf{g} = \left(0,\ -\frac{1}{2c},\ \frac{b}{2c^2}\right)
```

Defining MBT on gross IMEP assumes friction and pumping work do not change with spark timing. An unbracketed maximum (knock- or pre-ignition-limited sweeps) is reported as an error instead of being extrapolated. Because every metric is interpolated to the fitted timing, the timing uncertainty carries over to first order (JCGM 100:2008, Sec. 5.1),

```math
u_\theta(y) = \left|\frac{\mathrm{d}y}{\mathrm{d}\theta_s}\right|_{\theta_\mathrm{MBT}} u(\theta_\mathrm{MBT}),
\qquad
U_\theta = t_{0.975}(n - 3)\,u_\theta,
\qquad
U^2 = U_\mathrm{num}^2 + U_\theta^2,
```

with the slope taken from the PCHIP interpolant and the Student factor for the $`n - 3`$ residual degrees of freedom of the fit (JCGM 100:2008, Annex G; 4.30 for five fit points). The two 95 % contributions are combined in quadrature as independent errors, the same assumption the comparison already makes between cases. Gross IMEP itself has nearly zero slope at its maximum and gains little; phasing metrics such as CA50 gain most. A three-point fit has no residual variance, and nothing is propagated.

**Measured sweeps.** `combusta matched --measurement` adds the errors of the pressure measurement and of the other analysis inputs (Section 8). They act twice: they change the metrics of every case, and they move the matched point, because CA50 and the fitted MBT timing come from the same analysis. An error of the compression ratio, for example, leaves the peak pressure of every case unchanged but shifts CA50, and with it the peak pressure at matched CA50. Let $`x_j`$ and $`y_j`$ be the control variable (CA50 or spark timing) and a metric of case $`j`$, $`s^x_{j,i}`$ and $`s^y_{j,i}`$ their signed standard uncertainties from source $`i`$, and $`P(x^*;\ \mathbf{x}, \mathbf{y})`$ the interpolant at the target $`x^*`$. The contribution of a systematic source is the central difference

```math
s_i = \tfrac{1}{2}\left[P\left(x^*_+;\ \mathbf{x} + \mathbf{s}^x_i,\ \mathbf{y} + \mathbf{s}^y_i\right) - P\left(x^*_-;\ \mathbf{x} - \mathbf{s}^x_i,\ \mathbf{y} - \mathbf{s}^y_i\right)\right]
\approx s^y_i - \frac{\mathrm{d}y}{\mathrm{d}x}\,s^x_i + \frac{\mathrm{d}y}{\mathrm{d}x}\,s^*_i,
```

where $`x^*_\pm`$ is the fixed target CA50 ($`s^*_i = 0`$) or the MBT timing fitted again to the disturbed IMEP. The $`s_i`$ enter $`U_\Delta`$ as in the comparison of single cases, with the numerical and the MBT-timing part added in quadrature.

- A systematic error is one error of the whole sweep: one transducer, one TDC setting, one pegging procedure, one engine geometry. `--shared-errors` names those that are also common to all measured configurations.
- Noise is independent between the cases. Its variance is the sum over the cases of the variance of $`P`$ when only that case is disturbed, using the joint samples of $`x_j`$ and $`y_j`$. At MBT it acts at a fixed timing, because the scatter it causes in the fit is already part of $`u(\theta_\mathrm{MBT})`$; in a three-point fit, which has no such estimate, it moves the timing as well.
- The error of a metric that does not come from the pressure, such as an emission index, is not known here, nor is that of the peak pressure without a `[measurement]` table. The shift of the matched point enlarges a stated uncertainty of such a metric but does not replace a missing one. The spark timing is taken as exact; at matched CA50 the shift is its whole uncertainty.

The shift can be the larger effect. In two manufactured hydrogen sweeps a TDC error of 0.2° changes the peak pressure of each case by less than 0.004 bar, but the peak pressure at matched CA50 by 0.3 bar, because CA50 moves by 0.12° to 0.31°. With 0.2° TDC, 4 kPa offset, and 1 % gain uncertainty, $`U_\Delta`$ of the gross IMEP at matched CA50 is 0.37 bar with independent and 0.007 bar with shared errors.

## 10. Pre-chamber two-volume analysis

The pre-chamber (constant volume $`V_{pc}`$) and the main chamber ($`V_{mc}(\theta)`$) are two single-zone open systems connected by the orifices (pre-chamber jet ignition systems are reviewed by Toulson et al., 2010). The orifice mass flow is quasi-steady isentropic flow through a restriction with discharge coefficient $`C_D`$ and total area $`A`$, from the zone with the higher pressure (stagnation state $`p_0, T_0`$) to the other ($`p_T`$) (Heywood, 2018, App. C):

```math
\dot m = \frac{C_D A\,p_0}{\sqrt{R T_0}}\left(\frac{p_T}{p_0}\right)^{1/\gamma}\sqrt{\frac{2\gamma}{\gamma-1}\left[1-\left(\frac{p_T}{p_0}\right)^{(\gamma-1)/\gamma}\right]},
\qquad
\frac{p_T}{p_0} \ge \left(\frac{2}{\gamma+1}\right)^{\gamma/(\gamma-1)}
```

Below the critical pressure ratio the flow is choked and the ratio is replaced by its critical value. For each zone with net inflow $`dm`$ carrying the specific enthalpy $`h_f`$ of the zone it leaves, the First Law with $`pV = mRT`$, $`dU = m c_v\,dT + u\,dm`$ gives the apparent heat release

```math
dQ = \frac{V\,dp}{\gamma - 1} + \frac{\gamma\,p\,dV}{\gamma - 1} + \left(u - c_v T - h_f\right)dm
```

For outflow the bracket equals $`-c_p T`$, and a rigid adiabatic zone then follows isentropic blowdown, $`dp/p = \gamma\,dm/m`$ (checked in the tests). Zone masses come from exported zone masses or temperatures; otherwise the pre-chamber mass is integrated with the orifice model from a uniform initial temperature and the trapped mass. When masses are exported, `estimate_discharge_coefficient` fits the effective $`C_D`$ that maps the orifice model onto the exported mass exchange. Reported metrics are the peak and minimum pressure difference, jet start and end (zero crossings of $`\Delta p`$ around its maximum), jet mass and peak jet flow, the choked share of the jet, the heat release of each volume and the pre-chamber share, and the burn fractions of both volumes.

With a burned-gas mixture (the default in reports when `lambda_air` is given), each volume is a mixture of unburned charge and complete-combustion products with burned mass fraction $`y`$, and $`c_v`$, $`R`$, $`\gamma`$ and the absolute energy $`u`$ are blended by $`y`$ as in Section 3. The flow carries the enthalpy $`h_f`$ and burned fraction $`y_f`$ of the zone it leaves. With $`dU = u\,dm + m c_v\,dT + m(u_b - u_u)\,dy`$ and $`pV = mRT`$, the First Law of each volume becomes

```math
L \equiv \frac{V\,dp}{\gamma - 1} + \frac{\gamma\,p\,dV}{\gamma - 1} + \left(u - c_v T - h_f\right)dm + \delta Q_{ht} = m D\,dy,
\qquad
D = u_u(T) - u_b(T) + c_v T\,\frac{R_b - R_u}{R}
```

The burned mass changes by inflow and by combustion, $`m\,dy = (y_f - y)\,dm + m\,d\xi`$, so the chemical heat release at 298.15 K, $`dQ_{ch} = m\,\Delta h_c\,d\xi`$, is

```math
dQ_{ch} = \frac{\Delta h_c}{D}\,L - \Delta h_c\,(y_f - y)\,dm
```

The second term keeps burned gas brought in by the jet from being counted as heat release of the receiving volume. $`y`$ follows from $`dy = L/(mD)`$, integrated from $`y = 0`$ in both volumes and found by fixed-point iteration, since the properties (and, without exported masses, the zone masses) depend on it. These relations follow from the First Law and the ideal-gas law; they extend the composition factor of Section 3 to open zones (derived for Combusta). In this form both volumes share one charge (a passive or homogeneously fuelled pre-chamber), and residual gas at the first crank angle counts as unburned charge. On a manufactured hydrogen cycle at $`\lambda = 2`$ with burned gas in the jet, the frozen unburned-charge model (`burned_mixture=None`, or `variable_composition=False` in reports) misses the heat release of the main chamber by about 6 % and that of the pre-chamber by 2–6 %, depending on the mass source; the composition model recovers it within 0.02 % from exported masses or temperatures and within 0.2 % with the orifice model.

**Pre-chamber with its own fuel supply.** An active pre-chamber is richer than the main chamber, and its mixture changes while the main charge flows in. With a `[pre_chamber.injection]` table, `analyze_fuelled_pre_chamber` describes each volume by four constituents instead of $`y`$: main charge and its products ($`a,u`$; $`a,b`$), and vapour of the injected fuel and its products ($`f,u`$; $`f,b`$). The products of the injected fuel are counted as the CO₂ and H₂O it forms minus the oxygen it takes from the main charge. For $`\lambda \ge 1`$ complete combustion is linear in both masses, so this split is exact. With the mass fractions $`Y_j`$, all mass-specific properties mix linearly, and the First Law of a volume becomes

```math
\frac{V\,dp}{\gamma - 1} + \frac{\gamma\,p\,dV}{\gamma - 1} + \sum_j e_j\,dm_j - h_f\,dm - h_\mathrm{inj}\,dm_\mathrm{inj} + \delta Q_{ht} = m D\,d\xi,
\qquad
e_j = u_j(T) - c_v T\,\frac{R_j}{R}
```

$`dm_j`$ is the mass of constituent $`j`$ that the flow and the injection bring in. Both fuels burn in the proportion in which the unburned gas holds them, $`\sigma = Y_{f,u}/(Y_{a,u} + Y_{f,u})`$:

```math
D = (1 - \sigma)(e_{a,u} - e_{a,b}) + \sigma\,(e_{f,u} - e_{f,b}),
\qquad
dQ_{ch} = m\left[(1 - \sigma)\,\Delta h_a + \sigma\,\Delta h_f\right]d\xi
```

Without injected fuel, these are the relations above. The fuel enters at a constant rate; its enthalpy $`h_\mathrm{inj}`$ is that of the vapour at the stated temperature minus the latent heat, and a liquid is assumed to evaporate at once. A fuel without gas data in Combusta gets the specific heat of air; for methanol, whose data are known, this lowers the pre-chamber heat release by 2 %.

λ of a volume follows from its fuel and air, burned or not. The stated `lambda_air` is that of the whole engine, as an exhaust-gas analysis gives it, with the fuel of both volumes. The main charge is therefore leaner. With the trapped mass $`m`$, its burned-gas fraction $`y_r`$, the humidity $`\omega`$, and the injected mass $`m_{f,p}`$, the main fuel mass and its air-excess ratio are

```math
m_{f,a} = \frac{m(1 - y_r) - m_{f,p}\left[1 + \lambda(1 + \omega)(A/F)_{s,p}\right]}{1 + \lambda(1 + \omega)(A/F)_{s,a}},
\qquad
\lambda_a = \lambda\,\frac{m_{f,a}(A/F)_{s,a} + m_{f,p}(A/F)_{s,p}}{m_{f,a}(A/F)_{s,a}}
```

The relations are derived for Combusta. A separate forward model, which integrates the absolute energy and the species masses of both volumes, returns the pre-chamber heat release within 0.03 % from zone masses or temperatures and within 0.15 % from the orifice model, and the main-chamber heat release within 0.01 %. Limits: each volume is mixed uniformly, so a rich cloud near the spark plug is not resolved. The pre-chamber may be rich before ignition, but an error is raised if more than 5 % of its mass (a heuristic that leaves room for noise) burns in a rich mixture, because the products then contain CO and H₂. The [comparison with a measured engine](validation.md#heat-release-in-the-pre-chamber) shows the size of the effect.

**Wall heat loss.** Exported losses of the two volumes have priority. Without them, the main chamber uses the correlation of the case ([Section 4](#4-wall-heat-transfer)) with its own temperature, pressure, and volume. The Woschni and Hohenberg correlations do not fit the pre-chamber, because they take the gas velocity from the piston speed. A pre-chamber form with the orifice velocity and the turbulent kinetic energy exists (Bardis et al., 2018; Macián et al., 2021, Eq. 14 and 15), but it needs a turbulence model and three constants, whose values the second paper does not state; the full text of the first was not available. The size of the pre-chamber loss is therefore an input, the fraction $`\varphi`$ of the gross heat release over the analysis window:

```math
\int \frac{dQ_{w,pc}}{d\theta}\,d\theta = \varphi \int \frac{dQ_{ch,pc}}{d\theta}\,d\theta,
\qquad
\frac{dQ_{w,pc}}{d\theta} \propto p^{0.8}\,T^{-0.53}\,(T - T_w)
```

Its course follows the gas state with the exponents that Woschni (1967) uses for cylinders and Macián et al. (2021) for pre-chambers; the gas velocity is taken as constant, which is a simplification of Combusta. Both losses depend on the result, so the analysis is repeated until they agree. On manufactured hydrogen cycles that lose 17 to 20 % of the heat release in each volume, both heat releases are recovered within 0.02 % from exported masses or temperatures and within 0.04 % with the orifice model. Without the losses, each heat release is 19 to 21 % too low and its CA50 0.6 to 1.0° too early. With fuel injected into the pre-chamber the losses are found in the same way. On a methanol cycle with such an injection, from the separate forward model above but with these losses, both heat releases are recovered within 0.03 %, with zone temperatures and with the orifice model.

The pre-chamber share changes mainly if the two volumes lose different fractions. On the cycle with 20 % loss, a stated fraction of 10 % or 30 % instead gives a pre-chamber heat release that is 12 % too low or 15 % too high. The course of the loss affects the timing. A wall 200 K colder moves the pre-chamber CA50 by 0.05°, a loss that is proportional to the heat release by 0.6°, and both change the heat release by less than 0.4 %. The pressure difference and the start and end of the jet follow from the two pressures and do not depend on the loss.

**Offset between the two pressure traces.** Without exported masses, the mass exchange follows from a small difference of two large pressures, so a constant offset $`\delta`$ between the traces matters. `estimate_pressure_offset` finds it from the compression stroke. Before combustion the pre-chamber is a rigid volume that fills through the orifices, and its pressure rise fixes the inflow without using the pressure difference:

```math
\dot m = \frac{V_{pc}}{\gamma R T_{mc}}\,\frac{dp_{pc}}{dt},
\qquad
p_{pc} - p_{mc} = \delta + \Delta p_m(\dot m; C_D)
```

$`\Delta p_m`$ is the pressure difference with which the orifice model passes $`\dot m`$. A least-squares fit over a window between intake valve closing and ignition gives $`\delta`$ and the effective $`C_D`$; the declared $`C_D`$ is not used. Fuel injected into the pre-chamber raises its pressure without a flow through the orifices and cools it by evaporation, so the window must end before the injection starts; on manufactured cycles, windows that contain the injection or follow it gave a false offset of 30 to 550 mbar. The derivation is Combusta's own; it neglects wall heat transfer in the pre-chamber. On manufactured hydrogen cycles $`C_D`$ is found within 1 % and the offset within 20 Pa for pressure differences below 1 bar. In two measured recordings with differences of up to 7 bar, one $`C_D`$ describes the whole compression ([comparison](https://alpztel.github.io/combusta/validation/#flow-into-the-pre-chamber)). An offset of 200 Pa changed the pre-chamber heat release by 43 % there; after the correction the error was 2.4 %.

## 11. Auto-ignition

Arrhenius-type ignition delay with pressure in bar (Wolfer, 1938; Assanis et al., 2003):

```math
\tau_{id} = A\,\phi^{-k}\,P^{-n}\exp\!\left(\frac{T_a}{T}\right)
```

Hardenberg and Hase (1979), in crank-angle degrees, with $`E_A = 618\,840/(\mathrm{CN} + 25)`$ J/mol and $`P`$ in bar (Heywood, 2018, Eq. 10.37):

```math
\tau_{id} = \left(0.36 + 0.22\,\bar S_p\right)\exp\!\left[E_A\left(\frac{1}{R_u T} - \frac{1}{17\,190}\right)\left(\frac{21.2}{P - 12.4}\right)^{0.63}\right]
```

The correlation is singular at 12.4 bar; this is a validity limit of the fit, not a physical ignition limit. Under varying conditions, ignition occurs when the Livengood-Wu (1955) integral reaches unity:

```math
I(\theta) = \int_{\theta_\mathrm{SOI}}^{\theta} \frac{d\theta'}{6N\,\tau_{id}\big(P(\theta'), T(\theta')\big)},
\qquad
I(\theta_\mathrm{SOC}) = 1
```

## 12. Second-Law analysis

The dead state $`(P_0, T_0)`$ follows the ISO 2533 atmosphere at the flight altitude. Thermomechanical exergy of the charge, with $`s - s_0 = s^\circ(T) - s^\circ(T_0) - R\ln(P/P_0)`$:

```math
E_{tm} = m\left[(u - u_0) + P_0\,(v - v_0) - T_0\,(s - s_0)\right]
```

Fuel chemical exergy uses the Kotas (1995) factor for liquid fuels with mass ratios $`h/c`$, $`o/c`$, $`s/c`$:

```math
\varphi = \frac{e_\mathrm{ch}}{Q_\mathrm{LHV}} = 1.0401 + 0.1728\,\frac{h}{c} + 0.0432\,\frac{o}{c} + 0.2169\,\frac{s}{c}\left(1 - 2.0628\,\frac{h}{c}\right)
```

Treating combustion as heat release at the gas temperature, the exergy transfer rates and the destruction rate from entropy generation (Gouy-Stodola, $`dE_d = T_0\,dS_\mathrm{gen}`$) are (Rakopoulos & Giakoumis, 2006; Caton, 2000):

```math
\frac{dE_W}{d\theta} = (P - P_0)\frac{dV}{d\theta},
\qquad
\frac{dE_Q}{d\theta} = \left(1 - \frac{T_0}{T_w}\right)\frac{dQ_w}{d\theta},
\qquad
\frac{dE_\mathrm{in}}{d\theta} = \varphi\,\frac{dQ_g}{d\theta}
```

```math
\frac{dE_d}{d\theta} = \left(\varphi - 1 + \frac{T_0}{T}\right)\frac{dQ_g}{d\theta} + T_0\left(\frac{1}{T_w} - \frac{1}{T}\right)\frac{dQ_w}{d\theta}
```

Because $`dE_d`$ is computed from entropy generation, the balance

```math
\varepsilon_E = \int\left(\frac{dE_\mathrm{in}}{d\theta} - \frac{dE_W}{d\theta} - \frac{dE_Q}{d\theta} - \frac{dE_d}{d\theta}\right)d\theta - \Delta E_{tm}
```

is an independent check: it vanishes, to discretization error, only when pressure, temperature, and heat-release inputs satisfy the First Law with the chosen gas model. The cycle budget also reports the fuel exergy not released as heat, $`m_f\,\varphi\,Q_\mathrm{LHV} - \varphi\int dQ_g`$.

**Charge that burns.** The equations above treat combustion as heat supplied to a gas of constant composition. For a premixed gaseous fuel, `compute_reacting_exergy_rates` follows the change from unburned to burned gas instead. Both gases share $`T`$ and $`P`$ as in Section 3, and $`x`$ follows from the chemical heat release, $`dQ_{ch} = m\,\Delta h_c\,dx`$. With absolute energies and entropies and $`\Delta g = g_u - g_b`$, $`g = h - Ts`$, the First and Second Law give

```math
m\,\Delta g(T_0, P_0)\,dx = (P - P_0)\,dV + \left(1 - \frac{T_0}{T_w}\right)dQ_w + dE_{tm} + dE_d
```

```math
dE_d = T_0\left[\frac{m\,\Delta g(T, P)}{T}\,dx + \left(\frac{1}{T_w} - \frac{1}{T}\right)dQ_w\right]
```

The dead state of $`E_{tm}`$ has the current composition. The second equation comes from the Gibbs relation of the charge and does not use the balance, so the closure check stays independent. With equal heat capacities and gas constants of both gases it reduces to the equation for constant composition with $`\varphi = \Delta g(T_0, P_0)/\Delta h_c`$. The derivation is Combusta's own.

$`\Delta g(T_0, P_0)`$ is the exergy of turning the premixed charge into its products with water as vapour. For hydrogen at $`\lambda = 2`$ it gives $`\varphi = 0.937`$, less than the 0.985 of pure hydrogen, because mixing with air has already destroyed exergy and the products still differ from the environment. On manufactured hydrogen and methane cycles the balance closes within 0.02 % of the released exergy. On two ANSYS Forte runs of an open-chamber hydrogen engine the closure error fell from 3.3 % and 2.8 % of the fuel exergy with dry air to 0.04 % and 0.16 %.

## 13. Spray tip penetration

Hiroyasu and Arai (1990), with nozzle diameter $`d_0`$, injection pressure drop $`\Delta P`$, and liquid and gas densities $`\rho_l`$, $`\rho_g`$:

```math
t_b = 28.65\,\frac{\rho_l\,d_0}{\sqrt{\rho_g\,\Delta P}},
\qquad
S(t) =
\begin{cases}
c_\mathrm{pre}\sqrt{2\Delta P/\rho_l}\;t, & t < t_b\\[4pt]
2.95\left(\Delta P/\rho_g\right)^{1/4}\sqrt{d_0\,t}, & t \ge t_b
\end{cases}
```

with $`c_\mathrm{pre} = 2.95/\sqrt{2 \cdot 28.65} \approx 0.390`$ chosen for continuity at $`t_b`$ (the original paper reports 0.39). Naber and Siebers (1996), with spreading angle $`\theta_s`$, $`\tilde S = S/x^+`$ and $`\tilde t = t/t^+`$:

```math
x^+ = \frac{\sqrt{C_a}\,d_0\sqrt{\rho_l/\rho_g}}{a\tan(\theta_s/2)},
\quad
t^+ = \frac{x^+}{C_v\sqrt{2\Delta P/\rho_l}},
\quad
\tilde t = \frac{\tilde S}{2} + \frac{\tilde S}{4}\sqrt{1 + 16\tilde S^2} + \frac{1}{16}\ln\!\left(4\tilde S + \sqrt{1 + 16\tilde S^2}\right)
```

solved for $`\tilde S`$ by Newton iteration, with $`a = 0.66`$ by default. Pickett et al. (2011) note that $`a`$ was later revised to 0.75 after new measurements of the orifice coefficients, and that a comparison with the variable-profile model below suggests $`a < 0.70`$. Both correlations describe the tip of a non-vaporizing jet; liquid wall wetting in an evaporating spray is governed by the liquid length.

**Liquid length** (Siebers, 1999, Eqs. 3, 8, 11, 12, 17, 18). An idealized spray with uniform profiles, a constant spreading angle, and no velocity slip vaporizes the fuel completely where the fuel-to-ambient mass flow ratio, $`\dot m_f/\dot m_a = 2/(\sqrt{1 + 16\tilde x^2} - 1)`$, has fallen to the value $`B`$ at which the mixture reaches the saturated state:

```math
B = \frac{Z_a(T_s, P_a - P_s)\,P_s\,M_f}{Z_f(T_s, P_s)\,(P_a - P_s)\,M_a}
  = \frac{h_a(T_a, P_a) - h_a(T_s, P_a - P_s)}{h_f(T_s) - h_f(T_f, P_a)},
\qquad
L = \frac{b}{a}\sqrt{\frac{\rho_f}{\rho_a}}\,\frac{\sqrt{C_a}\,d}{\tan(\theta/2)}\sqrt{\left(\frac{2}{B} + 1\right)^2 - 1}
```

$`T_s`$ is the mixture temperature at the liquid length and $`P_s(T_s)`$ the fuel vapour pressure; Eq. (8) is solved for $`T_s`$ by bracketing, since its equation-of-state side rises and its energy side falls with $`T_s`$. The analysis gives $`b = 0.25`$; Siebers recommends $`b = 0.41`$ from a fit to cetane and HMN data (standard deviation 4 %), with $`a = 0.66`$. The liquid length does not depend on the injection pressure. The vaporizing-spray angle can be taken from Siebers' empirical fit (Eq. A2), $`\tan(\theta/2) = c\,[(\rho_a/\rho_f)^{0.19} - 0.0043\sqrt{\rho_f/\rho_a}]`$ with $`c = 0.260`$ for his 246 µm orifice (0.255–0.276 for the others). The law is for single-component fuels; diesel fuel needs a single-component surrogate. Siebers used real-gas (Lee–Kesler) properties. Combusta takes the fuel properties from the user (`FuelVaporizationProperties`: vapour pressure, liquid and vapour enthalpy, optional compressibility) and treats the ambient gas as an ideal-gas NASA mixture unless a compressibility is supplied; the effect of this simplification at diesel pressures has not been quantified. No fuel property data are shipped.

**Variable-profile steady jet** (Musculus and Kattke, as given by Pickett et al., 2011, Eqs. 1–3, 11, 12, A6, A8). Fuel liquid-volume fraction and velocity share the radial profile $`(1 - \xi^\alpha)^2`$ with $`\xi = r/R`$, $`R = \tan(\theta/2)\,x'`$, and $`x' = x + x_0`$ measured from the virtual origin $`x_0 = \sqrt{C_a}\,d_0/(2\tan(\theta/2))`$. Mass and momentum conservation for a steady injection rate give the cross-section average, the centreline value, and the local mixture fraction:

```math
\bar{\bar\chi}_f = \frac{2}{(\tilde\rho - 1)\left[\sqrt{1 + 16\beta\tilde x^2} - 1\right]},
\qquad
\bar\chi_{f,c} = \frac{(\alpha+1)(\alpha+2)}{\alpha^2}\,\bar{\bar\chi}_f,
\qquad
Z = \frac{\rho_f\bar\chi_f}{\rho_f\bar\chi_f + \rho_a(1 - \bar\chi_f)}
```

with $`\tilde\rho = \rho_f/\rho_a`$, $`\beta = 6(\alpha+1)(\alpha+2)/\big((3\alpha+2)(2\alpha+1)\big)`$ ($`\beta = 105/52`$ for the fully developed $`\alpha = 1.5`$), $`\tilde x = x'/x^+`$, and the penetration

```math
x^+ = \tilde\rho^{1/2}\,\frac{\tilde\rho - 1}{\tilde\rho}\,\frac{\sqrt{C_a}\,d_0}{\tan(\theta/2)},
\quad
t^+ = \frac{\tilde\rho - 1}{\tilde\rho}\,\frac{x^+}{\bar{\bar u}_0},
\quad
\tilde t = \frac{\tilde S}{2\beta} + \frac{\tilde S}{4\beta}\sqrt{1 + 16\beta\tilde S^2} + \frac{1}{16\beta^{3/2}}\ln\!\left(4\sqrt\beta\,\tilde S + \sqrt{1 + 16\beta\tilde S^2}\right)
```

which reduces to the Naber–Siebers form for $`\beta = 1`$. The spreading angle $`\theta`$ is that of the outer jet edge. Schlieren-based angles depend on the optical setup, so Pickett et al. (2011) recommend choosing $`\theta`$ such that the model reproduces the measured vapour penetration. The model has no droplet slip and no temperature input, and it applies downstream of the short near-nozzle transition region. The implementation (`steady_jet_mixing`, `variable_profile_penetration`) is verified against numerical quadrature of the profile averages and of the penetration-rate equation (Appendix B, Eq. B2); it has not been compared with measured mixture fractions.

## 14. Standard atmosphere

ISO 2533 troposphere ($`z \le 11`$ km, lapse rate $`L = 6.5`$ K/km) and isothermal lower stratosphere:

```math
T(z) = T_0 - L z,\quad P(z) = P_0\left(\frac{T(z)}{T_0}\right)^{g_0/(R L)};
\qquad
T = 216.65\ \mathrm{K},\quad P(z) = P_{11}\exp\!\left(-\frac{g_0 (z - z_{11})}{R\,T}\right)
```

## 15. Multi-cycle analysis

`MultiCycleTrace` holds consecutive cycles on one crank-angle grid, and `analyze_cycles` evaluates every cycle with the analysis of Sections 3 and 5. A piezoelectric transducer measures pressure changes, so the absolute level of every cycle has to be set ("pegging"). Randolph (1990) reviews nine pegging procedures and compares four of them. Combusta implements these four; each adds a constant offset $`\Delta p_i`$ to cycle $`i`$ and is applied cycle by cycle:

| Function | Procedure (Randolph, 1990) | Assumption |
|---|---|---|
| `peg_to_reference_pressure` | 1: pressure at inlet BDC equals the intake manifold absolute pressure (Randolph averaged IBDC and ±1°, `window_deg=1`) | untuned intake or low speed |
| `peg_to_mean_pressure` | 2: mean pressure over a window, such as the exhaust stroke, equals the exhaust back-pressure (Randolph: 40° after BDC to 40° before TDC) | untuned exhaust or low speed |
| `peg_polytropic(..., polytropic_exponent=n)` | 3: polytropic compression with a fixed exponent | polytropic compression, known $`n`$ |
| `peg_polytropic(..., polytropic_exponent=None)` | 4: polytropic compression, exponent estimated per cycle | polytropic compression |

For the polytropic methods, $`(p_j + \Delta p)\,V_j^{\,n} = C`$ over a window between inlet valve closing and the start of combustion makes the measured pressure linear in $`V^{-n}`$. The offset follows from least squares on the pressure residuals (da Silva et al., 2019, Eq. 5; Zhang & Shen, 2017, Eq. 4):

```math
p_j = -\Delta p + C\,V_j^{-n},
\qquad
\Delta p = \frac{p_2 V_2^{\,n} - p_1 V_1^{\,n}}{V_1^{\,n} - V_2^{\,n}} \ \text{(two samples)}
```

Residuals in pressure match additive measurement noise. A fit of $`p V^n`$ against $`V^n`$ weights the noise by $`V^n`$. With 15 samples between 91° and 49° BTDC and 2 kPa noise, that fit scatters the offset by 1.96 kPa against 1.69 kPa for the pressure residuals.

**Choosing the exponent.** A fixed exponent is only as good as its value, so Combusta gives no default. Randolph reports 1.25–1.35 as the usual range, quoting Hohenberg and Killmann's 1.32 for homogeneous-charge and 1.27 for diesel engines. da Silva et al. (2019) found 1.31–1.33 on a diesel engine. How strongly the pegged level depends on $`n`$ can be seen on a manufactured hydrogen cycle at $`\lambda = 2`$ (adiabatic compression from 1 bar):

- $`n = 1.39`$, close to $`\gamma`$ of the charge, gives zero offset;
- $`n = 1.36`$ shifts the level by 7 kPa (7 % of the intake pressure);
- $`n = 1.33`$ shifts it by 14.5 kPa (15 %).

**Variable exponent.** With `polytropic_exponent=None`, the exponent and the offset are estimated together by nonlinear least squares (Zhang & Shen, 2017, Eq. 12). The offset and $`C`$ are linear for a given $`n`$, so only $`n`$ is searched. Randolph found this variant "considerably worse", and da Silva et al. report its sensitivity to noise. In the manufactured test with 1.5 kPa noise, it scatters the offset 4.4 times more than the true fixed exponent. The estimated exponents are returned for checking.

`peg_single_trace` applies the same procedures to one trace, for example a published mean of many cycles. The offset is linear in the pressure if the exponent is fixed, so the pegged mean trace equals the mean of the pegged cycles.

**Practical guidance.** On his engine, Randolph found IBDC pegging best. For tuned manifolds, where intake or exhaust pressure waves make the reference wrong, he recommends the fixed-exponent polytropic method. In da Silva et al.'s diesel engine, the least-squares method scattered least and the fixed-point method most. Randolph concludes that the choice of procedure matters less than thermal shock of the transducer. Simultaneous correction of TDC and pressure offsets from heat-release integrals (Žvar Baškovič et al., 2017) needs a heat-transfer model and is not implemented.

For each metric with $`N`$ finite cycle values $`x_i`$, the statistics are:

- the mean $`\bar x`$ and the sample standard deviation $`s`$;
- $`\mathrm{COV} = s/\bar x`$ and the lowest normalized value $`\mathrm{LNV} = \min_i x_i/\bar x`$, both for IMEP;
- the 5th, 50th, and 95th percentiles;
- the Type A standard uncertainty of the mean for independent cycles, $`s/\sqrt N`$ (JCGM 100:2008, Sec. 4.2), and the value $`u(\bar x)`$ corrected for their correlation;
- a 95 % interval of the COV, and a test for a drift or a change of level.

**Uncertainty of the mean of correlated cycles.** Consecutive cycles can be linked, for example by residual gas. The autocorrelation at lag $`k`$ is

```math
r_k = \frac{\sum_{i=1}^{N-k} (x_i - \bar x)(x_{i+k} - \bar x)}{\sum_{i=1}^{N} (x_i - \bar x)^2}
```

and gives the effective number of independent cycles and the uncertainty of the mean (Bayley & Hammersley, 1946; Zięba, 2010, Eqs. 12 and 25):

```math
N_\mathrm{eff} = \frac{N}{1 + 2\sum_{k=1}^{K} r_k},
\qquad
u(\bar x) = \sqrt{\frac{\sum_i (x_i - \bar x)^2}{N\,(N_\mathrm{eff} - 1)}}
```

The weight $`1 - k/N`$ of Eq. 12 does not appear, because $`r_k`$ contains it: its numerator has $`N - k`$ terms, its denominator $`N`$. The sum ends before the first $`r_k \le 0`$, the rule that Zięba & Ramza (2011) found most favourable; the sum over all lags is always $`-1/2`$ and says nothing. The rule gives $`N_\mathrm{eff} \le N`$. Cycles that alternate between strong and weak have $`r_1 < 0`$ and a mean that is better known than $`s/\sqrt N`$; they get no credit for it. If a metric is undefined in some cycles, such as the CA50 of a misfire, the sums run over the pairs that exist.

The correction has limits. For AR(1) sequences with $`r_1 = 0.3`$ and 0.6, the interval $`\bar x \pm 2u`$ contains the true mean in 93 % and 89 % of the records of 50 cycles and in 95–96 % of those of 1000 cycles; with $`s/\sqrt N`$ it does so in 83–87 % and 66–69 %. With $`r_1 = 0.9`$ and 50 cycles only about 72 % are reached, because a short record does not contain the slow part of the variation. Reports warn below 10 effective cycles (a heuristic limit). For independent cycles the correction is an estimate too: $`u(\bar x)`$ is larger than $`s/\sqrt N`$ by 2 % (root mean square) for 1000 cycles and by 11 % for 15, and in single short records by much more.

**Drift and load change.** A drift or a change of load also makes $`r_1`$ large, but then the mean describes no single operating point. The test compares the largest cumulative sum of the deviations,

```math
B = \frac{1}{\sigma\sqrt N}\,\max_m \left|\sum_{i=1}^{m} (x_i - \bar x)\right|,
```

with the Kolmogorov distribution, its limit for a long sequence without a change (Ploberger & Krämer, 1992, for uncorrelated errors; the long-run variance extends it to correlated ones). $`\sigma^2 = \overline{e^2}\,N/N_\mathrm{eff}`$ is the long-run variance of the residuals $`e`$ of a straight line or of one level change, whichever fits better. The variance of $`x`$ itself would contain the change and hide it. In short or strongly correlated sequences this limit gives far too small p-values: at $`p < 0.01`$ it reported a change in more than 10 % of some sets of simulated AR(1) sequences without one. A value below 0.01 is therefore replaced by the share of 999 simulated AR(1) sequences of the same length and lag-1 autocorrelation whose $`B`$ is at least as large (parametric bootstrap; Davison & Hinkley, 1997, Chap. 4), with $`r_1`$ corrected for its bias $`-(1 + 4\rho)/N`$ (Kendall & Ord, 1990). With it, at most about 1.5 % of the sequences without a change were reported at any length from 8 to 1000 cycles and any $`\rho`$ up to 0.95. The smallest possible p-value is 0.001, and the random numbers are fixed, so that a report can be repeated.

A change is reported for $`p < 0.01`$ and at least 5 cycles, with its size: in long recordings changes far smaller than the scatter are found too. The test looks for one change. A load that rises and returns, or changes several times, is usually missed, but it lowers $`N_\mathrm{eff}`$, which is reported.

**Interval of the COV.** To first order (delta method), the relative error of the COV is the mean of

```math
\psi_i = \frac{1}{2}\left[\frac{(x_i - \bar x)^2}{s^2} - 1\right] - \frac{x_i - \bar x}{\bar x}
```

Its uncertainty follows from $`\psi_i`$ as that of $`\bar x`$ from $`x_i`$, and the interval is $`\mathrm{COV}\cdot\exp(\pm t\,u_\psi)`$ with Student's $`t`$ for $`N_\mathrm{eff} - 1`$ degrees of freedom. For independent, normally distributed cycles, $`u_\psi^2 = 1/(2N) + \mathrm{COV}^2/N`$. The usual interval from the $`\chi^2`$ distribution assumes both properties; for a log-normal tail of weak cycles it contained the true COV in only 70 % of the simulated records of 200 independent cycles, this one in 91 %. With such a tail it is too narrow in shorter records (86 % for 50 cycles) and for correlated cycles (87 % for 200 cycles with $`r_1`$ of about 0.5).

**Number of cycles.** How many cycles are enough depends on the engine and the metric. da Silva et al. (2019) needed 250–700 cycles for the COV of IMEP of a diesel engine, taking it as stable once it stayed within 3 % of its 1000-cycle value. `cov_convergence` applies that criterion to the recorded cycles. It shows whether the record has settled relative to itself, not whether it is long enough in absolute terms. `CycleStatistics.standard_uncertainty(u_B)` combines $`u(\bar x)`$ with a Type B part such as the pressure-measurement uncertainty of Section 8, giving $`u_D`$ for a validation.

For independent cycles, $`r_1`$ of a long recording is approximately normal with standard deviation $`1/\sqrt N`$; reports name the metrics above $`2/\sqrt N`$.

The metrics of the ensemble-averaged pressure trace are reported as well. Gross IMEP is linear in pressure, so the mean cycle has the mean IMEP; nonlinear metrics such as the peak pressure and the burn angles differ. ISFC and specific emissions need care: the fuel of $`N`$ cycles divided by their work is the value of the mean cycle, while the mean of the single-cycle ratios is larger and grows without limit when a cycle does almost no work. In a manufactured set of 120 cycles with one misfire, the mean of the ratios was 92.9 g/kWh and the ISFC of the set 59.6 g/kWh.

A validation (Section 8) takes $`D`$ and $`u(\bar x)`$ from the recorded cycles: $`D`$ is the mean of the single-cycle values, with the uncertainty $`u(\bar x)`$. ISFC and specific emissions follow from the mean work, with the relative uncertainty of the mean IMEP.

A cycle can be classified by its gross heat release relative to the median cycle: misfire below one threshold, partial burn below another. Definitions in the literature differ, so both thresholds are required arguments without defaults.

## 16. Compression ratio from the compression stroke

A wrong clearance volume leaves the IMEP unchanged but distorts the heat release and the burn angles. `estimate_compression` estimates it from the pressure between intake valve closing and combustion. The model is a polytropic compression with a pressure offset $`\Delta p`$ and a TDC offset $`\Delta\theta`$ (Klein, Eriksson & Åslund, 2006):

```math
(p_j + \Delta p)\,\big[V_c + V_s(\theta_j + \Delta\theta)\big]^{\,n} = C,
\qquad
r_c = 1 + \frac{V_d}{V_c}
```

The displaced volume $`V_s`$ follows from bore, stroke, and connecting rod. $`V_c`$, $`n`$, and $`C`$ are always estimated, $`\Delta p`$ and $`\Delta\theta`$ only on request. The fit minimizes the residuals of $`\ln p`$. With an unknown $`\Delta p`$ it minimizes those of $`p`$, because in the logarithm a larger $`\Delta p`$ would make the same noise look smaller and bias the result.

**Uncertainty.** The covariance $`s^2 (J^T J)^{-1}`$ of the fit covers noise that is independent between the samples. `ratio_uncertainty(level_pa=..., tdc_deg=...)` adds the errors of a pressure level and a TDC position that were taken as known (JCGM 100:2008, Eq. 10). These usually dominate: for an engine with $`r_c = 12`$, 5 kPa at an intake pressure of 1 bar change the ratio by 0.44 and 0.5° by 0.28, while 1 kPa of noise at 0.5° resolution scatters it by 0.04 (window −100° to −15°). A clearly positive lag-1 autocorrelation of the residuals means that the compression is not polytropic and that the uncertainty of the fit is too small.

**Which parameters cannot be determined together.** Clearance volume and exponent both change the slope of the compression line, and only its curvature separates them. Their correlation lies between −0.93 and −0.99 for compression ratios from 6 to 22 and windows from −140…−60° to −40…−5°. Offsets of pressure and TDC change nearly the same curvature. For the same manufactured compression with 1 kPa of noise:

| Estimated in addition to $`V_c`$, $`n`$ | Scatter of $`r_c = 12`$ | Correlation of $`r_c`$ and $`n`$ |
|---|---|---|
| nothing | 0.04 | −0.971 |
| $`\Delta p`$ | 0.06 | −0.989 |
| $`\Delta\theta`$ | 0.17 | −0.996 |
| $`\Delta p`$ and $`\Delta\theta`$ | 0.27 | −0.999 |

This is the best case, a compression that really is polytropic. In a real one the offsets absorb the error of the model: in manufactured motored cycles with wall heat loss and no offset at all, the fit of all parameters reports 3 to 4 kPa and up to 0.3°. Such offsets are no measurement of the pressure level or of TDC. Determine level and TDC independently, keep them fixed, and state their uncertainty.

**Bias.** The heat capacity of the gas rises with temperature, and the wall takes up heat. The exponent therefore falls during compression, and a constant exponent makes the estimated ratio too low. Klein et al. also find a bias that grows with the compression ratio. For manufactured motored cycles (85 × 90 mm, 1500 rev/min, methane at $`\lambda = 2`$, wall at 400 K, window −100° to −15°):

| True $`r_c`$ | No wall loss | Hohenberg | Twice Hohenberg |
|---|---|---|---|
| 7 | −3.4 % | −6.2 % | −8.8 % |
| 10 | −4.5 % | −7.6 % | −10.3 % |
| 14 | −5.9 % | −9.2 % | −12.1 % |
| 18 | −7.0 % | −10.6 % | −13.7 % |

The estimate is not corrected for this. Windows that end earlier have a larger bias and a larger uncertainty.

**Check of a case.** `compare_cases` and `analyze_cycles` (mean cycle), and with them `combusta compare` and `combusta multicycle`, run `check_compression_line` and add a note if the compression line does not fit the stated ratio. The geometry is not changed. The note appears only if both conditions hold:

1. The stated ratio lies outside the estimate by more than twice its uncertainty, assuming 5 kPa for the level and 0.5° for TDC. A stated ratio above the estimate is given another 15 %, because of the bias.
2. With the stated ratio, the compression line needs an exponent outside 1.25 to 1.35, the usual range given by Randolph (1990).

The four numbers of the first condition and the combination are heuristics of Combusta. The window starts at −100°, or at intake valve closing if that is later, and ends at the ignition timing. Without an ignition timing it ends where the combustion window starts, by default at −40°. An early end costs sensitivity. This is the smallest error of the stated ratio that the check reports in manufactured motored cycles with ratios from 7 to 18, without wall loss and with the Hohenberg correlation; the larger numbers belong to the higher ratios:

| End of the window | Stated ratio too low by | Stated ratio too high by |
|---|---|---|
| −15° | 11 to 19 % | 20 to 53 % |
| −40° | 16 to 32 % | 32 to 178 % |

Smaller errors stay unnoticed, so no note is no confirmation of the ratio. A note is no proof of an error either. Among 384 manufactured motored cycles with the true ratio (ratios 7 to 18, 0.4 to 4 bar, 600 and 3000 rev/min, up to twice the Hohenberg loss), four had a note: all with twice the Hohenberg loss at 600 rev/min, at least 2 bar, a ratio of 14 or 18, and a window that ends at −40°.

## 17. Knock statistics

`analyze_knock` and `combusta multicycle --knock-band` evaluate the pressure oscillation of every recorded cycle.

**Acoustic modes.** Knock excites the acoustic modes of the combustion chamber. For a flat cylinder (Draper, 1935), the mode with $`m`$ nodal diameters and $`n`$ nodal circles oscillates at

```math
f_{m,n} = \frac{\alpha_{m,n}\,c}{\pi B},
\qquad
c = \sqrt{\gamma R T}
```

$`B`$ is the bore, and $`\alpha_{m,n}`$ are the zeros of the derivative of the Bessel function $`J_m`$. The four lowest are 1.841 (1,0), 3.054 (2,0), 3.832 (0,1), and 4.201 (3,0). The speed of sound $`c`$ is that of the burned gas of the case at the highest mean gas temperature of the mean cycle in the window. This is an upper estimate: the gas cools while it oscillates, and dissociation is not modelled. In the opposite direction, burned gas is hotter than the mean while unburned gas is left.

**MAPO.** The maximum amplitude of pressure oscillations of a cycle is the largest absolute value of the band-pass filtered pressure (Bares et al., 2018, Eq. 2), here within a crank-angle window. The filter is a Butterworth filter of 4th order, applied forwards and backwards, so it halves the amplitude at the limits of the band. The window is the combustion window. Three effects make MAPO smaller than the true amplitude:

- *Onset.* An oscillation that starts suddenly has a spectrum wider than the band. For 6 kHz in a band of 4 to 20 kHz, a start within one sample costs 17 to 19 % if the oscillation decays with a time constant of 0.5 ms, and 5 to 6 % for 2 ms.
- *Sampling.* The highest of $`s`$ samples per period can lie up to the fraction $`1 - \cos(\pi/s)`$ below the peak: 5 % for 10 samples, 13 % for 6. A note appears above 5 % for the first mode.
- *Position.* A transducer on a node of a mode does not see it. The (1,0), (2,0), and (3,0) modes have a node on the cylinder axis.

**Band.** The limits are given in Hz, or `--knock-band-auto` derives them from the modes: from 0.6 times the lowest to 1.05 times the highest of the four frequencies. These margins are a heuristic of Combusta. With them, a first mode 14 % below its expected frequency keeps at least 97 % of its amplitude. For a bore of 86 mm and 2860 K they give 4.2 to 16.8 kHz; Bares et al. (2018) use 4 to 20 kHz. If the band reaches half the sampling frequency, or if the crank-angle steps are uneven, the analysis stops with an error. It never changes the band and never replaces the measured oscillation by a correlation. Modes outside the band or above half the sampling frequency are named in a note.

**Percentiles and share of knocking cycles.** The median is always given, a higher percentile only if at least five cycles lie above it (heuristic), which takes 100 cycles for the 95th and 500 for the 99th. A cycle counts as knocking if its MAPO exceeds the threshold. Thresholds differ between engines and transducers (Bares et al. use 0.4 bar), so there is no default. The 95 % interval of the share is that of Clopper & Pearson (1934). It holds for independent cycles; for correlated cycles, which a note reports, it is too narrow. Drift and correlation are tested as in [Section 15](#15-multi-cycle-analysis).

**Ringing intensity.** Eng (2002, Eq. 5 and 7) gives the intensity of the pressure waves. Here $`\Delta p`$ is the MAPO and $`p_\mathrm{max}`$ the peak pressure of the cycle, and $`\gamma`$ and $`c`$ are the same for all cycles:

```math
RI = \frac{\Delta p^2\,c}{2\,\gamma\,p_\mathrm{max}}
```

`compute_knock_metrics` evaluates one cycle. With `use_prr_correlation=True` it estimates $`\Delta p = \beta\,(dp/dt)_\mathrm{max}`$ from the pressure-rise rate instead, with Eng's $`\beta`$ = 0.05 ms.

**CFD.** MAPO needs the pressure at one point of the wall. The mean pressure of the cylinder does not contain the transverse modes, whose average over the volume is zero, so its MAPO has no meaning. Reports of CFD cases say so. Record a monitor point at the position of the transducer.

## References

**Engine fundamentals and heat release**

1. Heywood, J. B. (2018). *Internal Combustion Engine Fundamentals* (2nd ed.). McGraw-Hill Education.
2. Gatowski, J. A., Balles, E. N., Chun, K. M., Nelson, F. E., Ekchian, J. A., & Heywood, J. B. (1984). Heat release analysis of engine pressure data. *SAE Technical Paper* 841359. https://doi.org/10.4271/841359
3. Brunt, M. F. J., Rai, H., & Emtage, A. L. (1998). The calculation of heat release energy from engine cylinder pressure data. *SAE Technical Paper* 981052. https://doi.org/10.4271/981052
4. Woschni, G. (1967). A universally applicable equation for the instantaneous heat transfer coefficient in the internal combustion engine. *SAE Technical Paper* 670931. https://doi.org/10.4271/670931
5. Hohenberg, G. F. (1979). Advanced approaches for heat transfer calculations. *SAE Technical Paper* 790825. https://doi.org/10.4271/790825
6. Cheung, H. M., & Heywood, J. B. (1993). Evaluation of a one-zone burn-rate analysis procedure using production SI engine pressure data. *SAE Technical Paper* 932749. https://doi.org/10.4271/932749
7. Le Guen, S., Maiboom, A., Bougrine, S., & Tauzia, X. (2018). Analysis of systematic calibration of heat transfer models on a turbocharged GDI engine operating map. *SAE Technical Paper* 2018-01-0787. https://doi.org/10.4271/2018-01-0787
8. Pipitone, E., Beccari, A., & Beccari, S. (2008). Reliable TDC position determination: a comparison of different thermodynamic methods through experimental data and simulations. *SAE Technical Paper* 2008-36-0059. https://doi.org/10.4271/2008-36-0059
9. Eng, J. A. (2002). Characterization of pressure waves in HCCI combustion. *SAE Technical Paper* 2002-01-2859. https://doi.org/10.4271/2002-01-2859
10. Turns, S. R. (2012). *An Introduction to Combustion: Concepts and Applications* (3rd ed.). McGraw-Hill.
11. Toulson, E., Schock, H., & Attard, W. (2010). A review of pre-chamber initiated jet ignition combustion systems. *SAE Technical Paper* 2010-01-2263. https://doi.org/10.4271/2010-01-2263
12. Brunt, M. F. J., & Emtage, A. L. (1996). Evaluation of IMEP routines and analysis errors. *SAE Technical Paper* 960609. https://doi.org/10.4271/960609
13. Randolph, A. L. (1990). Methods of processing cylinder-pressure transducer signals to maximize data accuracy. *SAE Technical Paper* 900170. https://doi.org/10.4271/900170
14. Rai, H. S., Brunt, M. F. J., & Loader, C. P. (1999). Quantification and reduction of IMEP errors resulting from pressure transducer thermal shock in an S.I. engine. *SAE Technical Paper* 1999-01-1329. https://doi.org/10.4271/1999-01-1329
15. Lee, S., Bae, C., Prucka, R., Fernandes, G., Filipi, Z. S., & Assanis, D. N. (2005). Quantification of thermal shock in a piezoelectric pressure transducer. *SAE Technical Paper* 2005-01-2092. https://doi.org/10.4271/2005-01-2092
16. da Silva, M. J., de Oliveira, A., & Sodré, J. R. (2019). Analysis of processing methods for combustion pressure measurement in a diesel engine. *Journal of the Brazilian Society of Mechanical Sciences and Engineering*, 41, 282. https://doi.org/10.1007/s40430-019-1785-9
17. Zhang, Y., & Shen, T. (2017). In-cylinder pressure pegging algorithm based on cyclic polytropic coefficient learning. *International Journal of Automotive Engineering*, 8(2), 79–86. https://doi.org/10.20485/jsaeijae.8.2_79
18. Žvar Baškovič, U., Vihar, R., Mele, I., & Katrašnik, T. (2017). A new method for simultaneous determination of the TDC offset and the pressure offset in fired cylinders of an internal combustion engine. *Energies*, 10(1), 143. https://doi.org/10.3390/en10010143

**Thermochemical data**

19. Gordon, S., & McBride, B. J. (1994). *Computer Program for Calculation of Complex Chemical Equilibrium Compositions and Applications. I. Analysis*. NASA Reference Publication 1311.
20. McBride, B. J., Zehe, M. J., & Gordon, S. (2002). *NASA Glenn Coefficients for Calculating Thermodynamic Properties of Individual Species*. NASA/TP-2002-211556.
21. Smith, G. P., Golden, D. M., Frenklach, M., Moriarty, N. W., Eiteneer, B., Goldenberg, M., Bowman, C. T., Hanson, R. K., Song, S., Gardiner, W. C., Lissianski, V. V., & Qin, Z. *GRI-Mech 3.0*. http://combustion.berkeley.edu/gri-mech/
22. Chase, M. W. (1998). *NIST-JANAF Thermochemical Tables* (4th ed.). Journal of Physical and Chemical Reference Data, Monograph 9.
23. Ruscic, B., & Bross, D. H. *Active Thermochemical Tables (ATcT)*. Argonne National Laboratory. https://atct.anl.gov
24. Wieser, M. E., & Berglund, M. (2009). Atomic weights of the elements 2007 (IUPAC Technical Report). *Pure and Applied Chemistry*, 81(11), 2131–2156.

**Auto-ignition**

25. Wolfer, H. H. (1938). Der Zündverzug im Dieselmotor. *VDI-Forschungsheft* 392.
26. Livengood, J. C., & Wu, P. C. (1955). Correlation of autoignition phenomena in internal combustion engines and rapid compression machines. *Fifth Symposium (International) on Combustion*, 347–356. https://doi.org/10.1016/S0082-0784(55)80047-1
27. Hardenberg, H. O., & Hase, F. W. (1979). An empirical formula for computing the pressure rise delay of a fuel from its cetane number and from the relevant parameters of direct-injection diesel engines. *SAE Technical Paper* 790493. https://doi.org/10.4271/790493
28. Assanis, D. N., Filipi, Z. S., Fiveland, S. B., & Syrimis, M. (2003). A predictive ignition delay correlation under steady-state and transient operation of a direct injection diesel engine. *Journal of Engineering for Gas Turbines and Power*, 125(2), 450–457. https://doi.org/10.1115/1.1563238

**Fuel sprays**

29. Hiroyasu, H., & Arai, M. (1990). Structures of fuel sprays in diesel engines. *SAE Technical Paper* 900475. https://doi.org/10.4271/900475
30. Naber, J. D., & Siebers, D. L. (1996). Effects of gas density and vaporization on penetration and dispersion of diesel sprays. *SAE Technical Paper* 960034. https://doi.org/10.4271/960034
31. Siebers, D. L. (1999). Scaling liquid-phase fuel penetration in diesel sprays based on mixing-limited vaporization. *SAE Technical Paper* 1999-01-0528. https://doi.org/10.4271/1999-01-0528
32. Pickett, L. M., Manin, J., Genzale, C. L., Siebers, D. L., Musculus, M. P. B., & Idicheria, C. A. (2011). Relationship between diesel fuel spray vapor penetration/dispersion and local fuel mixture fraction. *SAE International Journal of Engines*, 4(1), 764–799. https://doi.org/10.4271/2011-01-0686

**Second-Law analysis**

33. Kotas, T. J. (1995). *The Exergy Method of Thermal Plant Analysis* (reprint ed.). Krieger Publishing.
34. Caton, J. A. (2000). A review of investigations using the second law of thermodynamics to study internal-combustion engines. *SAE Technical Paper* 2000-01-1081. https://doi.org/10.4271/2000-01-1081
35. Rakopoulos, C. D., & Giakoumis, E. G. (2006). Second-law analyses applied to internal combustion engines operation. *Progress in Energy and Combustion Science*, 32(1), 2–47.

**Verification, validation, and uncertainty**

36. Roache, P. J. (1998). *Verification and Validation in Computational Science and Engineering*. Hermosa Publishers.
37. Celik, I. B., Ghia, U., Roache, P. J., Freitas, C. J., Coleman, H., & Raad, P. E. (2008). Procedure for estimation and reporting of uncertainty due to discretization in CFD applications. *Journal of Fluids Engineering*, 130(7), 078001. https://doi.org/10.1115/1.2960953
38. ASME (2009). *V&V 20-2009: Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer*. American Society of Mechanical Engineers.
39. JCGM (2008). *JCGM 100:2008 — Evaluation of measurement data: Guide to the expression of uncertainty in measurement*. Joint Committee for Guides in Metrology.
40. JCGM (2008). *JCGM 101:2008 — Evaluation of measurement data: Supplement 1 to the "Guide to the expression of uncertainty in measurement" — Propagation of distributions using a Monte Carlo method*. Joint Committee for Guides in Metrology.
41. National Institute of Standards and Technology (2020). *A Summary of Industrial Verification, Validation, and Uncertainty Quantification Procedures in Computational Fluid Dynamics*. NIST IR 8298. https://doi.org/10.6028/NIST.IR.8298
42. Eça, L., & Hoekstra, M. (2014). A procedure for the estimation of the numerical uncertainty of CFD calculations based on grid refinement studies. *Journal of Computational Physics*, 262, 104–130. https://doi.org/10.1016/j.jcp.2014.01.006
43. Celik, I., Klein, M., Freitag, M., & Janicka, J. (2006). Assessment measures for URANS/DES/LES: an overview with applications. *Journal of Turbulence*, 7, N48. https://doi.org/10.1080/14685240600794379
44. Roy, C. J. (2005). Review of code and solution verification procedures for computational simulation. *Journal of Computational Physics*, 205(1), 131–156. https://doi.org/10.1016/j.jcp.2004.10.036
45. Oberkampf, W. L., & Roy, C. J. (2010). *Verification and Validation in Scientific Computing*. Cambridge University Press.
46. Stern, F., Wilson, R. V., Coleman, H. W., & Paterson, E. G. (2001). Comprehensive approach to verification and validation of CFD simulations—Part 1: Methodology and procedures. *Journal of Fluids Engineering*, 123, 793–802.
47. Eça, L., Vaz, G., Toxopeus, S. L., & Hoekstra, M. (2019). Numerical errors in unsteady flow simulations. *Journal of Verification, Validation and Uncertainty Quantification*, 4(2), 021001. https://doi.org/10.1115/1.4043975
48. Roache, P. J. (2009). *Fundamentals of Verification and Validation*. Hermosa Publishers.
49. Bayley, G. V., & Hammersley, J. M. (1946). The “effective” number of independent observations in an autocorrelated time series. *Supplement to the Journal of the Royal Statistical Society*, 8(2), 184–197. https://doi.org/10.2307/2983560
50. Zięba, A. (2010). Effective number of observations and unbiased estimators of variance for autocorrelated data – an overview. *Metrology and Measurement Systems*, 17(1), 3–16. https://doi.org/10.2478/v10178-010-0001-0
51. Zięba, A., & Ramza, P. (2011). Standard deviation of the mean of autocorrelated observations estimated with the use of the autocorrelation function estimated from the data. *Metrology and Measurement Systems*, 18(4), 529–542. https://doi.org/10.2478/v10178-011-0052-x
52. Ploberger, W., & Krämer, W. (1992). The CUSUM test with OLS residuals. *Econometrica*, 60(2), 271–285. https://doi.org/10.2307/2951597
53. Davison, A. C., & Hinkley, D. V. (1997). *Bootstrap Methods and their Application*. Cambridge University Press. https://doi.org/10.1017/CBO9780511802843
54. Kendall, M. G., & Ord, J. K. (1990). *Time Series* (3rd ed.). Edward Arnold.
55. Stern, F., Wilson, R., & Shao, J. (2006). Quantitative V&V of CFD simulations and certification of CFD codes. *International Journal for Numerical Methods in Fluids*, 50(11), 1335–1355. https://doi.org/10.1002/fld.1090

**Signal processing and interpolation**

56. Savitzky, A., & Golay, M. J. E. (1964). Smoothing and differentiation of data by simplified least squares procedures. *Analytical Chemistry*, 36(8), 1627–1639. https://doi.org/10.1021/ac60214a047
57. Fornberg, B. (1988). Generation of finite difference formulas on arbitrarily spaced grids. *Mathematics of Computation*, 51(184), 699–706. https://doi.org/10.1090/S0025-5718-1988-0935077-0
58. Fritsch, F. N., & Carlson, R. E. (1980). Monotone piecewise cubic interpolation. *SIAM Journal on Numerical Analysis*, 17(2), 238–246. https://doi.org/10.1137/0717021

**Standards and data sources**

59. ISO 2533:1975. *Standard Atmosphere*. International Organization for Standardization.
60. ISO 8178-1. *Reciprocating internal combustion engines — Exhaust emission measurement — Part 1: Test-bed measurement systems of gaseous and particulate emissions*. International Organization for Standardization.
61. U.S. Code of Federal Regulations, Title 40, Part 1065. *Engine-Testing Procedures*.
62. Thompson, A., & Taylor, B. N. (2008). *Guide for the Use of the International System of Units (SI)*. NIST Special Publication 811.
63. Engine Combustion Network. Sandia National Laboratories. https://ecn.sandia.gov
64. Golc, D., Chu, H., Brand, B., Esposito, S., Lehmann, T., Howarth, T., Beeckmann, J., & Pitsch, H. (2026). *Characterization of thermodiffusive instabilities across various hydrogen engine conditions based on numerical and experimental investigations* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.23660663
65. Burkardt, P., Günther, M., Villforth, J., & Pischinger, S. *Dataset for the publication: Jet-Induced Compression Ignition (JICI)* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.14732518
66. De Simio, L. (2019). *Dataset for comparison between single and double pilot injection in diesel-natural gas dual fuel engine* [Data set]. Mendeley Data. https://doi.org/10.17632/d8fhndxmtx.1
67. Lisboa, F. (2026). *Experimental dataset and processing scripts for ultra-lean methane and biogas combustion in an optically accessible single-cylinder engine* [Data set]. Mendeley Data. https://doi.org/10.17632/rg4tyrxv2j.1

**Compression ratio**

68. Klein, M., Eriksson, L., & Åslund, J. (2006). Compression ratio estimation based on cylinder pressure data. *Control Engineering Practice*, 14(3), 197–211. https://doi.org/10.1016/j.conengprac.2005.03.022

**Direct injection**

69. Depcik, C., Mattson, J., & Alam, S. S. (2023). Open-source energy, entropy, and exergy 0D heat release model for internal combustion engines. *Energies*, 16(6), 2514. https://doi.org/10.3390/en16062514
70. Brunt, M., & Platts, K. (1999). Calculation of heat release in direct injection diesel engines. *SAE Technical Paper* 1999-01-0187. https://doi.org/10.4271/1999-01-0187
71. Bell, I. H., Wronski, J., Quoilin, S., & Lemort, V. (2014). Pure and pseudo-pure fluid thermophysical property evaluation and the open-source thermophysical property library CoolProp. *Industrial & Engineering Chemistry Research*, 53(6), 2498–2508. https://doi.org/10.1021/ie4033999

**Knock**

72. Draper, C. S. (1935). *The Physical Effects of Detonation in a Closed Cylindrical Chamber*. NACA Technical Report 493. https://ntrs.nasa.gov/citations/19930091567
73. Bares, P., Selmanaj, D., Guardiola, C., & Onder, C. (2018). A new knock event definition for knock detection and control optimization. *Applied Thermal Engineering*, 131, 80–88. https://doi.org/10.1016/j.applthermaleng.2017.11.138
74. Clopper, C. J., & Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika*, 26(4), 404–413. https://doi.org/10.2307/2331986

**Wall heat loss of pre-chambers**

75. Bardis, K., Xu, G., Kyrtatos, P., Wright, Y. M., & Boulouchos, K. (2018). A zero dimensional turbulence and heat transfer phenomenological model for pre-chamber gas engines. *SAE Technical Paper* 2018-01-1453. https://doi.org/10.4271/2018-01-1453
76. Macián, V., Salvador, F. J., De la Morena, J., & Pagano, V. (2021). Combustion analysis of a stratified pre-chamber ignition system by means of a zero-dimensional turbulence and flame speed model. *Combustion and Flame*, 232, 111526. https://doi.org/10.1016/j.combustflame.2021.111526
