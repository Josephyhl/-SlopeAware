# Snow resistance and parameter sensitivity

Phase 6B.1 compares synthetic force balances. The depth relations, ranges and distributions
below are research choices. None has been calibrated to a passenger vehicle. A zero margin
is a mathematical equilibrium for one set of inputs. It cannot establish passability,
stopping performance or driving guidance.

## Evidence and scope

Richmond, P. W. (1995), [Motion Resistance of Wheeled Vehicles in Snow, CRREL 95-7](https://rosap.ntl.bts.gov/view/dot/14081)
compares successive wheel passes. The [report](https://rosap.ntl.bts.gov/view/dot/14081/dot_14081_DS1.pdf)
describes loose snow falling into an existing rut, illustrates deformation around a wheel
and estimates undercarriage forces from a vehicle force balance (Table 6). The
[TRID record](https://trid.trb.org/View/447971) also highlights the limited undercarriage
data and differences between instrumented and larger vehicles. A trailing wheel can encounter
a different depth and structure than the leading wheel.

The Swedish National Road and Transport Research Institute's
[review of water, snow and rolling resistance, VTI report 971A](https://www.diva-portal.org/smash/get/diva2:1542142/FULLTEXT01.pdf)
discusses track following, depth and density as proxies for harder-to-measure properties,
and models of loose snow compaction and displacement. Its discussion of measurement
needs limits how confidently one can transfer results between tires and conditions.

Ordinary rolling resistance includes tire deformation on a supporting surface. Compression
densifies snow beneath the wheel. Displacement moves material ahead or sideways.
Undercarriage contact can add drag independently of wheel contact. Tire friction limits
the force the tire can transmit. The model lumps compression and displacement into one
additional term because their separate magnitudes are unresolved. The underbody term is
optional. No CRREL or VTI measurements are used as fitted parameters.

## State, units and choices

[Phase 5B](surface_model.md) stores fresh and packed water equivalent w in mm, numerically
kg/m² using water density 1,000 kg/m³. Each depth in cm is h = 100w/ρ with ρ in kg/m³.
The controls use 100 and 300 kg/m³ for fresh and packed stores. With H = hf + hp > 0,
bulk density is 100(wf + wp)/H. Absent stores or zero depth give unknown density.
Density changes depth at fixed SWE. At fixed depths and composition, changing density
alone leaves resistance unchanged. There is no second density multiplier.

For clearance a in mm the ratio is r = 10H/a and excess is max(0, 10H − a) mm.
Missing clearance leaves both indicators unknown. When interaction is enabled it also
leaves the underbody term unknown. Rut depth, prior consolidation, vehicle shape, snow
strength, velocity, tire paths and suspension travel are unresolved.

For positive normal load N in newtons, the synthetic_depth model uses

    Cd = kf (hf / href)^pf + kp (hp / href)^pp
    Cu = ku max(0, r − 1)^pu
    Fdisplacement = N Cd
    Funderbody = N Cu
    S = N (Cd + Cu)

All coefficients and exponents are dimensionless. Nonnegative coefficients and positive
powers give continuous, nondecreasing responses to each depth at fixed other inputs.
The default synthetic settings use href = 10 cm, kf = 0.02, kp = 0.015, ku = 0 and all
powers equal to one. The interaction experiment sets ku = 0.10. These are control values,
including the arbitrarily chosen packed coefficient. Changing them can change the ordering.
Total depths outside the configured 0 to 40 cm domain are unsupported. Negative inputs
are rejected. Missing depth or excess over the upper bound returns unknown force.
Scenario bounds scale S by 1 ± spread (default 0.25). They are illustrative envelopes,
independent of the sampling experiment below.

## Selecting a strategy

Existing calls without a snow model retain [Phase 6B](vehicle_dynamics.md) behavior.
For new calls pass the synchronized SurfaceState and SnowModel to dynamics or hill_start.
Route calls reuse each Phase 6A interval's state. The model validates the rolling basis
on Assumptions before combining terms. The caller must correctly identify the physical
content of a supplied coefficient. Its numerical value cannot reveal that content.

| Strategy | Rolling basis | Snow mode | Added force |
| --- | --- | --- | --- |
| A | effective | disabled | 0, snow already included |
| B | background | synthetic_depth | N (Cd + Cu) |
| C | background | constant | supplied nonnegative newtons |
| Reference | background | disabled | 0 |
| Evidence request | background | evidence_only | unknown, no applicable calibrated records |

Explicit snow requires a declared background basis. Positive manual loads cannot accompany
effective rolling or depth mode. Constant mode uses the existing snow_resistance_n and
reports it as displacement with zero separate underbody load. An unknown constant remains
unknown. Disabled mode imposes zero added load. Evidence-only mode has no synthetic fallback.
Snow and [tire friction](friction_model.md) have separate provenance. A missing central
friction estimate can leave propulsion unknown despite known snow resistance.

## Dynamics

Let t = grade_pct/100, θ = atan(t), N = mg cos(θ), g = 9.80665 m/s². For forward motion
total opposing force is R = Nt + Crr N + S. At rest the applied rolling and snow loads are
zero until impending forward motion is requested. For quasi-static starts, scale both depth
terms by start_factor (default one, an explicit equal-load approximation). This configurable
choice models neither static breakaway nor snow accumulated in front of a stopped vehicle.
Constant mode retains its supplied load for impending motion. The forward grade uses the
existing clipped 10 m window.

Available propulsion A = μηN remains unchanged at fixed traction μ and utilization η.
Margin M = (A − R)/N, acceleration = M g cos(θ), steady required μ = max(0,R/N)/η
with Phase 6B zero-capacity handling. For the depth model, setting M to zero gives

    maximum grade (%) = 100 (μη − Crr − Cd − Cu)

This assumes fixed snow state, clearance and coefficients as grade changes. Scaling
force with N cancels mass from M and preserves normalized results without known mass.
For a fixed load S in newtons, solve t + S sqrt(1+t²)/(mg) = μη − Crr by the existing
bounded bisection. The force per normal load now varies with mass. This comparison
cannot establish a general vehicle weight advantage. If even flat travel is infeasible,
there is no nonnegative climbing solution and the climbing field is NaN.

The existing ellipse uses longitudinal demand m a_requested + R. Straight-line braking
uses deceleration (μb N + R)/m. Positive speed with nonpositive deceleration gives
infinite distance and no_finite_stop. Missing capability gives unknown. The algebraic
contribution of S to deceleration assumes resistance persists during stopping. Real
snow contact and friction can evolve together, so a braking improvement is unverified.

## Experiments and reproducibility

Run `python scripts/demo_snow_resistance.py` after installing the project. Five
snow_resistance CSVs are written to data/processed and the figures to outputs. Blank
numeric cells indicate missing or undefined values. Positive infinity is written as inf.
Use scenario_id to join route and profile rows. Parameter fields apply only to their
active mode. Profile fields separate rolling, grade, displacement and underbody forces.
Coverage and interval locations follow the Phase 6B conventions.

- A–C use a 10,000 N normal load. D and H use a straight 12% grade, μ = 0.20,
  η = 0.80, background Crr = 0.02, 1,500 kg, 140 mm clearance and 5 m/s.
  The synthetic margin 0.02 − 0.002 hf reaches zero at 10 cm. The start factor is one.
- E holds 12 mm SWE across fresh, packed and equal-SWE mixtures. First hold μ fixed,
  then use Phase 6A all-season asphalt rows. Mixed stores provide bounds without a
  central value. F compares 10 cm fresh snow with a fixed 200 N alternative.
- G reuses the 1,000 m winter snapshot, vehicle presets, tire bands, speeds and η from
  Phase 6B. Effective Crr varies by material. Background runs use 0.012 everywhere.
  Road J never exceeds the smallest clearance. Depth and underbody curves coincide.
- One-at-a-time sweeps use the D controls with 5 cm fresh snow unless specified.
  The packed sweep varies packed snow alone around 10 cm. Clearance and underbody
  sweeps use 20 cm and ku = 0.10. The exponent sweep uses 20 cm. Density varies at
  fixed 5 cm by changing SWE. These local comparisons do not describe global sensitivity.
- I1–I3 vary depth against grade, traction coefficient or clearance. I3 activates
  underbody resistance. I4 varies fresh coefficient against η at 10 cm. Two-axis
  derivatives hold the second axis fixed. The primary reference is 10 cm or kf = 0.02.
  Absolute change is |y − y0| and relative change is (y − y0)/y0. Slopes use centered
  finite differences internally and one-sided differences at endpoints. Elasticity is
  (x/y) dy/dx. Denominators within 1e−10 of zero are excluded. Categories use direct
  comparisons. Finite differences can straddle activation thresholds.

## Uncertainty

Each group uses 2,000 draws with seed 42 at 30 km/h for the synthetic FWD sedan.
A trial shares parameters across all sites. Tire draws reuse one uniform Phase 6A
percentile across directions and locations. An independent random stream generates
independent uniform multipliers around the nominal values below.

| Input | Synthetic variation |
| --- | --- |
| Fresh and packed coefficients | ±25% independently |
| Fresh and packed exponents | ±20% with one shared multiplier |
| Effective depth | ±20% shared across both SWE stores at fixed densities |
| Underbody coefficient | ±30% around 0.10 |
| Background rolling | ±20% around 0.012 |
| Utilization | ±0.10 around 0.60, limited symmetrically to [0,1] |

Tire-only draws vary the friction bands. Snow-only draws vary the first four rows.
Combined draws vary all inputs. Resistance draws leave contact class fixed to isolate
each effect. The 500, 750 and 950 m sites use actual simulated states. Separate controls
reuse the 500 m tire bands for a straight −35% grade, 14 cm fresh plus 6 cm packed
snow, and 38 cm fresh snow near the applicability boundary. Those controls deliberately
hold friction bands independent of the altered state.

Statistics use known outcomes, empirical inverse-CDF quantiles and population standard
deviation. Infinities remain in means and quantiles and make standard deviation undefined.
Constraint exceedance is U > 1 with Phase 6B rounding tolerance among known U values.
Unknown scenario fraction refers to U. No-finite-stop fraction uses known braking
distances. Per-field missing fractions include undefined climbing grades. Frequencies
describe only this synthetic sampling design.
