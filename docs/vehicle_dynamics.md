# Phase 6B · Simplified vehicle dynamics

This research model evaluates instantaneous force constraints for a point mass at a supplied
speed. Its outputs have no validation as production vehicle performance, driving guidance,
passability, or accident likelihood. Each local calculation holds its inputs constant. A route
profile is a collection of such calculations, without integration of a speed trajectory.

## Coordinates and force balance

Distance increases in the travel direction. Grade is signed rise per horizontal run in percent.
For grade P, let t = P/100 and θ = atan(t) in radians. Positive θ denotes uphill travel.
The inverse is P = 100 tan(θ), with |θ| < π/2. Use mass m in kg, forces in N, speeds v in m/s,
accelerations in m/s², distances in m and time in s. Divide km/h by 3.6 or multiply mph by
1609.344/3600. Standard gravity is [9.80665 m/s²](https://physics.nist.gov/cgi-bin/cuu/Value?gn=).

Resolving weight W = mg perpendicular and parallel to a locally planar road gives

- N = mg cos(θ) for normal load with zero normal acceleration.
- Fg = mg sin(θ) = Nt for signed grade resistance. Gravity accelerates the vehicle along
  the road at −g sin(θ). Downhill Fg is negative.
- m a = Fx − R, where Fx is signed forward tire force and R = Fg + Crr N + S.

The first two relations follow from [Newtonian mechanics](https://openstax.org/books/university-physics-volume-1/pages/5-key-equations).
The [longitudinal road load balance in section 3.4](https://etd.ohiolink.edu/acprod/odb_etd/ws/send_file/send?accession=osu1480665190516692&disposition=attachment#page=113)
also includes aerodynamic drag, omitted here. The constant rolling coefficient Crr is an
empirical simplification. S is an independently specified added snow force in N. Both
resistances oppose forward motion or impending forward motion. At rest without a specified
direction both are zero. Reverse motion and static holding forces are outside the model.

## Inputs and provenance

[Phase 5B](surface_model.md) supplies snow stores, ice, water and temperature.
[Phase 6A](friction_model.md) supplies the existing tire and device configuration and separate
dimensionless bands for traction μt, braking μb and lateral friction μy. The default route mode
is evidence_only. Its registry currently has no calibrated friction entries, so dependent
metrics remain unknown. Synthetic runs explicitly request synthetic friction or supply
point-valued control bands. Bounds without a center do not supply a point estimate.
A calibrated friction entry alone would not validate any other assumption.

The synthetic tables in [parameters.py](../src/slopeaware/vehicle/parameters.py) are
configurable experiment inputs chosen for sensitivity testing. No mass, clearance, drivetrain
fraction or resistance coefficient in those tables is a measured specification. Manufacturer,
model and transmission are descriptive. Automatic and manual configurations use identical
physics. The demo uses automatic transmission and no traction devices.

| Synthetic type | Mass (kg) | Clearance (mm) |
| --- | ---: | ---: |
| Sedan | 1500 | 140 |
| Hatchback | 1300 | 135 |
| Crossover | 1750 | 180 |
| SUV | 2100 | 220 |
| Pickup | 2300 | 230 |
| Van | 2000 | 170 |

The internal propulsion fraction η lies in [0,1]. The demo assigns 0.60 to FWD and RWD,
0.80 to AWD and 4WD. These choices vary the share of normal load used for propulsion
without prescribing a drivetrain ranking. They never change μ, braking or lateral capacity.

The rolling table is independent of friction. Entries represent effective resistance including
surface effects, with S = 0. A dash indicates missing support.

| Material | Dry | Wet | Fresh snow | Packed snow | Slush | Ice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Asphalt | .012 | .014 | .020 | .018 | .025 | .015 |
| Concrete | .012 | .014 | .020 | .018 | .025 | — |
| Gravel | .025 | .030 | .030 | .025 | .035 | — |
| Dirt | .030 | .035 | .040 | .030 | .045 | — |

To isolate displacement, the separate background control uses Crr = 0.012 without snow
effects and compares S = 0 with S = 200 N. Use background-only rolling values when adding
a displacement term to avoid double counting. Pass None for an unknown S. Zero added force
is a baseline assumption. The [CRREL report summary on motion resistance in snow](https://trid.trb.org/View/447971)
describes different tire passes, ruts, deformation and limited undercarriage data. It supplies
no transferable coefficient here. Depth alone does not determine drag.

Multiply total fresh plus packed depth in cm by 10 to obtain depth D in mm.
For clearance h in mm, report D/h and h − D. A negative gap has only geometric meaning.
Missing h leaves both indicators unknown.

## Propulsion and stops

The idealized tire force bound is μt N. Available propulsion A = η μt N, with lower and
upper values obtained by substituting the Phase 6A traction bounds at fixed η.
Net margin is A − R. Its normalized value is M = η μt − t − Crr − S/N for forward travel.
The traction-limited acceleration is M g cos(θ). At S = 0 the common mass factor cancels
from normalized quantities, even when mass is missing. Absolute vehicle forces need mass,
as does converting a positive fixed S to S/N.

Steady propulsion requires max(0,R) and μrequired = max(0,R/N)/η. Positive demand with
zero η requires infinite friction. Zero demand with zero η gives zero. Downhill surplus
instead calls for braking. The hill-start calculation uses the Phase 4 forward grade over
10 m by default, clipped to remaining road length, and local coefficients at the stop.
The endpoint has no forward grade. The reported margin is signed A − R, including gravity
assistance on descents. A positive margin cannot establish that a vehicle will start.

Setting M = 0 gives maximum climbing grade 100(η μt − Crr) for constant coefficients and
S = 0. Equality on flat ground gives zero. If flat travel is infeasible the nonnegative
grade set is empty and the result is NaN. Inspect the flat force balance to distinguish
this case from missing inputs. For constant S > 0, substitute 1/cos(θ) = sqrt(1+t²).
Solve t + S sqrt(1+t²)/(mg) = η μt − Crr by 60 bisections over [0, η μt − Crr] after
checking flat feasibility. The left side increases for t ≥ 0. No solution is extrapolated
to variable resistance, power limits or gearing.

## Braking, cornering and combined demand

Straight-line braking sets Fx = −μb N, giving positive deceleration magnitude
b = (μb N + R)/m when the vehicle slows. Required steady braking coefficient is
q = max(0,−R/N), and downhill braking margin is μb − q. For constant b > 0,
integrating speed v − b time to zero gives time v/b and distance v²/(2b).
[Texas Transportation Institute's stopping distance discussion](https://static.tti.tamu.edu/tti.tamu.edu/documents/134-3.pdf#page=15)
separates perception and reaction from mechanical braking. The optional reaction helper
returns v times an explicitly supplied delay. No delay enters braking distance.

At zero initial speed, time and distance are zero. With positive speed, b ≤ 0 returns
positive infinity and no_finite_stop. Missing b returns NaN and unknown. These local
distances assume unchanged conditions even if the inferred stop extends past an interval.

On an unbanked curve of horizontal curvature κ in 1/m,
[centripetal acceleration](https://openstax.org/books/university-physics-volume-1/pages/6-3-centripetal-force)
is approximated as v² |κ|. Required lateral force Y = m v² |κ|, available force B = μy N,
and margin B − Y. With no longitudinal demand, solving Y = B gives the mathematical
speed limit sqrt(μy g cos(θ)/|κ|). Straight sections have no curvature-imposed bound
and return infinity. This approximation uses road speed directly with plan curvature,
ignores vertical curvature and keeps only the slope correction to normal load.

Given requested acceleration a, set X = m a + R. Select L = A for X ≥ 0 and L = μb N
for X < 0. Define ux = |X|/L, uy = Y/B, U = sqrt(ux² + uy²), and margin 1 − U.
Known zero capacity with zero demand contributes zero. Nonzero demand against zero
capacity gives infinity. For each axis the extra same-direction capacity is

- max(0, L sqrt(max(0, 1 − uy²)) − |X|) longitudinally.
- max(0, B sqrt(max(0, 1 − ux²)) − Y) laterally.

Equal axis limits give a friction circle. Different limits give an ellipse on each side
of zero longitudinal demand. Pure-axis maxima cannot be used together. The
[SAE 2011-01-0094 abstract](https://doi.org/10.4271/2011-01-0094) explains the limitations
of this idealization, particularly the missing dependence on slip angle and traction slip.
U is a constraint diagnostic. There is no nonlinear tire response, steering transient,
banking, suspension, axle load transfer, stability control, ABS, engine or clutch simulation.

## Spatial and numerical interpretation

Use historical_dynamics to reconstruct surfaces through a timezone-aware analysis time
using Phase 5B maintenance and weather cutoffs. For precomputed friction, route_dynamics
requires matching snapshot times, tires, materials and continuous spatial coverage.
The caller must reconstruct snapshots using only information available by that time.
The latest eligible maintenance observation is retained with its original reported age.

The union of geometry, elevation, material, friction, segment and stop boundaries preserves
each local force balance. Stops on boundaries belong to the following interval except at
the final endpoint. Distances are horizontal. Peak and minimum fields give the first
attaining interval or stop. Floating-point differences may split apparent ties. Minimum
local climbing capability and maximum encountered grade may occur in different places.

Extrema include known infinities. Each field has known-length coverage, or a known-stop
fraction for hill starts. Joint coverage requires normalized margin, braking deceleration,
lateral and combined use. Deficit distances sum only known lengths with M < 0, b ≤ 0,
uy > 1, U > 1 or h − D < 0 respectively. All-missing fields return NaN. Interpret partial
sums alongside coverage. Dimensionless force balances within 1e−12 of zero are rounded
to zero and utilization exceedance allows 1e−12 for rounding. Phase 3 discrete curvature
can spread a bend into adjacent intervals. Resolution affects extrema and lengths.

## Reproduction and uncertainty

Run `python scripts/demo_vehicle.py` in the installed environment. Outputs are the vehicle
PNGs in outputs and CSVs in data/processed. Join profiles and summaries by scenario_id
and road_id. Blank numeric cells indicate missing or undefined values, inf indicates
unbounded values, and is_plowed uses 1, 0 or blank. Hill-start speed is always zero,
independent of the parent route's speed.

Roads D and E use μ = 0.30, η = 0.80 and Crr = 0.02 at 30 km/h. Road G and H starts use
μ = 0.20 with the same η and Crr. Road J reuses the 1,000 m Phase 5B snapshot with
4, 8.8 and 12 cm on asphalt, gravel and dirt. The five experimental speeds are 5, 10,
20, 30 and 40 km/h. Single-variable runs change mass, clearance, drivetrain fraction,
tire or rolling coefficient relative to the FWD sedan at 30 km/h. Compare the additional
snow force only against the background control.

Phase 6A sample_bands uses 2,000 uniform percentiles with seed 42. Each draw shares
one rank across directions and sites. This assumes perfect rank dependence. η, Crr,
mass and geometry stay fixed. Results are local at 500, 750 and 950 m on Road J,
plus a separate straight −30% slope using the asphalt band and a missing-friction control.
Each metric reports unknown fraction and empirical min, fifth percentile, median,
95th percentile and max over known values. Inverse empirical CDF quantiles retain infinity
without interpolation. Combined exceedance is conditional on known U. No-finite-stop
frequency is conditional on known braking distance. An empty denominator yields NaN.
Unknown scenario fraction refers to U. These frequencies describe the chosen synthetic
inputs and cannot estimate crash probabilities.
