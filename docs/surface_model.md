# Single-layer winter surface experiments

SlopeAware simulates one uniform patch per road interval. Outputs describe synthetic
experiments only. They have no field validation or driving-safety interpretation.

## Scientific basis

- [RoadSurf 1.1](https://doi.org/10.5194/gmd-17-4837-2024), model description, describes
  surface heat flows and evolving water-equivalent stores.
- [Kangas et al., RoadSurf](https://doi.org/10.1002/met.1486) separates temperature,
  ground heat exchange and energy for changes of phase.
- [Rutz and Gibson, Integration of a Road Surface Model into NWS Operations](https://doi.org/10.1175/BAMS-D-12-00037.1)
  discusses METRo's use of site information, prior observations, atmospheric forcing,
  conduction and precipitation storage. Only publisher excerpts were available for this review.

This simplified model uses one thermal layer. It does not reproduce either model.
No fitted parameters were imported from the papers. The physical constant
$L=334{,}000$ J/kg is the rounded latent heat of fusion near 0 °C
([The Physics of Energy, table 9.2](https://jontallen.ece.illinois.edu/uploads/MISC/PhysicsOfEnergy.18.pdf#page=187)).
Using water density approximately 1,000 kg/m³ gives 1 kg/m² per mm of water equivalent.
All other defaults below are synthetic inputs, including nominal densities and the
choice of phase boundary. None is a calibrated road-material coefficient.

## Clock and forcing

Use UTC and the Phase 5A interval ending at each observation. Only records available
by the analysis cutoff enter the reconstruction. Within completed intervals, air
temperature is linear and sampled at the step midpoint. Other forcings are constant.
Split steps at weather, maintenance and warm-up boundaries. Intermediate states
reconstruct a completed interval using its end observation. For a historical query,
rerun with that cutoff instead of slicing a later reconstruction.

An explicit initial state is required for known results. `SurfaceState.dry` opts into
zero initial stores. An unknown start, missing required component, missing required
temperature or excessive interpolation gap invalidates subsequent estimates. An
unfinished final weather interval yields an unknown endpoint. There is no imputation.
Warm-up hours suppress early output while retaining the original balance baseline.
Supply alternative initial states, weather or event lists for separate scenarios.

## Water and energy update

For step length $u$ hours and $d=3600u$ seconds, add $10uS/R$ mm fresh snow SWE
from snowfall rate $S$ cm/h and weather snow-to-liquid ratio $R$. Add ordinary and
freezing rain once as liquid, using mm/h times $u$. The LWE total is a consistency
check in WeatherProfile. Precipitation carries no modeled sensible heat.

With areal heat capacity $C$, air temperature $A$, surface temperature $T$,
wind speed $v$, solar irradiance $I$ and phase boundary $F$, define

$$
h=h_0+h_v v,\quad q=\alpha I+q_{extra},\quad
C(T'-T)=d[h(A-T')+q]+Q_L .
$$

The bracket is W/m² and $Q_L$ is latent heat released in J/m². Backward Euler
uses $h_0=C/(3600\tau)$ unless an explicit coefficient replaces it. With only
constant air forcing, $T'-A=(T-A)/(1+dh/C)$, giving monotone relaxation.

Compute $B=C(T-F)+d[h(A-F)+q]$. If negative, freeze at most $-B/L$ kg/m² of
available liquid and release $L$ times that mass. If positive, melt at most
$B/L$ kg/m² from fresh snow, packed snow, then ice, subtracting consumed mass
from the budget in order. This ordering is a modeling choice. Transfer melt to
liquid and use negative latent heat for melting. Then

$$
T'=F+(B+Q_L)/(C+dh).
$$

A prescribed temperature callback instead imposes the given temperature at each
step end, disables phase changes and records thermostat energy $C(T'-T)$.
This mode isolates hydrology. It cannot predict freezing or melting.

## Parameters

Names correspond to `SurfaceParameters`. All inputs must be finite.

| Parameter | Default | Units, permitted range and role |
|---|---:|---|
| heat_capacity_j_m2_k | 120000 | J/(m² K), positive thermal inertia |
| relaxation_hours | 2 | h, positive air relaxation time |
| air_exchange_w_m2_k | None | W/(m² K), optional nonnegative replacement for derived exchange |
| wind_exchange_w_s_m3_k | 0 | W s/(m³ K), nonnegative exchange per m/s |
| solar_absorptivity | 0.55 | fraction [0,1] of incident shortwave absorbed |
| freezing_point_c | 0 | °C, common melt and freeze boundary |
| extra_flux_w_m2 | 0 | W/m², signed imposed heating |
| fresh_density_kg_m3 | 100 | kg/m³, positive fresh density |
| packed_density_kg_m3 | 300 | kg/m³, at least fresh density |
| ice_density_kg_m3 | 917 | kg/m³, positive ice density scenario |
| hourly_compaction_fraction | 0.02 | [0,1], fresh fraction transferred in one hour |
| drainage_per_hour | 0.5 | h⁻¹, nonnegative runoff rate |
| infiltration_per_hour | 0 | h⁻¹, nonnegative infiltration rate |
| frozen_infiltration_fraction | 0 | [0,1], infiltration multiplier at or below F |
| retention_mm | 0.5 | mm, nonnegative immobile liquid capacity |
| fresh_plow_fraction, packed_plow_fraction | 0.8, 0.2 | [0,1], removed fractions per plow |
| salt_dose_g_m2 | 10 | g/m², nonnegative salt addition per application |
| salt_washoff_fraction | 0 | [0,1], salt fraction exposed to water loss |
| threshold_mm | 0.01 | mm SWE, positive inclusive presence threshold |
| timestep_minutes | 5 | min, positive upper bound on integration step |

## Transfers, actions and checks

Fresh mass remaining after compaction is $M(1-f)^u$, with the difference added
to packed snow. Setting $f=1$ is a complete-transfer test. For stores in mm SWE,
physical snow depth in cm equals $100M/\rho$ and ice thickness in mm equals
$1000M/\rho$. Liquid fraction is liquid divided by total stored water, zero when dry.

After phase change and compaction, mobile liquid is $W=\max(0,w-w_r)$. With
runoff and temperature-adjusted infiltration rates summing to $k$, remove
$W(1-e^{-ku})$ and split it in proportion to those rates. No loss occurs at zero
rate. Surface temperature is only a proxy for frozen ground. A mapping keyed by
Phase 4 material can override all parameters. Known materials otherwise share the
initial state's configuration. Unknown material requires an explicit alternative.
No drainage ordering, slope effect or microclimate is inferred.

Apply actions after transfers at their exact timestamp, including any action at
initialization before the first interval. Identical action/time pairs count once.
Phase 4 reports resolve through Phase 5A elapsed times relative to their observation
time. Undated actions never enter the schedule. Results are conditional on the
supplied schedule. For unknown timing, experiment I compares no plow with a plow at hour 47.
Plowing exports only fresh and packed snow. Sanding is logged only. Salt mass equals
initial plus doses minus wash-off. A loss of liquid fraction $r$ removes fraction
$r f_{wash}$ of salt. There is no dissolved-species, brine or thermal salt model.

Each step checks previous accounted water plus precipitation minus new accounted
water. The cumulative residual uses the initial value plus all precipitation.
Accounted water includes four stores plus runoff, infiltration, evaporation
(always zero) and plowed SWE. Reject water residuals above $10^{-9}$ times the
larger of 1 mm and accounted plus incoming cumulative water. Salt tolerance is
$10^{-8}$ g/m². Energy tolerance is $10^{-6}$ J/m² plus $10^{-10}$ times gross
external and latent energy magnitudes. These margins accommodate roundoff over
thousands of steps. Negative storage is rejected.

## Interpretation and limits

Dry means all stores below threshold. Single stores give wet, fresh snow, packed
snow or ice. Liquid with snow and no detectable ice gives slush. Other coexisting
stores give mixed. Slush adds no mass. Wet, snowy, packed, icy and slush distances
can overlap. Unknown stores preclude a dry label. Means weight known distance only.
Conditional maxima without evidence are missing. Stops use the containing half-open
section (last endpoint included) and a forward grade over up to 10 m.

The model omits longwave radiation, subsurface conduction, evaporation, sublimation,
traffic, redistribution between patches and detailed precipitation thermodynamics.
The transfer order and step size affect nonlinear results. Scheduled events can
change numerical step boundaries even when they add no heat. No inference is made
about ice transparency, patchiness, mud, friction or travel safety.
