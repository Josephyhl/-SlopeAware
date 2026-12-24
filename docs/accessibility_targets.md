# Phase 6C accessibility targets

The estimand is a conditional frequency in the selected physical simulator. A future
surrogate would approximate that simulator for specified geometry, surface and weather
history, maintenance, vehicle, tires, speed, resistance strategy and parameter distributions.
No outcome observations were used. These labels cannot estimate accident probability or
calibrated road accessibility.

## Evaluation order

Use historical_targets for weather histories. It calls the existing historical friction
simulation, including [surface reconstruction](surface_model.md) at the analysis cutoff.
For a synchronized [friction profile](friction_model.md), simulate accepts vehicle,
intervals, surface, elevation profile, geometry, analysis time and speed in m/s.
The default evidence-only path disables synthetic draws. The demonstration explicitly
uses synthetic mode. Missing friction centers stay unknown even if bounds exist.

The Phase 6B route evaluator aligns exact geometry, grade, surface, friction, segment
and stop boundaries once. For each batch, the shared [vehicle balance](vehicle_dynamics.md)
evaluates all intervals at steady forward speed, with zero requested acceleration.
The [snow model](snow_resistance.md) retains its background/effective rolling checks,
depth limits, missing values and conditional underbody term. Hill starts reuse forward
grades over the clipped 10 m window and the impending-motion setting. No additional
vehicle model is fitted.

State codes are WITHIN_CONSTRAINT (0), EXCEEDED (1), UNKNOWN (−1) and NOT_APPLICABLE
(−2). The default dimensionless tolerance ε is 1e−12. The four interval force categories
and the hill-start point category define the physical union.

| Category | Applicability and strict test |
| --- | --- |
| Traction | Positive forward tire demand. Available minus demanded force divided by normal load is below −ε. The scalar interval helper also accepts the operating demand at requested acceleration. |
| Hill start | Each inventoried stop. The quasi-static normalized start margin is below −ε. No forward grade at the endpoint leaves the event unknown. |
| Braking | Downhill travel at positive speed. Phase 6B deceleration is braking capacity plus signed resistance per mass. A negative value means insufficient capacity. Include every positive-speed no-finite-stop outcome, including zero deceleration. |
| Cornering | Moving on a nonzero-curvature interval, lateral utilization above 1 + ε. |
| Combined | Moving at the supplied speed, ellipse utilization above 1 + ε. |
| Clearance | Negative remaining clearance in mm. This geometric indicator is separate from the five physical categories. |

At force equilibrium strict tests are false. The separately specified no-finite-stop rule
still applies at zero deceleration. No arbitrary stopping distance is used. Missing inputs
leave dependent tests unknown. Unknown propulsion demand remains potentially applicable.
An empty, complete stop inventory makes hill starts inapplicable. A missing inventory
introduces an unknown event without fabricating a stop coordinate. No plowing observation
is required for a known synchronized state, but unknown maintenance timing needs explicit
scenario alternatives or an unknown state.

## Joint outcomes and denominators

For each trial, OR the observed exceedance indicators across locations within each category,
then OR the five physical categories. Track any unknown independently. No independence
approximation or segment-rate averaging is used.

| Any known exceedance | Any required unknown | Trial outcome |
| --- | --- | --- |
| Yes | No | full_exceedance |
| Yes | Yes | partial_exceedance |
| No | No | full_non_exceedance |
| No | Yes | unresolved |

For category k let n be its applicable trials without any unknown in k and x the number
of those trials with an exceedance. The target is x/n. For route_exceedance_rate apply
the same rule jointly across the five categories. Inapplicable observations contribute
neither an unknown nor an exceedance. Clearance and no-finite-stop rates have their own
denominators. Every empty denominator yields NaN. A structurally absent category also
has not_applicable set. Coverage is n divided by n plus applicable unknown trials.
Sample counts include the inapplicable trials for reconciliation.

For N total trials, C confirmed exceedances (full plus partial) and U unresolved trials,
confirmed_case_rate = C/(N − U). The identification bounds [C/N, (C + U)/N] express
the range over possible completions of missing information. The complete-case target
can be selected by missingness and need not equal the full-population rate.

For p = x/n, Monte Carlo SE is sqrt(p(1 − p)/n). With z the standard normal 0.975
quantile, the two-sided Wilson limits are

    [x + z²/2 ± z sqrt(n p (1 − p) + z²/4)] / (n + z²).

Use exact endpoint 0 for zero hits and 1 for all hits. Intervals condition on the
chosen simulation and evaluable count. They quantify finite independent trial sampling,
including at extreme rates where plug-in SE vanishes. The parameter distributions define
variation across trials. Identification bounds describe missing information. Neither
addresses structural model uncertainty, including simplifications in tire and snow physics.

## Spatial and secondary labels

Result.trials retains one row per draw. Interval lengths are horizontal distance differences.
Sum the union of known exceeded intervals once, including overlaps only once. Unknown
distance is reported separately and may overlap a known exceedance in another category.
Contiguous exposure resets on every interval without a confirmed exceedance. Stops enter
the first exceedance location but have zero length. The peak interval uses the maximum
observed combined utilization, which covers both normalized axes, and the earliest
attaining interval. The longest run also uses the earliest tie.

Expected distances, ratios and longest runs use trials with complete interval coverage.
Stop uncertainty alone cannot change those lengths. Traction minima use the Phase 6B
normalized steady margin across the route. Minimum margin and maximum utilization means,
medians and tails use finite, complete extrema only. Each has finite coverage and a
separate infinite fraction. Positive infinity remains an exceedance. Trial-level maxima
retain infinity. Blank numeric CSV cells are undefined or missing. The no-finite-stop
rate tracks infinite mechanical stopping distances.

Interval and stop summaries apply the same numerator, denominator and Wilson rules
locally. The highest positive rate selects the most frequently exceeded location.
The first frequent interval is the earliest with rate at least Settings.frequency
(default 0.5, solely a reporting choice). Equal rates favor lower distance. The dominant
category is the greatest positive complete-case rate, with ties in traction, braking,
cornering, combined, hill-start order. A location or dominant category can be absent.
These are simulator diagnostics only.

## Sampling and experiments

Settings defaults to 2,000 trials, seed 42 and batches of 128. The Phase 6A sampler
shares a uniform percentile across directional tire bands and locations within each
trial. Phase 6B.1 supplies a separate seeded stream of shared snow parameters, effective
depth, drivetrain fraction and rolling variation. See its [distribution table](snow_resistance.md#uncertainty).
The supported groups are none, tire, snow and combined. Surface variation scales SWE
at fixed densities and contact class. The same vehicle persists for the complete draw.
Batches advance the same generators. Trial summaries and spatial counts survive the
batch, while trial-by-interval physical arrays are discarded.

The demo pairs draws within related comparisons. Starting from 42 it uses 43 for G,
44 for H and 45 for I to separate experiment families. Standalone benchmarking uses
42. Runtime is excluded from reproducibility comparisons.

- A and B are 50 m dry straight controls at 0% and 20% grade with μ = 0.15,
  utilization 0.8 and Crr = 0.02. J moves the same steep condition into a 10 or
  300 m section of a 1,000 m route.
- C uses 12% grade, Crr = 0.02, utilization 1 and uniform traction μ on [0.10, 0.30].
  The required 0.14 gives (0.14 − 0.10)/0.20 = 0.20. Seeds 42, 103 and 917 use
  a four-binomial-SE regression check. D1 repeats the condition with the same draw,
  giving the same event. D2 alone uses independent section streams, giving
  1 − (1 − 0.20)² = 0.36. Both sections retain the same marginal law.
- E and F use direct constraint fixtures for overlaps and missingness. There are no
  invented physical inputs for those rows. F represents four outcomes, one each.
- G uses Phase 3 D and E with shared μ bands [0.21, 0.39] centered on 0.30,
  utilization 0.8 and Crr = 0.02 at 20, 30 and 40 km/h.
- H uses Phase 5B cases H1, H2 and B on identical Road D geometry at 20 km/h.
  The unknown-timing report has separate I_none and I_late alternatives already
  defined in Phase 5B. The late action is a conditional scenario, never an observed
  timestamp. The alternatives receive no invented mixture weights.
- I uses the original winter road, all five vehicle presets and five speeds from
  Phase 6B. H and I use background Crr = 0.012, Phase 6B.1 synthetic depth with
  underbody interaction enabled, and combined uncertainty.

Run `python scripts/demo_accessibility.py` and `python scripts/benchmark_accessibility.py`.
The first writes route, segment, stop, constraint and convergence CSVs plus eight figures.
The second benchmarks five vehicle configurations on the 1 km winter route at 30 km/h.
Convergence reruns nested prefixes of C from 100 to 10,000 trials. The largest sample is
a numerical comparator only. Timings include alignment, sampling, evaluation and summary
construction for prepared inputs. They exclude weather reconstruction, file I/O and plotting.
Peak traced allocations use a separate tracemalloc run and can exclude native memory.
Serial cost estimates assume identical workload and hardware, without parallelism.
No large training dataset is generated. See [feature roles](feature_roles.md) for the
input allowlist and historical leakage checks.
