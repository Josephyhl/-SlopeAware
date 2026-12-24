from dataclasses import dataclass, replace

import numpy as np

from slopeaware.friction.model import FrictionEstimate
from slopeaware.friction.parameters import DIRECTIONS
from slopeaware.friction.uncertainty import sample_bands
from slopeaware.surface.state import SurfaceState

from .configuration import Assumptions
from .dynamics import dynamics
from .snow_resistance import SnowModel
from .uncertainty import METRICS, sampled_friction


def sweep(
    evaluate, baseline, parameter, values, *, second=None, output="normalized_traction_margin"
):
    """Differentiate along the first axis at fixed values of the optional second axis."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0):
        raise ValueError("Expected an increasing finite grid")
    if second and second[0] == parameter:
        raise ValueError("Choose distinct axes")
    for level in second[1] if second else [None]:
        fixed = baseline | ({second[0]: level} if second else {})
        reference = evaluate(**fixed)[output]
        rows = [evaluate(**(fixed | {parameter: v})) for v in x]
        y = np.array([r[output] for r in rows])
        with np.errstate(invalid="ignore"):
            slopes = np.gradient(y, x)
        for v, row, value, slope in zip(x, rows, y, slopes, strict=True):
            delta = value - reference if np.isfinite([value, reference]).all() else np.nan
            slope = slope if np.isfinite([value, slope]).all() else np.nan
            yield row | dict(
                parameter=parameter,
                input_value=v,
                second_parameter=second[0] if second else None,
                second_value=level,
                response=output,
                baseline_output=reference,
                absolute_change=abs(delta),
                relative_change=delta / reference if abs(reference) > 1e-10 else np.nan,
                local_sensitivity=slope,
                normalized_sensitivity=slope * v / value if abs(value) > 1e-10 else np.nan,
            )


@dataclass(frozen=True)
class SnowSite:
    state: SurfaceState
    friction: FrictionEstimate
    grade_pct: float
    curvature_per_m: float


def sample_snow(
    vehicle,
    sites,
    speed_mps,
    params: Assumptions,
    model: SnowModel,
    group,
    *,
    samples=2000,
    seed=42,
):
    """Shared tire percentile and independent uniform snow and vehicle perturbations per draw."""
    if group not in ("tire", "snow", "combined") or model.mode != "synthetic_depth":
        raise ValueError("Expected a synthetic uncertainty group")
    model.validate_strategy(params)
    bands = [getattr(site.friction, d) for site in sites for d in DIRECTIONS]
    tire = sample_bands(bands, samples, seed)
    scenarios = list(parameter_draws(params, model, group, samples, seed))
    results = []
    for i, site in enumerate(sites):
        outputs = {key: np.empty(samples) for key in (*METRICS, "snow_resistance_n")}
        for j, (m, settings, depth) in enumerate(scenarios):
            f = (
                site.friction
                if group == "snow"
                else sampled_friction(site.friction, tire[j, i * 3 : i * 3 + 3])
            )
            state = scaled_state(site.state, depth)
            r = dynamics(
                vehicle,
                f,
                settings,
                site.grade_pct,
                site.curvature_per_m,
                speed_mps,
                state=state,
                snow_model=m,
            )
            for key in outputs:
                outputs[key][j] = r[key]
        results.append(outputs)
    return results


def scale(value, draw):
    return None if value is None else value * draw


def scaled_state(state, depth):
    return replace(
        state,
        fresh_snow_swe_mm=scale(state.fresh_snow_swe_mm, depth),
        packed_snow_swe_mm=scale(state.packed_snow_swe_mm, depth),
    )


def parameter_draws(params, model, group, samples, seed):
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])

    for kf, kp, p, h, ku, eta, crr in rng.uniform(-1, 1, (samples, 7)):
        m, settings, depth = model, params, 1.0
        if group in ("snow", "combined"):
            depth = 1 + 0.2 * h
            m = replace(
                model,
                k_fresh=model.k_fresh * (1 + 0.25 * kf),
                k_packed=model.k_packed * (1 + 0.25 * kp),
                p_fresh=model.p_fresh * (1 + 0.2 * p),
                p_packed=model.p_packed * (1 + 0.2 * p),
                k_underbody=model.k_underbody * (1 + 0.3 * ku),
            )
        if group == "combined":
            base = params.traction_utilization
            settings = replace(
                params,
                traction_utilization=None
                if base is None
                else base + eta * min(0.1, base, 1 - base),
                crr=scale(params.crr, 1 + 0.2 * crr),
            )
        yield m, settings, depth
