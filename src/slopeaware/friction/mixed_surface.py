"""Synthetic dominant contacts. No inference of contact area from stored mass."""

import json
from dataclasses import dataclass

import numpy as np

from slopeaware.surface.classification import classify

from .model import FrictionEstimate, _lookup
from .parameters import DIRECTIONS, REGISTRY, Band
from .uncertainty import sample_bands

FLAGS = {
    "ice": "has_ice",
    "fresh_snow": "has_fresh_snow",
    "packed_snow": "has_packed_snow",
    "wet": "has_liquid_water",
}


@dataclass(frozen=True)
class Contact:
    condition: str
    estimate: FrictionEstimate
    weight: float

    @property
    def supported(self):
        return all(getattr(self.estimate, k).central is not None for k in DIRECTIONS)


def validate_policy(mixed_surface_policy, weighting="equal", weights=None):
    if mixed_surface_policy not in ("strict", "scenario_bounds", "synthetic_mixture"):
        raise ValueError("Unknown mixed surface policy")
    if weighting not in ("equal", "ice_dominant", "snow_dominant", "custom"):
        raise ValueError("Unknown contact weighting")
    if weighting == "custom":
        if (
            not weights
            or not set(weights) <= FLAGS.keys()
            or any(not np.isfinite(v) or v <= 0 for v in weights.values())
        ):
            raise ValueError("Expected positive finite contact weights")
    elif weights is not None:
        raise ValueError("Specify custom weighting to supply weights")


def candidates(section, speed_mps, weighting="equal", weights=None, registry=REGISTRY):
    validate_policy("synthetic_mixture", weighting, weights)
    flags = classify(section.state)
    if flags["condition"] not in ("mixed", "slush"):
        return ()
    names = [k for k, flag in FLAGS.items() if flags[flag]]
    if weighting == "custom":
        if not set(names) <= weights.keys():
            raise ValueError("Missing active contact weight")
        scores = np.array([weights[k] for k in names], float)
    else:
        preferred = {
            "equal": (),
            "ice_dominant": ("ice",),
            "snow_dominant": ("fresh_snow", "packed_snow"),
        }[weighting]
        scores = np.array([4 if k in preferred else 1 for k in names], float)
    scores /= scores.max()
    scores /= scores.sum()
    if not (scores > 0).all():
        raise ValueError("Unrepresentable contact weights")
    return tuple(
        Contact(
            k,
            _lookup(
                section.tire,
                section.surface_material,
                section.state,
                "synthetic",
                registry,
                speed_mps,
                [k],
                [],
            ),
            float(w),
        )
        for k, w in zip(names, scores, strict=True)
    )


def envelope(contacts):
    bands = {}
    for key in DIRECTIONS:
        values = [getattr(c.estimate, key) for c in contacts]
        if values and all(b.central is not None for b in values):
            bands[key] = Band(
                None, min(b.lower_bound for b in values), max(b.upper_bound for b in values)
            )
    return FrictionEstimate(
        **bands,
        calibration_status="synthetic",
        uncertainty_reason="dominant contact scenario bounds only",
    )


def contact_indices(contacts, percentiles):
    w = np.array([c.weight for c in contacts])
    if not (w > 0).all() or not np.isclose(w.sum(), 1, rtol=0, atol=1e-12):
        raise ValueError("Contact weights must be positive and sum to one")
    return np.searchsorted(w.cumsum()[:-1], percentiles, side="right")


def draw_contacts(intervals, groups, n, rank_rng, contact_rng, vary):
    # A single route rank couples contact choices even across differing candidate lists.
    rank = contact_rng.random(n)
    bands = [
        getattr(e, k)
        for section, group in zip(intervals, groups, strict=True)
        for e in ([c.estimate for c in group] or [section.estimate])
        for k in DIRECTIONS
    ]
    if vary:
        values = sample_bands(bands, n, rank_rng)
    else:
        values = np.broadcast_to(np.array([b.central for b in bands], float), (n, len(bands)))
    values = values.reshape(n, -1, 3)
    result = np.empty((n, len(groups), 3))
    start = 0
    for i, group in enumerate(groups):
        idx = contact_indices(group, rank) if group else 0
        result[:, i] = values[np.arange(n), start + idx]
        start += max(len(group), 1)
    return result


def diagnostics(groups, intervals, policy, weighting):
    contacts = [c for g in groups for c in g]
    supported = sum(c.supported for c in contacts)
    lengths = [
        s.end_distance_m - s.start_distance_m for s, g in zip(intervals, groups, strict=True) if g
    ]
    covered = sum(
        (s.end_distance_m - s.start_distance_m) * sum(c.weight for c in g if c.supported)
        for s, g in zip(intervals, groups, strict=True)
    )
    return dict(
        contact_scenarios=json.dumps(
            [
                [
                    dict(condition=c.condition, weight=c.weight, **c.estimate.as_record())
                    for c in group
                ]
                for group in groups
            ]
        ),
        mixed_surface_detected=bool(contacts),
        mixed_surface_policy=policy,
        candidate_surface_count=len(contacts),
        supported_candidate_count=supported,
        unsupported_candidate_count=len(contacts) - supported,
        mixture_assumption_source=f"synthetic:{weighting}"
        if policy == "synthetic_mixture"
        else "no sampling",
        mixed_surface_coverage_ratio=covered / sum(lengths) if lengths else None,
    )
