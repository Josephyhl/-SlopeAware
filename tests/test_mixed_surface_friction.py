from datetime import UTC, datetime

import numpy as np
import pytest

from slopeaware.friction.mixed_surface import Contact, candidates, contact_indices, envelope
from slopeaware.friction.model import FrictionEstimate, FrictionInterval, estimate_friction
from slopeaware.friction.parameters import Band
from slopeaware.friction.tires import TireConfiguration
from slopeaware.risk.monte_carlo import Settings, _tire_draws, simulate
from slopeaware.surface.state import SurfaceState

TIME = datetime(2025, 1, 1, tzinfo=UTC)


def section(stores=(1, 0, 0, 1), material="asphalt"):
    state = SurfaceState(TIME, -5, *stores)
    tire = TireConfiguration("all_season")
    estimate = estimate_friction(tire, material, state, mode="synthetic")
    return FrictionInterval("test", 0, 100, tire, material, state, estimate)


@pytest.mark.parametrize(
    "stores,expected",
    [
        ((1, 1, 0, 0), {"fresh_snow", "packed_snow"}),
        ((1, 0, 0, 1), {"fresh_snow", "ice"}),
        ((0, 1, 0, 1), {"packed_snow", "ice"}),
        ((0, 0, 1, 1), {"wet", "ice"}),
        ((1, 0, 1, 0), {"wet", "fresh_snow"}),
        ((1, 1, 1, 1), {"wet", "ice", "fresh_snow", "packed_snow"}),
        ((None, 1, 1, 1), set()),
        ((0, 0, 0, 0), set()),
    ],
)
def test_contacts(stores, expected):
    s = section(stores)
    contacts = candidates(s, 5)
    assert {c.condition for c in contacts} == expected
    assert all(c.supported and c.weight == 1 / len(expected) for c in contacts)
    assert s.state.fresh_snow_swe_mm == stores[0]


def test_strict_and_bounds():
    s = section()
    assert s.estimate.mu_traction is None
    assert envelope(candidates(s, 5)).traction == s.estimate.traction
    assert np.isnan(next(_tire_draws([s], Settings()))).all()
    slush = section((1, 0, 1, 0))
    assert slush.estimate.mu_traction is not None
    assert envelope(candidates(slush, 5)).mu_traction is None
    evidence = estimate_friction(s.tire, "asphalt", s.state)
    assert evidence.calibration_status == "unknown"
    assert evidence.traction == Band()


@pytest.mark.parametrize("policy", ["synthetic_mixture", "scenario_bounds"])
def test_evidence_only(policy):
    with pytest.raises(ValueError, match="synthetic mode"):
        simulate(None, [section()], None, None, None, TIME, 5, mixed_surface_policy=policy)


@pytest.mark.parametrize(
    "weights",
    [
        {},
        {"ice": 1},
        {"ice": 1, "fresh_snow": 0},
        {"ice": -1, "fresh_snow": 1},
        {"ice": np.nan, "fresh_snow": 1},
    ],
)
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        candidates(section(), 5, "custom", weights)


def test_weighting_and_mass_independence():
    s = section()
    assert candidates(s, 5) == candidates(section((1, 0, 0, 9)), 5)
    for kind, ice in (("equal", 0.5), ("ice_dominant", 0.8), ("snow_dominant", 0.2)):
        pair = candidates(s, 5, kind)
        assert pair[0].condition == "ice" and pair[0].weight == ice
    assert candidates(s, 5, "custom", {"ice": 4, "fresh_snow": 1}) == candidates(
        s, 5, "ice_dominant"
    )


def draws(pair, batch=128):
    return np.concatenate(
        list(_tire_draws([section()] * 2, Settings(10000, 2027, batch), [pair] * 2))
    )


@pytest.mark.parametrize("w,mean,sd", [(0.5, 0.2, 0.1), (0.8, 0.14, 0.08)])
def test_contact_experiment(w, mean, sd):
    def contact(name, x, weight):
        b = Band(x, x, x)
        return Contact(name, FrictionEstimate(b, b, b), weight)

    pair = (contact("ice", 0.1, w), contact("fresh_snow", 0.3, 1 - w))
    z = draws(pair)[:, 0, 0]
    assert z.mean() == pytest.approx(mean, abs=0.005)
    assert z.std() == pytest.approx(sd, abs=0.005)
    assert (z < 0.15).mean() == pytest.approx(w, abs=0.025)
    if w == 0.5:
        assert not mean < 0.15


def test_unknown_mass():
    pair = candidates(section(material="dirt"), 5)
    assert not pair[0].supported and pair[1].supported
    z = draws(pair)
    assert np.isnan(z).all(axis=(1, 2)).mean() == pytest.approx(0.5, abs=0.025)
    assert np.nanmin(z) > 0
    with pytest.raises(ValueError):
        contact_indices(pair[:1], np.array([0.5]))


def test_trial_and_direction_correlation():
    pair = candidates(section(), 5)
    z = draws(pair)
    np.testing.assert_array_equal(z, draws(pair, 37))
    np.testing.assert_array_equal(z[:, 0], z[:, 1])
    assert (z >= 0).all()
    directions = np.array(
        [[c.estimate.mu_traction, c.estimate.mu_braking, c.estimate.mu_lateral] for c in pair]
    )
    ratios = z[:, 0, None, :] / directions
    assert (np.ptp(ratios, axis=2) < 1e-12).any(axis=1).all()
