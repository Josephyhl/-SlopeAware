from dataclasses import replace

import numpy as np
import pytest

from slopeaware.friction.parameters import REGISTRY, Band
from slopeaware.friction.tires import DEVICES, TIRES, TireConfiguration


@pytest.mark.parametrize("tire", TIRES)
def test_independent_metadata(tire):
    for device in DEVICES:
        t = TireConfiguration(tire, device, three_peak_mountain_snowflake=False)
        assert t.tire_type == tire and t.traction_device == device
        assert replace(t, three_peak_mountain_snowflake=True).tire_type == tire


@pytest.mark.parametrize(
    "values",
    [
        {"tire_type": "bad"},
        {"traction_device": "studs"},
        {"three_peak_mountain_snowflake": 1},
        {"manufacturer": ""},
    ],
)
def test_invalid_configuration(values):
    with pytest.raises(ValueError):
        replace(TireConfiguration("winter"), **values)


@pytest.mark.parametrize(
    "values",
    [
        (-1, 0, 1),
        (0.3, 0.4, 0.6),
        (0.5, 0.2, 0.4),
        (0.2, 0.1, np.inf),
        (0.3, None, None),
        (None, 0.5, 0.2),
        (np.nan, 0.1, 0.2),
    ],
)
def test_invalid_band(values):
    with pytest.raises(ValueError):
        Band(*values)


def test_registry():
    assert Band(1.2, 1.1, 1.3).central > 1
    assert (
        len(REGISTRY)
        == len({(p.tire_type, p.condition, p.device, p.direction, p.material) for p in REGISTRY})
        == 147
    )
    for p in REGISTRY:
        assert p.calibration_status == "synthetic" and p.source_reference and p.notes
        assert 0 <= p.band.lower_bound <= p.band.central <= p.band.upper_bound
    for bad in [
        {"calibration_status": "calibrated"},
        {"parameter_source": ""},
        {"temperature_range_c": (0, -2)},
        {"speed_range_mps": (-1, 2)},
        {"material": "invalid"},
        {"direction": "forward"},
    ]:
        with pytest.raises(ValueError):
            replace(REGISTRY[0], **bad)
