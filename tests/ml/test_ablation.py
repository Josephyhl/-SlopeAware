import numpy as np
import pytest

from slopeaware.ml.ablation import COLUMNS, GROUPS, MAINTENANCE, ORDER, designs
from slopeaware.ml.spatial import conditions, differences


def test_incremental():
    incremental, leave, _ = designs()
    for i, g in enumerate(ORDER, 1):
        assert {GROUPS[k] for k in incremental[f"M{i}"]} == set(ORDER[:i])
        assert set(leave["minus_" + g]) == {k for k in COLUMNS if GROUPS[k] != g}


def test_deployment():
    d = designs()[2]
    assert d["D2"] == COLUMNS
    assert set(d["D3"]) <= set(d["D1"])
    assert MAINTENANCE.isdisjoint(d["D3"])
    assert all(GROUPS[c] != "surface" for c in d["D1"])
    assert all(GROUPS[c] != "interaction" for c in d["D4"])
    assert set(d["D5"]) <= set(d["D3"])


def test_pair_ties():
    r = differences(np.array([0, -0.5, 0.4]), np.array([0.1, -0.3, 0]))
    np.testing.assert_allclose(r["ordered"], [np.nan, 1, 0])
    np.testing.assert_allclose(r["difference_ae"], [0.1, 0.2, 0.4])


@pytest.mark.parametrize("aligned,start", [(True, 85), (False, 20)])
def test_patch(aligned, start):
    states = conditions("ice", aligned)[3]
    assert [a for a, s in states.items() if s.ice_swe_mm > 0] == [start]
