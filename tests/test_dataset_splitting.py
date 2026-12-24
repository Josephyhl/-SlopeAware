from collections import Counter

import pandas as pd
import pytest

from slopeaware.dataset.splitting import assignments, check_isolation


def test_grouped_assignment():
    parents = [f"p{i}" for i in range(200)] * 5
    mapping = assignments(parents, [0.7, 0.15, 0.15], 42)
    assert mapping == assignments(parents[::-1], [0.7, 0.15, 0.15], 42)
    assert Counter(mapping[x] for x in parents) == dict(train=700, validation=150, test=150)


@pytest.mark.parametrize(
    "field", ["parent_id", "geometry_hash", "weather_hash", "geometry_id", "road_id", "weather_id"]
)
def test_cross_split_leaks(field):
    keys = ["parent_id", "geometry_hash", "weather_hash", "geometry_id", "road_id", "weather_id"]
    frame = pd.DataFrame({k: ["a", "b"] for k in keys} | {"split": ["train", "validation"]})
    check_isolation(frame)
    frame[field] = "shared"
    with pytest.raises(ValueError, match=field):
        check_isolation(frame)
