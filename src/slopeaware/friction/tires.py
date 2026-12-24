from dataclasses import dataclass
from typing import Literal, get_args

TireType = Literal["summer", "all_season", "all_weather", "winter", "studded_winter", "unknown"]
Device = Literal["none", "snow_chains", "snow_socks", "unknown"]
TIRES = get_args(TireType)
DEVICES = get_args(Device)


@dataclass(frozen=True)
class TireConfiguration:
    tire_type: TireType
    traction_device: Device = "none"
    manufacturer: str | None = None
    tire_model: str | None = None
    three_peak_mountain_snowflake: bool | None = None

    def __post_init__(self):
        if self.tire_type not in TIRES or self.traction_device not in DEVICES:
            raise ValueError("Unsupported tire type or traction device")
        for name in (self.manufacturer, self.tire_model):
            if name is not None and (not isinstance(name, str) or not name.strip()):
                raise ValueError("Expected nonempty tire metadata")
        flag = self.three_peak_mountain_snowflake
        if flag is not None and type(flag) is not bool:
            raise ValueError("Certification must be True, False or None")
