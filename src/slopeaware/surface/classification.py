from .state import SurfaceState


def classify(state: SurfaceState) -> dict:
    stores = {
        "liquid_water": state.liquid_water_mm,
        "fresh_snow": state.fresh_snow_swe_mm,
        "packed_snow": state.packed_snow_swe_mm,
        "ice": state.ice_swe_mm,
    }
    flags = {
        "has_" + name: None if v is None else v >= state.parameters.threshold_mm
        for name, v in stores.items()
    }
    wet, fresh, packed, ice = flags.values()
    slush = None if None in (wet, fresh, packed) else wet and (fresh or packed)
    if None in flags.values():
        category = "unknown"
    elif slush and not ice:
        category = "slush"
    elif sum(flags.values()) > 1:
        category = "mixed"
    elif wet:
        category = "wet"
    else:
        category = next((key for key in stores if flags["has_" + key]), "dry")
    return dict(condition=category, has_mixed_water_and_snow=slush, **flags)
