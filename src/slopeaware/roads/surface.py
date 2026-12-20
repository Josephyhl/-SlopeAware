from enum import StrEnum
from typing import Literal


class SurfaceMaterial(StrEnum):
    ASPHALT = "asphalt"
    CONCRETE = "concrete"
    PAVING_STONES = "paving_stones"
    GRAVEL = "gravel"
    COMPACTED = "compacted"
    FINE_GRAVEL = "fine_gravel"
    DIRT = "dirt"
    GROUND = "ground"
    SAND = "sand"
    UNKNOWN = "unknown"


def surface_class(material: SurfaceMaterial | str | None) -> Literal["paved", "unpaved", "unknown"]:
    """Asphalt, concrete and paving stones are paved. Other known materials are unpaved."""
    if material is None or material == SurfaceMaterial.UNKNOWN:
        return "unknown"
    if SurfaceMaterial(material) in ("asphalt", "concrete", "paving_stones"):
        return "paved"
    return "unpaved"
