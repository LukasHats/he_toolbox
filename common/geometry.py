"""Outlines that QuPath accepts. Only needs shapely, so it also works in the VALIS environment."""

import shapely
from shapely.geometry import MultiPolygon


def valid_geometry(geometry):
    """Whole-pixel coordinates and no outline that touches or crosses itself: QuPath refuses the whole file otherwise."""
    geometry = shapely.set_precision(shapely.make_valid(geometry), 1.0)
    parts = [g for g in getattr(geometry, "geoms", [geometry]) if g.geom_type in ("Polygon", "MultiPolygon")]
    parts = [q for g in parts for q in getattr(g, "geoms", [g]) if q.area > 0]
    if not parts:
        return None
    geometry = parts[0] if len(parts) == 1 else MultiPolygon(parts)
    assert geometry.is_valid
    return geometry
