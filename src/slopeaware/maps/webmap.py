"""Interactive Folium route maps."""

import json

import folium
import numpy as np
from branca.element import CssLink, JavascriptLink, MacroElement
from jinja2 import Template

OSM_ATTRIBUTION = (
    '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
)
ROUTING_ATTRIBUTION = 'Routing: <a href="https://project-osrm.org/">OSRM</a>'
MINIMAL_ATTRIBUTION = (
    '<a href="https://openfreemap.org">OpenFreeMap</a> '
    '<a href="https://www.openmaptiles.org/">&copy; OpenMapTiles</a> '
    'Data from <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
)
MAPLIBRE_JS = "https://unpkg.com/maplibre-gl@5.24.2/dist/maplibre-gl.js"
MAPLIBRE_CSS = "https://unpkg.com/maplibre-gl@5.24.2/dist/maplibre-gl.css"
MAPLIBRE_LEAFLET_JS = "https://unpkg.com/@maplibre/maplibre-gl-leaflet@0.1.4/leaflet-maplibre-gl.js"
POSITRON_STYLE = "https://tiles.openfreemap.org/styles/positron"

# Same soft, Apple Maps–like recolouring of OpenFreeMap Positron as the Golfler app.
STYLE_COLORS = {
    "background": {"background-color": "#f3f2ee"},
    "water": {"fill-color": "#aad3ef"},
    "waterway": {"line-color": "#aad3ef"},
    "park": {"fill-color": "#d3eac8", "fill-opacity": 1},
    "landcover_wood": {"fill-color": "#d3eac8", "fill-opacity": 0.7},
    "aeroway-area": {"fill-color": "#e7e5e1"},
    "highway_minor": {"line-color": "#ffffff"},
    "highway_major_casing": {"line-color": "#e2ded6"},
    "highway_major_inner": {"line-color": "#ffffff"},
    "highway_major_subtle": {"line-color": "#ffffff"},
    "highway_motorway_casing": {"line-color": "#efcf7a"},
    "highway_motorway_inner": {"line-color": "#fde7a6"},
    "highway_motorway_subtle": {"line-color": "#fde7a6"},
    "highway_motorway_bridge_casing": {"line-color": "#efcf7a"},
    "highway_motorway_bridge_inner": {"line-color": "#fde7a6"},
}
HIDDEN_LAYERS = (
    r"^(building|landuse_residential|highway_path|railway|road_pier|road_area_pier|boundary_3"
    r"|boundary_disputed|highway-shield|road_shield|label_other|tunnel_)"
)


class MinimalBasemap(MacroElement):
    """Vector basemap drawn by MapLibre inside Leaflet, below every Folium layer."""

    _template = Template(
        """
        {% macro script(this, kwargs) %}
        (function () {
            const colors = {{ this.colors }};
            const hidden = new RegExp({{ this.hidden }});
            const layer = L.maplibreGL({
                style: {version: 8, sources: {}, layers: []},
                attribution: {{ this.attribution }},
                pane: "tilePane",
            }).addTo({{ this._parent.get_name() }});
            layer.getMaplibreMap().setStyle({{ this.style_url }}, {
                transformStyle: (previous, style) => {
                    style.layers = style.layers.filter(
                        (l) => l.type !== "raster" && !hidden.test(l.id));
                    for (const l of style.layers) {
                        if (colors[l.id]) l.paint = {...l.paint, ...colors[l.id]};
                    }
                    delete style.sources.ne2_shaded;
                    return style;
                },
            });
        })();
        {% endmacro %}
        """
    )

    def __init__(self, style_url=POSITRON_STYLE):
        super().__init__()
        self._name = "MinimalBasemap"
        self.style_url = json.dumps(style_url)
        self.colors = json.dumps(STYLE_COLORS)
        self.hidden = json.dumps(HIDDEN_LAYERS)
        self.attribution = json.dumps(MINIMAL_ATTRIBUTION)

    def render(self, **kwargs):
        figure = self.get_root()
        figure.header.add_child(CssLink(MAPLIBRE_CSS), name="maplibre_css")
        figure.header.add_child(JavascriptLink(MAPLIBRE_JS), name="maplibre_js")
        figure.header.add_child(JavascriptLink(MAPLIBRE_LEAFLET_JS), name="maplibre_leaflet")
        super().render(**kwargs)


class Attribution(MacroElement):
    _template = Template(
        """
        {% macro script(this, kwargs) %}
        {{ this._parent.get_name() }}.attributionControl.addAttribution({{ this.text }});
        {% endmacro %}
        """
    )

    def __init__(self, text):
        super().__init__()
        self.text = json.dumps(text)


def _fmt_duration(seconds):
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"


def _latlon(points):
    return np.column_stack((points.lat, points.lon)).tolist()


def route_map(
    route,
    alternatives=(),
    sampled=None,
    km_markers=True,
    basemap="minimal",
):
    """basemap: 'minimal' (OpenFreeMap vector, OSM standard as a toggle) or 'osm'."""
    if basemap not in ("minimal", "osm"):
        raise ValueError("basemap must be 'minimal' or 'osm'")
    m = folium.Map(tiles=None, control_scale=True, zoom_control=True)
    osm = folium.TileLayer(
        "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        attr=OSM_ATTRIBUTION,
        name="OpenStreetMap standard",
        max_zoom=19,
        overlay=basemap == "minimal",
        show=basemap == "osm",
    )
    if basemap == "minimal":
        m.add_child(MinimalBasemap())
    osm.add_to(m)
    m.add_child(Attribution(ROUTING_ATTRIBUTION))

    for i, alt in enumerate(alternatives, 1):
        folium.PolyLine(
            _latlon(alt.points),
            color="#8e8e93",
            weight=5,
            opacity=0.8,
            tooltip=f"Alternative {i}: {alt.osrm_distance_m / 1000:.2f} km, "
            f"{_fmt_duration(alt.osrm_duration_s)}",
        ).add_to(folium.FeatureGroup(name=f"Alternative {i}").add_to(m))

    main = folium.FeatureGroup(name="Route").add_to(m)
    summary = f"{route.osrm_distance_m / 1000:.2f} km · {_fmt_duration(route.osrm_duration_s)}"
    folium.PolyLine(_latlon(route.points), color="#ffffff", weight=9, opacity=0.9).add_to(main)
    folium.PolyLine(
        _latlon(route.points), color="#0a84ff", weight=6, opacity=1, tooltip=summary
    ).add_to(main)

    if sampled is not None:
        group = folium.FeatureGroup(name=f"Sampled points ({len(sampled)})", show=False).add_to(m)
        for lat, lon, d in zip(sampled.lat, sampled.lon, sampled.distance_m):
            folium.CircleMarker(
                (lat, lon), radius=2, color="#0a84ff", fill=True, weight=1, tooltip=f"{d:.0f} m"
            ).add_to(group)

    if km_markers:
        group = folium.FeatureGroup(name="Kilometre markers").add_to(m)
        km = np.arange(1000, route.points.length_m, 1000)
        lat = np.interp(km, route.points.distance_m, route.points.lat)
        lon = np.interp(km, route.points.distance_m, route.points.lon)
        for k, (a, b) in enumerate(zip(lat, lon), 1):
            folium.Marker(
                (a, b),
                icon=folium.DivIcon(
                    icon_size=(22, 22),
                    icon_anchor=(11, 11),
                    html=f'<div style="width:20px;height:20px;border-radius:50%;background:#fff;'
                    f"border:1.5px solid #0a84ff;font:600 10px -apple-system,Helvetica,sans-serif;"
                    f'color:#0a84ff;text-align:center;line-height:20px">{k}</div>',
                ),
                tooltip=f"{k} km (geodesic)",
            ).add_to(group)

    for place, snapped, color, role in (
        (route.origin, route.snapped_origin, "green", "Start"),
        (route.destination, route.snapped_destination, "red", "Destination"),
    ):
        folium.Marker(
            (place.lat, place.lon),
            icon=folium.Icon(color=color, icon="flag" if role == "Destination" else "play"),
            tooltip=role,
            popup=folium.Popup(
                f"<b>{role}</b><br>{place.label}<br>{place.lat:.6f}, {place.lon:.6f}"
                f"<br>Snapped to road {place.distance_to(snapped):.0f} m away",
                max_width=320,
            ),
        ).add_to(main)

    m.get_root().html.add_child(
        folium.Element(
            '<div style="position:fixed;top:12px;left:56px;z-index:1000;background:#fff;'
            "padding:8px 14px;border-radius:12px;box-shadow:0 2px 10px rgba(0,0,0,.15);"
            'font:14px -apple-system,Helvetica,sans-serif">'
            f"<b>{summary}</b><br><span style='color:#666;font-size:12px'>OSRM driving route; "
            f"geodesic {route.geodesic_length_m / 1000:.2f} km</span></div>"
        )
    )
    folium.LayerControl(collapsed=True).add_to(m)
    lats = np.concatenate([route.points.lat, *(a.points.lat for a in alternatives)])
    lons = np.concatenate([route.points.lon, *(a.points.lon for a in alternatives)])
    m.fit_bounds([[lats.min(), lons.min()], [lats.max(), lons.max()]], padding=(30, 30))
    return m
