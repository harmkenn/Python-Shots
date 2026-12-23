"""FastAPI backend for React Fires 2026.

Duplicates all calculations, ML models, geodetic conversions, celestial
ephemeris computations, and spreadsheet processing from Dash_Shots_2026.
"""

from __future__ import annotations

import base64
import io
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import ephem
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import z_functions as zf

APP_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIST = APP_ROOT / "frontend" / "dist"


def _load_local_env(env_path: Path) -> None:
    """Load KEY=VALUE pairs from a local .env file without overriding existing env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


_load_local_env(APP_ROOT / ".env")

CELESTIAL_OBJECTS = [
    "the Sun",
    "the Moon",
    "Polaris",
    "Mercury",
    "Venus",
    "Mars",
    "Jupiter",
    "Saturn",
    "Uranus",
    "Neptune",
]

app = FastAPI(title="React Fires 2026 API", version="2026.2")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _celestial_body(name: str):
    bodies = {
        "the Sun": ephem.Sun,
        "the Moon": ephem.Moon,
        "Polaris": lambda: ephem.star("Polaris"),
        "Mercury": ephem.Mercury,
        "Venus": ephem.Venus,
        "Mars": ephem.Mars,
        "Jupiter": ephem.Jupiter,
        "Saturn": ephem.Saturn,
        "Uranus": ephem.Uranus,
        "Neptune": ephem.Neptune,
    }
    if name not in bodies:
        raise ValueError(f"Unsupported celestial object: {name}")
    return bodies[name]()


def _sample_geodesic_lonlat(
    start_lat: float,
    start_lon: float,
    bearing: float,
    distance: float,
    end: Optional[Tuple[float, float]] = None,
    segments: int = 80,
) -> List[List[float]]:
    if distance <= 1e-6:
        if end is not None:
            return [[float(start_lon), float(start_lat)], [float(end[1]), float(end[0])]]
        return [[float(start_lon), float(start_lat)]]
    points: List[List[float]] = []
    for index in range(segments + 1):
        lat, lon = zf.vPolar(start_lat, start_lon, bearing, distance * index / segments)
        points.append([float(lon), float(lat)])
    if end is not None:
        points[-1] = [float(end[1]), float(end[0])]
    return points


def _sample_ring_lonlat(lat: float, lon: float, radius_m: float, segments: int = 96) -> List[List[float]]:
    ring: List[List[float]] = []
    for index in range(segments + 1):
        pt_lat, pt_lon = zf.vPolar(lat, lon, index * 360 / segments, radius_m)
        ring.append([float(pt_lon), float(pt_lat)])
    return ring


def _downsample_indices(length: int, max_points: int = 260) -> List[int]:
    if length <= max_points:
        return list(range(length))
    indices = np.linspace(0, length - 1, max_points, dtype=int).tolist()
    if indices[-1] != length - 1:
        indices[-1] = length - 1
    return indices


def _decode_workbook(contents: str, filename: str) -> Tuple[Optional[List[str]], Dict[str, pd.DataFrame]]:
    if not contents:
        raise ValueError("Upload an Excel or CSV file to begin.")
    encoded = contents.split(",", 1)[1] if "," in contents else contents
    raw = base64.b64decode(encoded)
    suffix = os.path.splitext(filename or "")[1].lower()
    if suffix == ".csv":
        return None, {"CSV": pd.read_csv(io.BytesIO(raw))}
    if suffix not in (".xlsx", ".xls"):
        raise ValueError("Choose an .xlsx, .xls, or .csv file.")
    workbook = pd.ExcelFile(io.BytesIO(raw))
    return workbook.sheet_names, {
        name: pd.read_excel(workbook, sheet_name=name) for name in workbook.sheet_names
    }


def _safe_json_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        if math.isnan(float(value)) or math.isinf(float(value)):
            return None
        return float(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if pd.isna(value):
        return None
    return value


def _validate_utc(date_value: str, hour: int, minute: int, second: int) -> datetime:
    selected_date = datetime.strptime(date_value, "%Y-%m-%d")
    if not 0 <= hour <= 23 or not 0 <= minute <= 59 or not 0 <= second <= 59:
        raise ValueError("Enter a valid UTC time.")
    return datetime(
        selected_date.year,
        selected_date.month,
        selected_date.day,
        hour,
        minute,
        second,
        tzinfo=timezone.utc,
    )


def _subpoint_geojson(
    sub_point: Tuple[float, float],
    observer: Tuple[float, float],
    bearing: float,
    distance_m: float,
    sub_label: str,
    observer_label: str,
    popup_subject: str,
    segments: int = 80,
) -> Dict[str, Any]:
    sub_lat, sub_lon = sub_point
    obs_lat, obs_lon = observer
    lon_delta = ((obs_lon - sub_lon + 180) % 360) - 180
    center_lon = ((sub_lon + lon_delta / 2 + 180) % 360) - 180
    center_lat = (sub_lat + obs_lat) / 2
    zoom = max(2, min(15, int(-1.36 * math.log(max(distance_m / 1000, 1)) + 14)))
    sub_mgrs = zf.LL2MGRS(sub_lat, sub_lon)[1]
    observer_mgrs = zf.LL2MGRS(obs_lat, obs_lon)[1]

    route = _sample_geodesic_lonlat(obs_lat, obs_lon, bearing, distance_m, sub_point, segments=segments)
    features: List[Dict[str, Any]] = [
        {
            "type": "Feature",
            "properties": {
                "kind": "sub-point",
                "label": sub_label,
                "popup": f"{sub_label} MGRS: {sub_mgrs}",
                "color": "#f59e0b",
                "radius": 9,
            },
            "geometry": {"type": "Point", "coordinates": [sub_lon, sub_lat]},
        },
        {
            "type": "Feature",
            "properties": {
                "kind": "observer",
                "label": observer_label,
                "popup": f"{observer_label} MGRS: {observer_mgrs}",
                "color": "#1976d2",
                "radius": 8,
            },
            "geometry": {"type": "Point", "coordinates": [obs_lon, obs_lat]},
        },
    ]
    for part in zf.split_antimeridian_line(route):
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "kind": "bearing",
                    "color": "#e32636",
                    "width": 3,
                    "popup": f"Azimuth to {popup_subject}: {bearing:.2f} degrees",
                },
                "geometry": {"type": "LineString", "coordinates": part},
            }
        )

    bounds = route + [[sub_lon, sub_lat], [obs_lon, obs_lat]]
    return {
        "geojson": {"type": "FeatureCollection", "features": features},
        "center": [center_lon, center_lat],
        "bounds": bounds,
        "zoom": zoom,
    }


# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------

class LookupRequest(BaseModel):
    query: str


class LL2MGRSRequest(BaseModel):
    lat: float
    lon: float


class MGRSRequest(BaseModel):
    mgrs: str


class DeflectionRequest(BaseModel):
    aof: float
    lpmgrs: str
    ipmgrs: str


class PointToPointRequest(BaseModel):
    launch_mgrs: str
    impact_mgrs: str


class PolarRequest(BaseModel):
    launch_mgrs: str
    azimuth_mils: float
    distance_meters: float


class ParseCoordsRequest(BaseModel):
    pasted: str


class SuggestVelocityRequest(BaseModel):
    launch_mgrs: str
    impact_mgrs: str
    mass: float


class AfatdsRequest(BaseModel):
    launch_mgrs: str
    impact_mgrs: str
    launch_altitude: float
    impact_altitude: float
    mass: float
    velocity: float
    aol: float
    angle_mode: str = Field(default="high")


class PhysicsRequest(BaseModel):
    launch_mgrs: str
    launch_altitude: float
    velocity: float
    launch_angle_mils: float
    mass_lbs: float
    diameter_mm: float
    gt_azimuth_mils: float
    aol_mils: float


class SunGridRequest(BaseModel):
    date: str
    hour: int
    minute: int
    second: int
    azimuth: float
    vertical_angle: float


class SunNorthRequest(BaseModel):
    date: str
    hour: int
    minute: int
    second: int
    mgrs: str


class CelestialGridRequest(BaseModel):
    object_name: str
    date: str
    hour: int
    minute: int
    second: int
    azimuth: float
    altitude: float


class CelestialNorthRequest(BaseModel):
    object_name: str
    date: str
    hour: int
    minute: int
    second: int
    mgrs: str


class JadocsUploadRequest(BaseModel):
    contents: str
    filename: str


class JadocsProcessRequest(BaseModel):
    contents: str
    filename: str
    sheet: Optional[str] = None
    impact_mgrs: str
    name_col: str
    description_col: str
    type_col: str
    lat_col: str
    lon_col: str


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    return {"status": "ok", "celestial_objects": CELESTIAL_OBJECTS}


@app.post("/api/lookup")
def api_lookup(req: LookupRequest):
    query = req.query.strip()
    if len(query) < 1:
        raise HTTPException(status_code=400, detail="Enter a place or address to search.")
    if not (os.getenv("GOOGLE_MAPS_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        _load_local_env(APP_ROOT / ".env")
    try:
        place = zf.lookup(query)
        alt = zf.elevation(place[1], place[2])
        return {
            "address": place[0],
            "lat": float(place[1]),
            "lon": float(place[2]),
            "mgrs": place[3],
            "altitude": round(float(alt), 2),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/convert/ll2mgrs")
def api_ll2mgrs(req: LL2MGRSRequest):
    try:
        if not -90 <= req.lat <= 90 or not -180 <= req.lon <= 180:
            raise ValueError("Latitude must be -90 to 90 and longitude -180 to 180.")
        utm, mgrs = zf.LL2MGRS(float(req.lat), float(req.lon))
        ip_utm, ip_mgrs = zf.LL2MGRS(float(req.lat) + 0.1, float(req.lon) + 0.1)
        return {
            "utm": utm,
            "mgrs": mgrs,
            "impact_utm": ip_utm,
            "impact_mgrs": ip_mgrs,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/convert/mgrs2ll")
def api_mgrs2ll(req: MGRSRequest):
    try:
        utm, lat, lon = zf.MGRS2LL(req.mgrs.strip())
        elev = round(float(zf.elevation(lat, lon)), 2)
        return {
            "utm": utm,
            "lat": float(lat),
            "lon": float(lon),
            "elevation": elev,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/deflection")
def api_deflection(req: DeflectionRequest):
    try:
        lp = zf.MGRS2LL(req.lpmgrs.strip())
        ip = zf.MGRS2LL(req.ipmgrs.strip())
        distance, bearing_deg = zf.LLDist(lp[1], lp[2], ip[1], ip[2])
        azimuth_mils = bearing_deg * 3200 / 180
        diff = round(float(req.aof) - azimuth_mils + 3200, 0)
        if diff < 0:
            diff += 6400

        azimuth_bearing = float(req.aof) * 180 / 3200
        route = _sample_geodesic_lonlat(lp[1], lp[2], bearing_deg, distance, (ip[1], ip[2]), segments=80)
        azimuth_line = _sample_geodesic_lonlat(lp[1], lp[2], azimuth_bearing, 30000, segments=80)
        ring = _sample_ring_lonlat(lp[1], lp[2], 30000, segments=96)

        overlays = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"kind": "azimuth"},
                    "geometry": {"type": "MultiLineString", "coordinates": zf.split_antimeridian_line(azimuth_line)},
                },
                {
                    "type": "Feature",
                    "properties": {"kind": "gtl"},
                    "geometry": {"type": "MultiLineString", "coordinates": zf.split_antimeridian_line(route)},
                },
                {
                    "type": "Feature",
                    "properties": {"kind": "range"},
                    "geometry": {"type": "MultiLineString", "coordinates": zf.split_antimeridian_line(ring)},
                },
                {
                    "type": "Feature",
                    "properties": {"kind": "start", "label": "Start Point", "mgrs": req.lpmgrs.strip()},
                    "geometry": {"type": "Point", "coordinates": [float(lp[2]), float(lp[1])]},
                },
                {
                    "type": "Feature",
                    "properties": {"kind": "end", "label": "End Point", "mgrs": req.ipmgrs.strip()},
                    "geometry": {"type": "Point", "coordinates": [float(ip[2]), float(ip[1])]},
                },
            ],
        }
        return {
            "start": {"utm": lp[0], "lat": float(lp[1]), "lon": float(lp[2])},
            "end": {"utm": ip[0], "lat": float(ip[1]), "lon": float(ip[2])},
            "distance_m": int(distance),
            "bearing_deg": round(float(bearing_deg), 2),
            "azimuth_mils": round(float(azimuth_mils), 2),
            "deflection_mils": float(diff),
            "center": [float(lp[2]), float(lp[1])],
            "overlays": overlays,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/point-to-point")
def api_point_to_point(req: PointToPointRequest):
    try:
        launch = zf.MGRS2LL(req.launch_mgrs.strip())
        impact = zf.MGRS2LL(req.impact_mgrs.strip())
        distance, launch_bearing = zf.LLDist(launch[1], launch[2], impact[1], impact[2])
        _, impact_bearing = zf.LLDist(impact[1], impact[2], launch[1], launch[2])
        launch_mils = launch_bearing * 3200 / 180
        impact_mils = impact_bearing * 3200 / 180

        route = _sample_geodesic_lonlat(
            launch[1], launch[2], launch_bearing, distance, (impact[1], impact[2]), segments=100
        )
        route_data = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"kind": "route"},
                    "geometry": {"type": "MultiLineString", "coordinates": zf.split_antimeridian_line(route)},
                },
                {
                    "type": "Feature",
                    "properties": {"kind": "launch", "label": "Launch Point"},
                    "geometry": {"type": "Point", "coordinates": [float(launch[2]), float(launch[1])]},
                },
                {
                    "type": "Feature",
                    "properties": {"kind": "impact", "label": "Impact Point"},
                    "geometry": {"type": "Point", "coordinates": [float(impact[2]), float(impact[1])]},
                },
            ],
        }
        return {
            "launch": {"utm": launch[0], "lat": float(launch[1]), "lon": float(launch[2])},
            "impact": {"utm": impact[0], "lat": float(impact[1]), "lon": float(impact[2])},
            "distance_m": round(float(distance)),
            "launch_bearing_deg": round(float(launch_bearing), 2),
            "launch_azimuth_mils": round(float(launch_mils), 2),
            "impact_bearing_deg": round(float(impact_bearing), 2),
            "impact_azimuth_mils": round(float(impact_mils), 2),
            "overlays": route_data,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/polar")
def api_polar(req: PolarRequest):
    try:
        if req.distance_meters < 0:
            raise ValueError("Distance must be zero or greater.")
        launch = zf.MGRS2LL(req.launch_mgrs.strip())
        launch_lat, launch_lon = float(launch[1]), float(launch[2])
        launch_bearing = float(req.azimuth_mils) * 180 / 3200
        impact_lat, impact_lon = zf.vPolar(launch_lat, launch_lon, launch_bearing, float(req.distance_meters))
        _, impact_bearing = zf.LLDist(impact_lat, impact_lon, launch_lat, launch_lon)
        impact_mgrs = zf.LL2MGRS(impact_lat, impact_lon)[1]
        impact_mils = impact_bearing * 3200 / 180

        lon_delta = ((impact_lon - launch_lon + 180) % 360) - 180
        zoom = max(2.0, min(15.0, -1.36 * math.log(max(float(req.distance_meters), 1.0) / 1000.0) + 15.0))
        center = [((launch_lon + lon_delta / 2 + 180) % 360) - 180, (launch_lat + impact_lat) / 2]

        route = _sample_geodesic_lonlat(
            launch_lat, launch_lon, launch_bearing, float(req.distance_meters), (impact_lat, impact_lon), segments=100
        )
        route_data = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"kind": "trajectory"},
                    "geometry": {"type": "MultiLineString", "coordinates": zf.split_antimeridian_line(route)},
                },
                {
                    "type": "Feature",
                    "properties": {"kind": "launch", "label": "Launch Point", "mgrs": req.launch_mgrs.strip()},
                    "geometry": {"type": "Point", "coordinates": [launch_lon, launch_lat]},
                },
                {
                    "type": "Feature",
                    "properties": {"kind": "impact", "label": "Impact Point", "mgrs": impact_mgrs},
                    "geometry": {"type": "Point", "coordinates": [float(impact_lon), float(impact_lat)]},
                },
            ],
        }
        return {
            "launch": {"lat": launch_lat, "lon": launch_lon},
            "impact": {"lat": float(impact_lat), "lon": float(impact_lon), "mgrs": impact_mgrs},
            "distance_m": float(req.distance_meters),
            "launch_bearing_deg": round(float(launch_bearing), 2),
            "launch_azimuth_mils": round(float(req.azimuth_mils), 2),
            "impact_bearing_deg": round(float(impact_bearing), 2),
            "impact_azimuth_mils": round(float(impact_mils), 2),
            "center": center,
            "zoom": round(zoom, 2),
            "overlays": route_data,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/afatds/parse-coords")
def api_afatds_parse_coords(req: ParseCoordsRequest):
    values = re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", req.pasted or "")
    if len(values) < 2:
        raise HTTPException(status_code=400, detail="Could not find latitude and longitude in the pasted text.")
    try:
        latitude, longitude = float(values[0]), float(values[1])
        if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
            raise ValueError("Latitude or longitude is outside its valid range.")
        mgrs = zf.LL2MGRS(latitude, longitude)[1]
        return {"lat": latitude, "lon": longitude, "mgrs": mgrs}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/afatds/suggest-velocity")
def api_afatds_suggest_velocity(req: SuggestVelocityRequest):
    try:
        launch = zf.MGRS2LL(req.launch_mgrs.strip())
        impact = zf.MGRS2LL(req.impact_mgrs.strip())
        distance, _ = zf.LLDist(launch[1], launch[2], impact[1], impact[2])
        mass = float(req.mass)
        if distance <= 12000:
            velocity = -2.305882 * mass + 806.6588
        elif distance <= 18000:
            velocity = -2.105882 * mass + 899.9588
        else:
            velocity = -2.447059 * mass + 1043.271
        return {"distance_m": float(distance), "velocity": round(float(velocity), 1)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/afatds")
def api_afatds(req: AfatdsRequest):
    try:
        launch = zf.MGRS2LL(req.launch_mgrs.strip())
        impact = zf.MGRS2LL(req.impact_mgrs.strip())
        launch_lat, launch_lon = float(launch[1]), float(launch[2])
        impact_lat, impact_lon = float(impact[1]), float(impact[2])
        range_m, azimuth_deg = zf.LLDist(launch_lat, launch_lon, impact_lat, impact_lon)
        launch_mils = azimuth_deg * 3200 / 180

        high_angle = req.angle_mode == "high"
        solver = zf.MLAHshot if high_angle else zf.MLALshot
        solution = solver(
            launch_lat,
            float(req.launch_altitude),
            float(req.impact_altitude),
            float(req.mass),
            launch_mils,
            float(req.aol),
            float(req.velocity),
            range_m,
        )
        mass_kg = float(req.mass) / 2.2
        diameter_mm = 155.0
        area = math.pi * (diameter_mm / 2000.0) ** 2
        spin_rate = float(req.velocity) / (20.0 * diameter_mm / 1000.0)
        spin_velocity = spin_rate * 2.0 * math.pi
        elevation_deg = float(solution[0]) / 3200.0 * 180.0

        motion = zf.projectile_motion_with_drag(
            float(req.velocity),
            elevation_deg,
            mass_kg,
            0.25,
            area,
            launch_lat,
            azimuth_deg,
            float(req.launch_altitude),
            float(req.impact_altitude),
            spin_velocity,
        )
        _, _, _, _, times, x_vals, y_vals, z_vals, _, _, _, v_mag, qe = motion

        n_pts = len(y_vals)
        horizontal_scale = range_m / max(float(x_vals[-1]), 1e-6)
        end_altitude_correction = float(req.impact_altitude) - float(y_vals[-1])
        corrected_heights = [
            float(altitude) + index / max(n_pts - 1, 1) * end_altitude_correction
            for index, altitude in enumerate(y_vals)
        ]

        sample_indices = _downsample_indices(n_pts, 260)
        trajectory = []
        flight_path = []
        max_x_raw = max(float(x_vals[-1]), 1e-6)
        for idx in sample_indices:
            raw_x = float(x_vals[idx])
            alt = float(corrected_heights[idx])
            raw_z = float(z_vals[idx])
            progress = raw_x / max_x_raw
            dist = range_m if idx == n_pts - 1 else raw_x * horizontal_scale
            drift = raw_z * horizontal_scale
            trajectory.append({"time": round(float(times[idx]), 2), "distance": round(dist, 2), "height": round(alt, 2)})
            if idx == n_pts - 1:
                flight_path.append([impact_lon, impact_lat, float(req.impact_altitude), 1.0])
            else:
                travel_distance = math.hypot(dist, drift)
                travel_bearing = azimuth_deg + math.degrees(math.atan2(drift, dist))
                lat_p, lon_p = zf.vPolar(launch_lat, launch_lon, travel_bearing, travel_distance)
                flight_path.append([float(lon_p), float(lat_p), alt, float(progress)])

        lay_bearing = float(req.aol) * 180.0 / 3200.0
        route = _sample_geodesic_lonlat(launch_lat, launch_lon, azimuth_deg, range_m, (impact_lat, impact_lon), segments=80)
        lay_line = _sample_geodesic_lonlat(launch_lat, launch_lon, lay_bearing, 20000, segments=80)
        ring = _sample_ring_lonlat(launch_lat, launch_lon, 20000, segments=96)

        overlays = {
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "properties": {"kind": "gtl"}, "geometry": {"type": "MultiLineString", "coordinates": zf.split_antimeridian_line(route)}},
                {"type": "Feature", "properties": {"kind": "lay"}, "geometry": {"type": "MultiLineString", "coordinates": zf.split_antimeridian_line(lay_line)}},
                {"type": "Feature", "properties": {"kind": "range"}, "geometry": {"type": "MultiLineString", "coordinates": zf.split_antimeridian_line(ring)}},
                {"type": "Feature", "properties": {"kind": "launch", "label": "Launch Point"}, "geometry": {"type": "Point", "coordinates": [launch_lon, launch_lat]}},
                {"type": "Feature", "properties": {"kind": "impact", "label": "Impact Point"}, "geometry": {"type": "Point", "coordinates": [impact_lon, impact_lat]}},
            ],
        }

        tail_idx = -10 if len(v_mag) >= 10 else -1
        return {
            "range_m": float(range_m),
            "launch_bearing_deg": round(float(azimuth_deg), 2),
            "launch_azimuth_mils": round(float(launch_mils), 2),
            "max_ord_m": int(solution[1]),
            "time_of_flight_s": int(solution[2]),
            "qe_mils": int(solution[0]),
            "deflection_mils": int(solution[4]),
            "drift_mils": int(solution[3]),
            "final_velocity_ms": int(v_mag[tail_idx]),
            "final_qe_mils": int(qe[tail_idx]),
            "launch": [launch_lon, launch_lat],
            "impact": [impact_lon, impact_lat],
            "launch_altitude": float(req.launch_altitude),
            "impact_altitude": float(req.impact_altitude),
            "overlays": overlays,
            "flight_path": flight_path,
            "trajectory": trajectory,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/physics")
def api_physics(req: PhysicsRequest):
    try:
        launch = zf.MGRS2LL(req.launch_mgrs.strip())
        launch_lat, launch_lon = float(launch[1]), float(launch[2])
        launch_altitude = float(req.launch_altitude)
        velocity = float(req.velocity)
        launch_angle_mils = float(req.launch_angle_mils)
        mass_lbs = float(req.mass_lbs)
        diameter_mm = float(req.diameter_mm)
        gt_azimuth_mils = float(req.gt_azimuth_mils)
        aol_mils = float(req.aol_mils)

        if velocity <= 0 or mass_lbs <= 0 or diameter_mm <= 0:
            raise ValueError("Velocity, mass, and diameter must be greater than zero.")

        launch_angle_deg = launch_angle_mils * 180.0 / 3200.0
        gt_azimuth_deg = gt_azimuth_mils * 180.0 / 3200.0
        mass_kg = mass_lbs / 2.2
        area = math.pi * (diameter_mm / 2000.0) ** 2
        spin_rate = velocity / (20.0 * diameter_mm / 1000.0)
        spin_velocity = spin_rate * 2.0 * math.pi

        motion = zf.projectile_motion_with_drag(
            velocity,
            launch_angle_deg,
            mass_kg,
            0.25,
            area,
            launch_lat,
            gt_azimuth_deg,
            launch_altitude,
            launch_altitude,
            spin_velocity,
        )
        _, final_x, _, _, times, x_values, y_values, z_values, vx, vy, vz, speed, qe = motion

        model_range, max_ordinate, model_tof, model_drift, deflection = zf.MLshot(
            launch_lat,
            launch_altitude,
            launch_altitude,
            mass_lbs,
            gt_azimuth_mils,
            aol_mils,
            launch_angle_mils,
            velocity,
        )

        data = pd.DataFrame(
            {
                "t": np.asarray(times, dtype=float),
                "x": np.asarray(x_values, dtype=float),
                "y": np.asarray(y_values, dtype=float),
                "z": np.asarray(z_values, dtype=float),
                "vx": np.asarray(vx, dtype=float),
                "vy": np.asarray(vy, dtype=float),
                "vz": np.asarray(vz, dtype=float),
                "QE": np.asarray(qe, dtype=float),
                "v_mag": np.asarray(speed, dtype=float),
            }
        )
        if len(data) < 2:
            raise ValueError("The projectile model returned too few trajectory points.")
        if data["t"].max() <= 0 or data["x"].max() <= 0:
            raise ValueError("The projectile model did not produce a valid flight path.")

        model_range = float(model_range)
        max_ordinate = float(max_ordinate)
        model_tof = float(model_tof)
        model_drift = float(model_drift)
        if model_range <= 0:
            raise ValueError("The physics model returned an invalid range.")

        data["t2"] = data["t"] / data["t"].max() * model_tof
        data["x2"] = data["x"] / data["x"].max() * model_range
        height_gain = data["y"] - launch_altitude
        max_height_gain = float(height_gain.max())
        if max_height_gain > 0:
            data["y2"] = height_gain / max_height_gain * (max_ordinate - launch_altitude) + launch_altitude
        else:
            data["y2"] = data["y"]
        height_correction = launch_altitude - float(data["y2"].iloc[-1])
        data["y2"] += data["x2"] / model_range * height_correction

        data["drift_calc"] = np.arctan2(data["z"], data["x"]) / math.pi * 3200.0
        drift_window = data["drift_calc"].iloc[-5:]
        window_max = float(drift_window.max())
        if abs(window_max) > 1e-9:
            data["drift_mils"] = data["drift_calc"] / window_max * model_drift
        else:
            data["drift_mils"] = np.linspace(0, model_drift, len(data))
        data["z2"] = data["x2"] * np.tan(data["drift_mils"] / 3200.0 * math.pi)
        data["dx"] = data["x2"].diff()
        data["dy"] = data["y2"].diff()
        data["dt"] = data["t2"].diff()
        data["qe2"] = np.arctan2(data["dy"], data["dx"]) / math.pi * 3200.0
        data["v2"] = np.hypot(data["dy"], data["dx"]) / data["dt"].replace(0, np.nan)

        sample_index = max(0, len(data) - 10)
        final_velocity = data["v2"].iloc[sample_index]
        final_qe = data["qe2"].iloc[sample_index]
        if pd.isna(final_velocity):
            final_velocity = velocity
        if pd.isna(final_qe):
            final_qe = launch_angle_mils

        impact_bearing = (gt_azimuth_deg + model_drift / 3200.0 * 180.0) % 360.0
        impact_lat, impact_lon = zf.vPolar(launch_lat, launch_lon, impact_bearing, float(final_x))
        impact_mgrs = zf.LL2MGRS(impact_lat, impact_lon)[1]

        sample_indices = _downsample_indices(len(data), 260)
        trajectory = []
        flight_path = []
        last_idx = len(data) - 1
        for idx in sample_indices:
            row = data.iloc[idx]
            x2_val = float(row["x2"])
            y2_val = float(row["y2"])
            z2_val = float(row["z2"])
            trajectory.append({"distance": round(x2_val, 2), "height": round(y2_val, 2)})
            if idx == last_idx:
                flight_path.append([float(impact_lon), float(impact_lat), launch_altitude, 1.0])
            else:
                progress = min(max(x2_val / model_range, 0.0), 1.0)
                along_track = progress * float(final_x)
                lateral_drift = z2_val * float(final_x) / model_range
                path_distance = math.hypot(along_track, lateral_drift)
                path_bearing = gt_azimuth_deg + math.degrees(math.atan2(lateral_drift, along_track))
                lat_p, lon_p = zf.vPolar(launch_lat, launch_lon, path_bearing, path_distance)
                flight_path.append([float(lon_p), float(lat_p), y2_val, float(progress)])

        overlays = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"kind": "ground-track"},
                    "geometry": {"type": "LineString", "coordinates": [[launch_lon, launch_lat], [float(impact_lon), float(impact_lat)]]},
                },
                {
                    "type": "Feature",
                    "properties": {"kind": "launch", "label": f"Launch Point ({req.launch_mgrs.strip()})"},
                    "geometry": {"type": "Point", "coordinates": [launch_lon, launch_lat]},
                },
                {
                    "type": "Feature",
                    "properties": {"kind": "impact", "label": f"Impact Point ({impact_mgrs})"},
                    "geometry": {"type": "Point", "coordinates": [float(impact_lon), float(impact_lat)]},
                },
            ],
        }

        table_indices = np.linspace(0, len(data) - 1, min(12, len(data)), dtype=int)
        samples = []
        for idx in table_indices:
            row = data.iloc[int(idx)]
            samples.append(
                {
                    "t2": round(float(row["t2"]), 2) if pd.notna(row["t2"]) else None,
                    "x2": round(float(row["x2"]), 2) if pd.notna(row["x2"]) else None,
                    "y2": round(float(row["y2"]), 2) if pd.notna(row["y2"]) else None,
                    "z2": round(float(row["z2"]), 2) if pd.notna(row["z2"]) else None,
                    "v2": round(float(row["v2"]), 2) if pd.notna(row["v2"]) else None,
                    "qe2": round(float(row["qe2"]), 2) if pd.notna(row["qe2"]) else None,
                }
            )

        return {
            "model_range_m": model_range,
            "max_ordinate_m": max_ordinate,
            "time_of_flight_s": round(model_tof, 1),
            "launch_angle_deg": round(launch_angle_deg, 2),
            "launch_angle_mils": round(launch_angle_mils, 2),
            "drift_mils": round(model_drift, 2),
            "deflection_mils": round(float(deflection), 2),
            "drift_distance_m": round(float(data["z2"].iloc[sample_index]), 2),
            "final_velocity_ms": round(float(final_velocity), 2),
            "final_qe_mils": round(float(final_qe), 2),
            "launch": {"lat": launch_lat, "lon": launch_lon, "altitude": launch_altitude},
            "impact": {"lat": float(impact_lat), "lon": float(impact_lon), "mgrs": impact_mgrs},
            "overlays": overlays,
            "flight_path": flight_path,
            "trajectory": trajectory,
            "samples": samples,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/sun-grid")
def api_sun_grid(req: SunGridRequest):
    try:
        utc_time = _validate_utc(req.date, req.hour, req.minute, req.second)
        if not 0 <= req.azimuth <= 360 or not 0 <= req.vertical_angle <= 90:
            raise ValueError("Azimuth must be 0–360° and vertical angle must be 0–90°.")

        sub = zf.subsolar([utc_time.year, utc_time.month, utc_time.day, req.hour, req.minute, req.second])
        subsolar = (float(sub[0]), float(sub[1]))
        distance_km = (90.0 - float(req.vertical_angle)) / 360.0 * 2.0 * 6371.0 * math.pi
        distance_m = distance_km * 1000.0
        if distance_m <= 1e-6:
            observer = subsolar
        else:
            observer_result = zf.revVpolar(subsolar[0], subsolar[1], float(req.azimuth), distance_m)
            observer = (float(observer_result[0]), (float(observer_result[1]) + 540.0) % 360.0 - 180.0)

        distance_check, bearing_to_sun = zf.LLDist(observer[0], observer[1], subsolar[0], subsolar[1])
        sun_mgrs = zf.LL2MGRS(*subsolar)[1]
        observer_mgrs = zf.LL2MGRS(*observer)[1]
        map_data = _subpoint_geojson(
            subsolar,
            observer,
            float(bearing_to_sun),
            distance_m,
            sub_label="Subsolar Point",
            observer_label="Observer",
            popup_subject="Sun",
            segments=80,
        )
        # Keep popup azimuth matching Dash's f_sungrid (observed azimuth)
        for feat in map_data["geojson"]["features"]:
            if feat["properties"].get("kind") == "bearing":
                feat["properties"]["popup"] = f"Azimuth to Sun: {float(req.azimuth):.2f} degrees"

        return {
            "utc_time": f"{req.date} {req.hour:02d}:{req.minute:02d}:{req.second:02d}",
            "subsolar": {"lat": subsolar[0], "lon": subsolar[1], "mgrs": sun_mgrs},
            "observer": {"lat": observer[0], "lon": observer[1], "mgrs": observer_mgrs},
            "distance_m": round(float(distance_check)),
            "azimuth_to_sun_deg": round(float(bearing_to_sun), 2),
            "map": map_data,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/sun-north")
def api_sun_north(req: SunNorthRequest):
    try:
        location = zf.MGRS2LL(req.mgrs.strip())
        observer = (float(location[1]), float(location[2]))
        utc_time = _validate_utc(req.date, req.hour, req.minute, req.second)

        when = (utc_time.year, utc_time.month, utc_time.day, req.hour, req.minute, req.second, 0)
        sub_res = zf.subsolar(list(when[:6]))
        subsolar = (float(sub_res[0]), float(sub_res[1]))
        distance_m, bearing = zf.LLDist(observer[0], observer[1], subsolar[0], subsolar[1])
        elevation = float(zf.sunpos(when, observer, True)[1])
        sun_mgrs = zf.LL2MGRS(*subsolar)[1]
        observer_mgrs = zf.LL2MGRS(*observer)[1]
        map_data = _subpoint_geojson(
            subsolar,
            observer,
            float(bearing),
            float(distance_m),
            sub_label="Subsolar Point",
            observer_label="Observer",
            popup_subject="Sun",
            segments=100,
        )
        return {
            "utc_time": f"{req.date} {req.hour:02d}:{req.minute:02d}:{req.second:02d}",
            "subsolar": {"lat": subsolar[0], "lon": subsolar[1], "mgrs": sun_mgrs},
            "observer": {"lat": observer[0], "lon": observer[1], "mgrs": observer_mgrs},
            "distance_m": round(float(distance_m)),
            "azimuth_to_sun_deg": round(float(bearing), 2),
            "elevation_to_sun_deg": round(float(elevation), 2),
            "map": map_data,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/celestial-grid")
def api_celestial_grid(req: CelestialGridRequest):
    try:
        utc_time = _validate_utc(req.date, req.hour, req.minute, req.second)
        if not 0 <= req.azimuth <= 360 or not -90 <= req.altitude <= 90:
            raise ValueError("Azimuth must be 0–360° and altitude must be −90–90°.")

        origin = ephem.Observer()
        origin.lat, origin.lon = "0", "0"
        origin.date = ephem.Date(utc_time)
        body = _celestial_body(req.object_name)
        body.compute(origin)
        body_azimuth = math.degrees(float(body.az)) % 360.0
        body_altitude = math.degrees(float(body.alt))

        sub_celestial_distance = 40050.0 * (90.0 - body_altitude) / 360.0 * 1000.0
        sub_celestial_raw = zf.vPolar(0, 0, body_azimuth, sub_celestial_distance)
        sub_celestial = (float(sub_celestial_raw[0]), float(sub_celestial_raw[1]))

        observer_distance = 40050.0 * (90.0 - float(req.altitude)) / 360.0 * 1000.0
        observer_result = zf.revVpolar(sub_celestial[0], sub_celestial[1], float(req.azimuth), observer_distance)
        observer = (float(observer_result[0]), (float(observer_result[1]) + 540.0) % 360.0 - 180.0)

        distance_check, bearing_to_object = zf.LLDist(observer[0], observer[1], sub_celestial[0], sub_celestial[1])
        map_data = _subpoint_geojson(
            sub_celestial,
            observer,
            float(bearing_to_object),
            float(distance_check),
            sub_label=f"{req.object_name} sub-point",
            observer_label="Estimated observer",
            popup_subject=req.object_name,
            segments=80,
        )
        return {
            "utc_time": utc_time.strftime("%Y-%m-%d %H:%M:%S"),
            "object_name": req.object_name,
            "body_azimuth_deg": round(float(body_azimuth), 2),
            "body_altitude_deg": round(float(body_altitude), 2),
            "sub_celestial": {
                "lat": sub_celestial[0],
                "lon": sub_celestial[1],
                "mgrs": zf.LL2MGRS(*sub_celestial)[1],
            },
            "observer": {
                "lat": observer[0],
                "lon": observer[1],
                "mgrs": zf.LL2MGRS(*observer)[1],
            },
            "distance_m": round(float(distance_check)),
            "bearing_to_object_deg": round(float(bearing_to_object), 2),
            "map": map_data,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/celestial-north")
def api_celestial_north(req: CelestialNorthRequest):
    try:
        location = zf.MGRS2LL(req.mgrs.strip())
        observer_lat, observer_lon = float(location[1]), float(location[2])
        utc_time = _validate_utc(req.date, req.hour, req.minute, req.second)

        origin = ephem.Observer()
        origin.lat, origin.lon = math.radians(observer_lat), math.radians(observer_lon)
        origin.date = ephem.Date(utc_time)
        body = _celestial_body(req.object_name)
        body.compute(origin)
        azimuth = math.degrees(float(body.az)) % 360.0
        altitude = math.degrees(float(body.alt))

        sub_point_distance = 40050.0 * (90.0 - altitude) / 360.0 * 1000.0
        sub_raw = zf.vPolar(observer_lat, observer_lon, azimuth, sub_point_distance)
        sub_point = (float(sub_raw[0]), float(sub_raw[1]))

        observer_mgrs = zf.LL2MGRS(observer_lat, observer_lon)[1]
        point_mgrs = zf.LL2MGRS(*sub_point)[1]
        map_data = _subpoint_geojson(
            sub_point,
            (observer_lat, observer_lon),
            float(azimuth),
            float(sub_point_distance),
            sub_label=f"{req.object_name} sub-point",
            observer_label="Observer",
            popup_subject=req.object_name,
            segments=80,
        )
        return {
            "utc_time": utc_time.strftime("%Y-%m-%d %H:%M:%S"),
            "object_name": req.object_name,
            "azimuth_deg": round(float(azimuth), 2),
            "altitude_deg": round(float(altitude), 2),
            "observer": {"lat": observer_lat, "lon": observer_lon, "mgrs": observer_mgrs},
            "sub_celestial": {"lat": sub_point[0], "lon": sub_point[1], "mgrs": point_mgrs},
            "distance_m": round(float(sub_point_distance)),
            "map": map_data,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/jadocs/upload")
def api_jadocs_upload(req: JadocsUploadRequest):
    try:
        sheets, frames = _decode_workbook(req.contents, req.filename)
        sheet_list = sheets or []
        selected_sheet = sheet_list[0] if sheet_list else None
        columns_by_sheet = {name: [str(col) for col in df.columns] for name, df in frames.items()}
        frame = frames[selected_sheet or "CSV"]
        columns = [str(col) for col in frame.columns]

        def guess(*terms: str) -> Optional[str]:
            return next(
                (column for column in columns if any(term in column.lower() for term in terms)),
                columns[0] if columns else None,
            )

        return {
            "filename": req.filename,
            "sheets": sheet_list,
            "selected_sheet": selected_sheet,
            "columns_by_sheet": columns_by_sheet,
            "row_count": len(frame),
            "guessed": {
                "name_col": guess("name", "location", "site"),
                "description_col": guess("description", "desc", "details"),
                "type_col": guess("type", "category"),
                "lat_col": guess("latitude", "lat"),
                "lon_col": guess("longitude", "lon", "lng"),
            },
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/jadocs/process")
def api_jadocs_process(req: JadocsProcessRequest):
    try:
        sheets, frames = _decode_workbook(req.contents, req.filename)
        frame = frames[req.sheet] if (sheets and req.sheet in frames) else frames.get("CSV")
        if frame is None:
            raise ValueError("Selected sheet was not found in the uploaded file.")

        required = [req.name_col, req.description_col, req.type_col, req.lat_col, req.lon_col]
        if not all(required):
            raise ValueError("Choose a value for each column selector.")
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError("Selected columns are not present in this sheet. Check the sheet and column selections.")

        impact_data = zf.MGRS2LL(req.impact_mgrs.strip())
        impact_lat, impact_lon = float(impact_data[1]), float(impact_data[2])

        frame = frame.copy()
        frame[req.lat_col] = pd.to_numeric(frame[req.lat_col], errors="coerce")
        frame[req.lon_col] = pd.to_numeric(frame[req.lon_col], errors="coerce")
        frame = frame.dropna(subset=[req.lat_col, req.lon_col]).copy()
        frame = frame[frame[req.lat_col].between(-90, 90) & frame[req.lon_col].between(-180, 180)].copy()
        if frame.empty:
            raise ValueError("No rows contain valid latitude and longitude coordinates.")

        distances = [
            zf.LLDist(impact_lat, impact_lon, float(row[req.lat_col]), float(row[req.lon_col]))[0]
            for _, row in frame.iterrows()
        ]
        frame["Distance (meters)"] = [round(float(distance), 1) for distance in distances]
        frame = frame.sort_values("Distance (meters)")

        features: List[Dict[str, Any]] = [
            {
                "type": "Feature",
                "properties": {"kind": "impact", "label": "Impact Point", "details": "Impact Point"},
                "geometry": {"type": "Point", "coordinates": [impact_lon, impact_lat]},
            }
        ]
        for _, row in frame.iterrows():
            label = str(row.get(req.name_col, "Location")) if pd.notna(row.get(req.name_col)) else "Location"
            details = [label]
            if req.description_col in frame.columns and pd.notna(row.get(req.description_col)):
                details.append(str(row[req.description_col]))
            if req.type_col in frame.columns and pd.notna(row.get(req.type_col)):
                details.append(f"Type: {row[req.type_col]}")
            details.append(f"Distance: {float(row['Distance (meters)']):,.1f} m")
            features.append(
                {
                    "type": "Feature",
                    "properties": {"kind": "location", "label": label, "details": "\n".join(details)},
                    "geometry": {"type": "Point", "coordinates": [float(row[req.lon_col]), float(row[req.lat_col])]},
                }
            )

        columns = [str(col) for col in frame.columns]
        rows = [
            {str(col): _safe_json_value(val) for col, val in record.items()}
            for record in frame.to_dict("records")
        ]

        return {
            "message": f"Mapped {len(frame)} locations from {req.filename or 'file'}; invalid coordinate rows were skipped.",
            "impact": [impact_lon, impact_lat],
            "geojson": {"type": "FeatureCollection", "features": features},
            "columns": columns,
            "rows": rows,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Serve built React SPA (when frontend/dist exists)
# ---------------------------------------------------------------------------

if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
