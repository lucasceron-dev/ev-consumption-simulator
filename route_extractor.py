"""Route extraction, 50m Haversine resampling, elevation lookup, and local JSON caching."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polyline
import requests

from config import CACHE_DIR, get_google_api_key

ROUTES_API_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"
ELEVATION_API_URL = "https://maps.googleapis.com/maps/api/elevation/json"
PLACES_NEARBY_URL = "https://places.googleapis.com/v1/places:searchNearby"

SPEED_CATEGORY_FACTOR: dict[str, float] = {
    "NORMAL": 1.0,
    "SLOW": 0.55,
    "TRAFFIC_JAM": 0.25,
}


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance between two WGS84 coordinates in meters."""
    earth_radius_m = 6_371_000.0
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)

    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return float(earth_radius_m * c)


def _cache_path(origin: str, destination: str, cache_dir: str = CACHE_DIR) -> Path:
    """Return deterministic JSON cache file path for an origin-destination pair."""
    normalized = f"{origin.strip().lower()}|{destination.strip().lower()}"
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
    return Path(cache_dir) / f"route_{digest}.json"


def _to_waypoint(place: str) -> dict[str, Any]:
    """Convert an address string or 'lat,lon' pair into a Google Routes API waypoint."""
    parts = [p.strip() for p in place.split(",")]
    if len(parts) == 2:
        try:
            lat, lon = float(parts[0]), float(parts[1])
            if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
                return {"location": {"latLng": {"latitude": lat, "longitude": lon}}}
        except ValueError:
            pass
    return {"address": place}


def _fetch_route(origin: str, destination: str, api_key: str) -> dict[str, Any]:
    """Call Google Routes API v2 computeRoutes and return the primary route payload."""
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": api_key,
        "X-Goog-FieldMask": (
            "routes.duration,"
            "routes.distanceMeters,"
            "routes.polyline.encodedPolyline,"
            "routes.travelAdvisory.speedReadingIntervals,"
            "routes.legs.steps.distanceMeters,"
            "routes.legs.steps.staticDuration"
        ),
    }
    payload = {
        "origin": _to_waypoint(origin),
        "destination": _to_waypoint(destination),
        "travelMode": "DRIVE",
        "routingPreference": "TRAFFIC_AWARE",
        "extraComputations": ["TRAFFIC_ON_POLYLINE"],
    }

    resp = requests.post(ROUTES_API_URL, headers=headers, json=payload, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(
            f"Erro na Google Routes API ({resp.status_code}): {resp.text}"
        )

    data = resp.json()
    routes = data.get("routes")
    if not routes:
        raise RuntimeError(f"Nenhuma rota retornada pela Routes API: {data}")
    return routes[0]


def _build_point_speeds(
    coords: list[tuple[float, float]],
    base_speed_ms: float,
    intervals: list[dict[str, Any]],
    legs: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    """Assign target speed [m/s] per polyline point from leg steps and traffic intervals."""
    num_points = len(coords)
    speeds = np.full(num_points, base_speed_ms, dtype=float)

    # Map per-step speeds (urban vs highway) onto cumulative polyline distance
    steps: list[dict[str, Any]] = []
    for leg in legs or []:
        steps.extend(leg.get("steps", []))

    if steps and num_points >= 2:
        cum_s = np.zeros(num_points, dtype=float)
        for i in range(1, num_points):
            cum_s[i] = cum_s[i - 1] + haversine_m(
                coords[i - 1][0], coords[i - 1][1], coords[i][0], coords[i][1]
            )
        total_poly_m = float(cum_s[-1])

        step_ends: list[float] = []
        step_speeds: list[float] = []
        acc_dist = 0.0
        for st in steps:
            st_dist = float(st.get("distanceMeters", 0.0))
            st_dur = float(str(st.get("staticDuration", "0s")).rstrip("s") or 0.0)
            if st_dist <= 0.0:
                continue
            acc_dist += st_dist
            v_step = (st_dist / st_dur) if st_dur > 0.5 else base_speed_ms
            step_ends.append(acc_dist)
            step_speeds.append(float(np.clip(v_step, 4.0, 33.33)))

        if step_ends and acc_dist > 0.0 and total_poly_m > 0.0:
            scale = total_poly_m / acc_dist
            scaled_ends = np.asarray(step_ends, dtype=float) * scale
            step_idx = np.searchsorted(scaled_ends, cum_s, side="right")
            step_idx = np.clip(step_idx, 0, len(step_speeds) - 1)
            speeds = np.asarray([step_speeds[j] for j in step_idx], dtype=float)

    for interval in intervals:
        start_idx = int(interval.get("startPolylinePointIndex", 0))
        end_idx = int(interval.get("endPolylinePointIndex", start_idx))
        category = interval.get("speed", "NORMAL")
        factor = SPEED_CATEGORY_FACTOR.get(category, 1.0)
        start_idx = max(0, min(start_idx, num_points - 1))
        end_idx = max(start_idx, min(end_idx, num_points - 1))
        speeds[start_idx : end_idx + 1] = np.clip(
            speeds[start_idx : end_idx + 1] * factor, 3.0, 33.33
        )
    return speeds


def _resample_polyline(
    coords: list[tuple[float, float]],
    point_speeds: np.ndarray,
    step_m: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample decoded polyline coordinates and speeds at regular ~50 m Haversine intervals."""
    if len(coords) < 2:
        raise ValueError("Polilinha precisa de pelo menos 2 pontos para reamostragem.")

    cum_dist = [0.0]
    filtered_lats = [coords[0][0]]
    filtered_lons = [coords[0][1]]
    filtered_speeds = [point_speeds[0]]

    for i in range(1, len(coords)):
        d = haversine_m(filtered_lats[-1], filtered_lons[-1], coords[i][0], coords[i][1])
        if d > 1e-3:
            cum_dist.append(cum_dist[-1] + d)
            filtered_lats.append(coords[i][0])
            filtered_lons.append(coords[i][1])
            filtered_speeds.append(point_speeds[i])

    cum_arr = np.asarray(cum_dist, dtype=float)
    total_dist = float(cum_arr[-1])
    if total_dist <= 0.0:
        raise ValueError("Distância total da rota é zero após filtragem.")

    s_grid = np.arange(0.0, total_dist, step_m, dtype=float)
    if total_dist - s_grid[-1] > 1.0:
        s_grid = np.append(s_grid, total_dist)

    lats_res = np.interp(s_grid, cum_arr, np.asarray(filtered_lats, dtype=float))
    lons_res = np.interp(s_grid, cum_arr, np.asarray(filtered_lons, dtype=float))
    speeds_res = np.interp(s_grid, cum_arr, np.asarray(filtered_speeds, dtype=float))
    return s_grid, lats_res, lons_res, speeds_res


def _fetch_elevations(
    lats: np.ndarray,
    lons: np.ndarray,
    api_key: str,
    batch_size: int = 400,
) -> np.ndarray:
    """Query Google Maps Elevation API in batches of up to 400 coordinates."""
    elevations: list[float] = []
    n_points = len(lats)

    for start in range(0, n_points, batch_size):
        end = min(start + batch_size, n_points)
        locations_param = "|".join(
            f"{lats[i]:.6f},{lons[i]:.6f}" for i in range(start, end)
        )
        resp = requests.get(
            ELEVATION_API_URL,
            params={"locations": locations_param, "key": api_key},
            timeout=30,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"Erro na Google Elevation API ({resp.status_code}): {resp.text}"
            )
        payload = resp.json()
        if payload.get("status") != "OK":
            raise RuntimeError(
                f"Google Elevation API retornou status={payload.get('status')}: "
                f"{payload.get('error_message', '')}"
            )
        results = payload.get("results", [])
        if len(results) != (end - start):
            raise RuntimeError(
                f"Quantidade de elevações divergente: esperado {end - start}, recebido {len(results)}"
            )
        elevations.extend(float(item["elevation"]) for item in results)

    return np.asarray(elevations, dtype=float)


def _compute_grade(
    s_m: np.ndarray,
    elev_raw_m: np.ndarray,
    smooth_window: int = 21,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply centered moving-average smoothing (~1 km) to DEM elevation and compute road slope."""
    elev_smooth = (
        pd.Series(elev_raw_m)
        .rolling(window=smooth_window, center=True, min_periods=1)
        .mean()
        .to_numpy(dtype=float)
    )
    delta_s = np.diff(s_m, prepend=s_m[0])
    delta_h = np.diff(elev_smooth, prepend=elev_smooth[0])

    theta_rad = np.zeros_like(s_m, dtype=float)
    valid = delta_s > 1e-6
    theta_rad[valid] = np.arctan2(delta_h[valid], delta_s[valid])
    if len(theta_rad) > 1:
        theta_rad[0] = theta_rad[1]

    grade_pct = np.tan(theta_rad) * 100.0
    return elev_smooth, theta_rad, grade_pct


def _compute_curve_radius(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Estimate horizontal turning radius [m] at each point using Menger curvature."""
    n = len(lats)
    radii = np.full(n, 5000.0, dtype=float)
    if n < 3:
        return radii

    lat0_rad = np.radians(np.mean(lats))
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * np.cos(lat0_rad)

    x = (lons - lons[0]) * m_per_deg_lon
    y = (lats - lats[0]) * m_per_deg_lat

    dx1 = x[1:-1] - x[:-2]
    dy1 = y[1:-1] - y[:-2]
    dx2 = x[2:] - x[1:-1]
    dy2 = y[2:] - y[1:-1]
    dx3 = x[2:] - x[:-2]
    dy3 = y[2:] - y[:-2]

    a = np.hypot(dx1, dy1)
    b = np.hypot(dx2, dy2)
    c = np.hypot(dx3, dy3)
    twice_area = np.abs(dx1 * dy2 - dy1 * dx2)

    valid = (twice_area > 1e-3) & (a > 1.0) & (b > 1.0) & (c > 1.0)
    r_mid = np.full(n - 2, 5000.0, dtype=float)
    r_mid[valid] = (a[valid] * b[valid] * c[valid]) / (2.0 * twice_area[valid])
    radii[1:-1] = np.clip(r_mid, 25.0, 5000.0)
    radii[0] = radii[1]
    radii[-1] = radii[-2]

    return (
        pd.Series(radii)
        .rolling(window=3, center=True, min_periods=1)
        .mean()
        .to_numpy(dtype=float)
    )


def extract_route_profile(
    origin: str,
    destination: str,
    step_m: float = 50.0,
    use_cache: bool = True,
    cache_dir: str = CACHE_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract, resample, enrich with elevation, and cache a route profile.

    Returns:
        Tuple of (route_df, metadata_dict).
    """
    cache_file = _cache_path(origin, destination, cache_dir=cache_dir)
    if use_cache and cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        df = pd.DataFrame(cached["points"])
        if "curve_radius_m" not in df.columns:
            df["curve_radius_m"] = _compute_curve_radius(
                df["lat"].to_numpy(dtype=float),
                df["lon"].to_numpy(dtype=float),
            )
        return df, cached["metadata"]

    api_key = get_google_api_key()
    route = _fetch_route(origin, destination, api_key)

    encoded_poly = route["polyline"]["encodedPolyline"]
    coords = polyline.decode(encoded_poly)

    distance_api_m = float(route.get("distanceMeters", 0.0))
    duration_str = str(route.get("duration", "0s")).rstrip("s")
    duration_api_s = max(float(duration_str or 1.0), 1.0)
    base_speed_ms = float(np.clip(distance_api_m / duration_api_s, 5.0, 33.33))

    intervals = route.get("travelAdvisory", {}).get("speedReadingIntervals", [])
    legs = route.get("legs", [])
    point_speeds = _build_point_speeds(coords, base_speed_ms, intervals, legs=legs)

    s_m, lats, lons, target_speed_ms = _resample_polyline(
        coords, point_speeds, step_m=step_m
    )
    elev_raw_m = _fetch_elevations(lats, lons, api_key, batch_size=400)
    elev_smooth_m, theta_rad, grade_pct = _compute_grade(s_m, elev_raw_m)
    curve_radius_m = _compute_curve_radius(lats, lons)

    route_df = pd.DataFrame(
        {
            "distance_m": s_m,
            "lat": lats,
            "lon": lons,
            "elevation_raw_m": elev_raw_m,
            "elevation_m": elev_smooth_m,
            "theta_rad": theta_rad,
            "grade_pct": grade_pct,
            "target_speed_ms": target_speed_ms,
            "curve_radius_m": curve_radius_m,
        }
    )

    if route_df.isna().any().any():
        raise ValueError("Valores NaN detectados no perfil da rota extraída.")

    elev_gain_m = float(np.sum(np.maximum(np.diff(elev_smooth_m), 0.0)))
    metadata: dict[str, Any] = {
        "origin": origin,
        "destination": destination,
        "distance_api_m": distance_api_m,
        "distance_resampled_m": float(s_m[-1]),
        "duration_api_s": duration_api_s,
        "elevation_gain_m": elev_gain_m,
        "num_points": int(len(route_df)),
        "step_m": step_m,
    }

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_payload = {
        "metadata": metadata,
        "points": route_df.to_dict(orient="list"),
    }
    cache_file.write_text(json.dumps(cache_payload, ensure_ascii=False), encoding="utf-8")

    return route_df, metadata


def find_nearby_chargers(
    lat: float,
    lon: float,
    radius_m: float = 15_000.0,
    max_results: int = 5,
) -> list[dict[str, Any]]:
    """Query Google Places API (New) for EV charging stations near a coordinate."""
    api_key = get_google_api_key()
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": api_key,
        "X-Goog-FieldMask": (
            "places.displayName,"
            "places.formattedAddress,"
            "places.location,"
            "places.evChargeOptions"
        ),
    }
    payload = {
        "includedTypes": ["electric_vehicle_charging_station"],
        "maxResultCount": max_results,
        "locationRestriction": {
            "circle": {
                "center": {"latitude": lat, "longitude": lon},
                "radius": float(radius_m),
            }
        },
    }

    resp = requests.post(PLACES_NEARBY_URL, headers=headers, json=payload, timeout=20)
    if resp.status_code != 200:
        raise RuntimeError(
            f"Erro na Google Places API ({resp.status_code}): {resp.text}"
        )

    places = resp.json().get("places", [])
    stations: list[dict[str, Any]] = []
    for p in places:
        loc = p.get("location", {})
        st_lat = float(loc.get("latitude", lat))
        st_lon = float(loc.get("longitude", lon))
        dist_km = haversine_m(lat, lon, st_lat, st_lon) / 1000.0
        ev_opts = p.get("evChargeOptions", {})
        connector_count = ev_opts.get("connectorCount")
        max_kw = None
        for agg in ev_opts.get("connectorAggregation", []):
            rate = agg.get("maxChargeRateKw")
            if rate is not None:
                max_kw = max(max_kw or 0.0, float(rate))
        stations.append(
            {
                "name": p.get("displayName", {}).get("text", "Eletroposto"),
                "address": p.get("formattedAddress", "Endereço indisponível"),
                "lat": st_lat,
                "lon": st_lon,
                "distance_km": round(dist_km, 2),
                "connectors": connector_count,
                "max_kw": max_kw,
            }
        )
    stations.sort(key=lambda s: s["distance_km"])
    return stations
