"""Pytest unit and integration suite for the EV Route Energy Consumption Simulator."""

from __future__ import annotations

from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from config import DEFAULT_DEST, DEFAULT_ORIGIN, VehicleParams
from route_extractor import _to_waypoint, extract_route_profile
from vehicle_model import _motor_efficiency, simulate_route


def _flat_route(length_m: float = 5000.0, speed_ms: float = 25.0, radius_m: float = 5000.0) -> pd.DataFrame:
    s = np.arange(0.0, length_m + 50.0, 50.0)
    return pd.DataFrame(
        {
            "distance_m": s,
            "lat": np.full_like(s, -26.48),
            "lon": np.full_like(s, -49.07),
            "elevation_raw_m": np.full_like(s, 50.0),
            "elevation_m": np.full_like(s, 50.0),
            "theta_rad": np.zeros_like(s),
            "grade_pct": np.zeros_like(s),
            "target_speed_ms": np.full_like(s, speed_ms),
            "curve_radius_m": np.full_like(s, radius_m),
        }
    )


def test_real_route_conservation_and_no_nans() -> None:
    route_df, _ = extract_route_profile(DEFAULT_ORIGIN, DEFAULT_DEST, use_cache=True)
    sim_df, kpis = simulate_route(route_df, VehicleParams())

    assert not sim_df.empty
    assert not sim_df.isna().any().any()
    assert np.isfinite(sim_df.to_numpy()).all()

    bd_sum = sum(kpis["energy_breakdown_kwh"].values())
    assert abs(bd_sum - kpis["net_energy_kwh"]) < 1e-6


def test_curvature_speed_limit() -> None:
    # Tight 40 m radius curve with max_lat_accel = 2.5 m/s^2 -> max speed = 10 m/s = 36 km/h
    tight_df = _flat_route(length_m=2000.0, speed_ms=30.0, radius_m=40.0)
    sim_df, _ = simulate_route(tight_df, VehicleParams(max_lat_accel_ms2=2.5))
    assert sim_df["speed_kmh"].max() <= 36.5


def test_headwind_vs_tailwind_aerodynamics() -> None:
    flat_df = _flat_route(length_m=10_000.0, speed_ms=28.0)
    _, k_head = simulate_route(flat_df, VehicleParams(wind_speed_kmh=30.0, aux_power_kw=0.0))
    _, k_tail = simulate_route(flat_df, VehicleParams(wind_speed_kmh=-30.0, aux_power_kw=0.0))
    assert k_head["energy_breakdown_kwh"]["aero_kwh"] > k_tail["energy_breakdown_kwh"]["aero_kwh"] * 2.0


def test_cold_weather_battery_capacity_and_regen_derating() -> None:
    s_down = np.arange(0.0, 5050.0, 50.0)
    downhill_df = pd.DataFrame(
        {
            "distance_m": s_down,
            "lat": np.full_like(s_down, -25.8),
            "lon": np.full_like(s_down, -48.9),
            "elevation_raw_m": 800.0 - 0.06 * s_down,
            "elevation_m": 800.0 - 0.06 * s_down,
            "theta_rad": np.full_like(s_down, np.arctan(-0.06)),
            "grade_pct": np.full_like(s_down, -6.0),
            "target_speed_ms": np.full_like(s_down, 22.0),
            "curve_radius_m": np.full_like(s_down, 5000.0),
        }
    )
    _, k_warm = simulate_route(downhill_df, VehicleParams(ambient_temp_c=20.0, aux_power_kw=0.0))
    _, k_cold = simulate_route(downhill_df, VehicleParams(ambient_temp_c=-5.0, aux_power_kw=0.0))

    assert k_cold["effective_battery_kwh"] < k_warm["effective_battery_kwh"]
    assert k_cold["cold_regen_factor"] < 1.0
    assert k_cold["energy_regen_kwh"] <= k_warm["energy_regen_kwh"]


def test_motor_efficiency_curve_bounds() -> None:
    eff_low = _motor_efficiency(2.0, 150.0, 0.88)
    eff_mid = _motor_efficiency(60.0, 150.0, 0.88)
    eff_high = _motor_efficiency(150.0, 150.0, 0.88)
    assert 0.65 <= eff_low < eff_mid <= 0.96
    assert eff_high < eff_mid


def test_soc_clamps_at_zero_and_empty_route_raises() -> None:
    with pytest.raises(ValueError):
        simulate_route(pd.DataFrame(), VehicleParams())

    long_flat = _flat_route(length_m=30_000.0, speed_ms=30.0)
    sim_df, kpis = simulate_route(
        long_flat, VehicleParams(battery_capacity_kwh=1.0, initial_soc_pct=10.0, regen_eff=0.0)
    )
    assert (sim_df["soc_pct"] >= 0.0).all()
    assert kpis["final_soc_pct"] == 0.0


def test_waypoint_parsing_and_api_error_handling(tmp_path) -> None:
    assert _to_waypoint("Jaraguá do Sul, SC") == {"address": "Jaraguá do Sul, SC"}
    assert _to_waypoint("-25.8123, -48.9456") == {
        "location": {"latLng": {"latitude": -25.8123, "longitude": -48.9456}}
    }

    mock_resp = Mock(status_code=403, text="Forbidden")
    with patch("route_extractor.requests.post", return_value=mock_resp):
        with pytest.raises(RuntimeError, match="403"):
            extract_route_profile(
                "Origem Teste",
                "Destino Teste",
                use_cache=False,
                cache_dir=str(tmp_path),
            )
