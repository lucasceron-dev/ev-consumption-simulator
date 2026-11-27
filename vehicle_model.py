"""Longitudinal EV dynamics, kinematic profile synthesis, and energy/SOC integration."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config import (
    G,
    VehicleParams,
    air_density_from_temp,
    cold_capacity_factor,
    cold_regen_factor,
)


def _motor_efficiency(p_wheel_kw: float, nominal_power_kw: float, base_eff: float) -> float:
    """Load-dependent motor + inverter efficiency curve scaled to base_eff."""
    load_frac = float(np.clip(abs(p_wheel_kw) / max(nominal_power_kw, 1.0), 0.0, 1.0))
    # Typical EV traction drive curve: lower at very light load, peaks ~0.92 at 35-65% load
    if load_frac < 0.15:
        curve_eff = 0.78 + (0.91 - 0.78) * (load_frac / 0.15)
    elif load_frac < 0.50:
        curve_eff = 0.91 + (0.925 - 0.91) * ((load_frac - 0.15) / 0.35)
    else:
        curve_eff = 0.925 - (0.925 - 0.89) * ((load_frac - 0.50) / 0.50)
    scaled = curve_eff * (base_eff / 0.88)
    return float(np.clip(scaled, 0.65, 0.96))


def _regen_derate_factor(soc_pct: float, start_soc: float, full_soc: float) -> float:
    """Return [0, 1] regenerative braking power multiplier based on battery SOC."""
    if soc_pct <= start_soc:
        return 1.0
    if soc_pct >= full_soc or full_soc <= start_soc:
        return 0.0
    return (full_soc - soc_pct) / (full_soc - start_soc)


def _trapz_kwh(power_kw: np.ndarray, dt_h: float) -> float:
    """Integrate power [kW] over uniform time step dt_h [h] into energy [kWh]."""
    if len(power_kw) < 2:
        return 0.0
    return float(np.sum(0.5 * (power_kw[:-1] + power_kw[1:]) * dt_h))


def simulate_route(
    route_df: pd.DataFrame,
    params: VehicleParams,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Simulate EV longitudinal dynamics and battery SOC along a spatial route profile."""
    if route_df.empty or len(route_df) < 2:
        raise ValueError("Perfil de rota inválido ou insuficiente para simulação.")

    s_route = route_df["distance_m"].to_numpy(dtype=float)
    v_target_route = np.clip(
        route_df["target_speed_ms"].to_numpy(dtype=float) * params.speed_factor,
        3.0,
        38.9,
    )
    if "curve_radius_m" in route_df.columns:
        radii = np.maximum(route_df["curve_radius_m"].to_numpy(dtype=float), 10.0)
        v_curve_cap = np.sqrt(params.max_lat_accel_ms2 * radii)
        v_target_route = np.maximum(np.minimum(v_target_route, v_curve_cap), 3.0)
    total_dist_m = float(s_route[-1])

    dt = params.dt_s
    dt_h = dt / 3600.0
    max_steps = int(total_dist_m / 0.5) + 2000

    # Time-domain state synthesis
    t_list: list[float] = [0.0]
    s_list: list[float] = [0.0]
    v_list: list[float] = [0.0]
    a_list: list[float] = [0.0]

    s = 0.0
    v = 0.0
    t = 0.0

    for _ in range(max_steps):
        if s >= total_dist_m - 1e-3:
            break

        v_target = float(np.interp(s, s_route, v_target_route))
        d_rem = max(total_dist_m - s, 0.0)
        # Smooth braking envelope approaching destination
        v_brake_cap = np.sqrt(2.0 * params.max_decel_ms2 * d_rem)
        v_desired = min(v_target, v_brake_cap)

        a_req = (v_desired - v) / dt
        a = float(np.clip(a_req, -params.max_decel_ms2, params.max_accel_ms2))
        v_next = max(0.0, v + a * dt)
        v_avg = 0.5 * (v + v_next)

        # Ensure forward progress if stopped prematurely before destination
        if v_avg < 0.1 and d_rem > 1.0:
            v_next = min(params.max_accel_ms2 * dt, v_target)
            a = (v_next - v) / dt
            v_avg = 0.5 * (v + v_next)

        s_next = min(total_dist_m, s + v_avg * dt)
        t += dt

        t_list.append(t)
        s_list.append(s_next)
        v_list.append(v_next)
        a_list.append(a)

        s = s_next
        v = v_next

    time_s = np.asarray(t_list, dtype=float)
    s_m = np.asarray(s_list, dtype=float)
    speed_ms = np.asarray(v_list, dtype=float)
    accel_ms2 = np.asarray(a_list, dtype=float)

    # Spatial interpolation of route geometry & grade
    lat = np.interp(s_m, s_route, route_df["lat"].to_numpy(dtype=float))
    lon = np.interp(s_m, s_route, route_df["lon"].to_numpy(dtype=float))
    elev_m = np.interp(s_m, s_route, route_df["elevation_m"].to_numpy(dtype=float))
    theta_rad = np.interp(s_m, s_route, route_df["theta_rad"].to_numpy(dtype=float))
    grade_pct = np.interp(s_m, s_route, route_df["grade_pct"].to_numpy(dtype=float))

    # Longitudinal forces [N]
    total_mass = params.total_mass_kg
    rho_air = air_density_from_temp(params.ambient_temp_c)
    wind_ms = params.wind_speed_kmh / 3.6
    v_air_ms = speed_ms + wind_ms
    f_roll_n = total_mass * G * params.crr * np.cos(theta_rad)
    f_aero_n = 0.5 * rho_air * params.cd * params.frontal_area_m2 * v_air_ms * np.abs(v_air_ms)
    f_grad_n = total_mass * G * np.sin(theta_rad)
    f_iner_n = total_mass * params.delta * accel_ms2
    f_wheel_n = f_roll_n + f_aero_n + f_grad_n + f_iner_n

    # Mechanical wheel power components [kW]
    p_roll_kw = (f_roll_n * speed_ms) / 1000.0
    p_aero_kw = (f_aero_n * speed_ms) / 1000.0
    p_grad_kw = (f_grad_n * speed_ms) / 1000.0
    p_iner_kw = (f_iner_n * speed_ms) / 1000.0
    p_wheel_kw = p_roll_kw + p_aero_kw + p_grad_kw + p_iner_kw

    # Thermal battery impact
    cold_cap = cold_capacity_factor(params.ambient_temp_c)
    cold_reg = cold_regen_factor(params.ambient_temp_c)
    effective_capacity_kwh = params.battery_capacity_kwh * cold_cap

    # Step-by-step battery power (motor eff map + HVAC/aux + high-SOC & cold regen derating) & SOC [%]
    n_steps = len(p_wheel_kw)
    p_drive_bat_kw = np.zeros(n_steps, dtype=float)
    p_bat_kw = np.zeros(n_steps, dtype=float)
    p_drivetrain_loss_kw = np.zeros(n_steps, dtype=float)
    p_regen_brake_loss_kw = np.zeros(n_steps, dtype=float)
    p_regen_derate_loss_kw = np.zeros(n_steps, dtype=float)
    regen_limit_kw = np.zeros(n_steps, dtype=float)
    soc_pct = np.empty(n_steps, dtype=float)
    e_step_kwh = np.zeros(n_steps, dtype=float)

    soc_pct[0] = params.initial_soc_pct
    for i in range(n_steps):
        soc_ref = soc_pct[i - 1] if i > 0 else params.initial_soc_pct
        derate_factor = _regen_derate_factor(
            soc_ref,
            params.regen_derate_start_soc_pct,
            params.regen_derate_full_soc_pct,
        )
        eff_max_regen = params.max_regen_kw * derate_factor * cold_reg
        regen_limit_kw[i] = eff_max_regen

        pw = p_wheel_kw[i]
        if pw >= 0.0:
            eta_drive = _motor_efficiency(pw, params.nominal_power_kw, params.drivetrain_eff)
            p_drive = pw / eta_drive
            p_drivetrain_loss_kw[i] = p_drive - pw
        else:
            p_regen_nominal = max(pw * params.regen_eff, -params.max_regen_kw)
            p_drive = max(pw * params.regen_eff, -eff_max_regen)
            p_regen_brake_loss_kw[i] = p_drive - pw
            p_regen_derate_loss_kw[i] = p_drive - p_regen_nominal

        p_drive_bat_kw[i] = p_drive
        p_bat_kw[i] = p_drive + params.aux_power_kw

        if i > 0:
            e_step_kwh[i] = 0.5 * (p_bat_kw[i - 1] + p_bat_kw[i]) * dt_h
            delta_soc = (e_step_kwh[i] / effective_capacity_kwh) * 100.0
            soc_pct[i] = float(np.clip(soc_pct[i - 1] - delta_soc, 0.0, 100.0))

    energy_consumed_kwh = float(np.sum(np.maximum(e_step_kwh, 0.0)))
    energy_regen_kwh = float(np.sum(np.maximum(-e_step_kwh, 0.0)))
    net_energy_kwh = float(np.sum(e_step_kwh))

    # Exact energy breakdown [kWh] (sums to net_energy_kwh)
    aux_kw_arr = np.full(n_steps, params.aux_power_kw, dtype=float)
    energy_breakdown_kwh: dict[str, float] = {
        "aero_kwh": _trapz_kwh(p_aero_kw, dt_h),
        "rolling_kwh": _trapz_kwh(p_roll_kw, dt_h),
        "grade_net_kwh": _trapz_kwh(p_grad_kw, dt_h),
        "inertia_net_kwh": _trapz_kwh(p_iner_kw, dt_h),
        "drivetrain_loss_kwh": _trapz_kwh(p_drivetrain_loss_kw, dt_h),
        "regen_brake_loss_kwh": _trapz_kwh(p_regen_brake_loss_kw, dt_h),
        "aux_hvac_kwh": _trapz_kwh(aux_kw_arr, dt_h),
    }
    regen_derated_loss_kwh = _trapz_kwh(p_regen_derate_loss_kw, dt_h)

    sim_df = pd.DataFrame(
        {
            "time_s": time_s,
            "distance_km": s_m / 1000.0,
            "lat": lat,
            "lon": lon,
            "elevation_m": elev_m,
            "grade_pct": grade_pct,
            "speed_kmh": speed_ms * 3.6,
            "f_roll_n": f_roll_n,
            "f_aero_n": f_aero_n,
            "f_grad_n": f_grad_n,
            "f_iner_n": f_iner_n,
            "p_wheel_kw": p_wheel_kw,
            "p_drive_bat_kw": p_drive_bat_kw,
            "p_bat_kw": p_bat_kw,
            "regen_limit_kw": regen_limit_kw,
            "soc_pct": soc_pct,
        }
    )

    if sim_df.isna().any().any() or not np.isfinite(sim_df.to_numpy()).all():
        raise ValueError("Valores NaN ou Inf detectados nos resultados da simulação.")

    distance_km = total_dist_m / 1000.0
    elev_gain_m = float(np.sum(np.maximum(np.diff(elev_m), 0.0)))
    avg_wh_km = (net_energy_kwh * 1000.0) / distance_km if distance_km > 0 else 0.0
    remaining_energy_kwh = (float(soc_pct[-1]) / 100.0) * effective_capacity_kwh
    ref_wh_km = avg_wh_km if avg_wh_km >= 50.0 else 150.0
    estimated_remaining_range_km = (remaining_energy_kwh * 1000.0) / ref_wh_km

    kpis: dict[str, Any] = {
        "distance_km": distance_km,
        "duration_min": float(time_s[-1] / 60.0),
        "elevation_gain_m": elev_gain_m,
        "energy_consumed_kwh": energy_consumed_kwh,
        "energy_regen_kwh": energy_regen_kwh,
        "energy_aux_kwh": energy_breakdown_kwh["aux_hvac_kwh"],
        "regen_derated_loss_kwh": regen_derated_loss_kwh,
        "net_energy_kwh": net_energy_kwh,
        "avg_consumption_wh_km": avg_wh_km,
        "initial_soc_pct": params.initial_soc_pct,
        "final_soc_pct": float(soc_pct[-1]),
        "estimated_remaining_range_km": estimated_remaining_range_km,
        "total_mass_kg": total_mass,
        "rho_air_kg_m3": rho_air,
        "effective_battery_kwh": effective_capacity_kwh,
        "cold_capacity_factor": cold_cap,
        "cold_regen_factor": cold_reg,
        "energy_breakdown_kwh": energy_breakdown_kwh,
    }
    return sim_df, kpis
