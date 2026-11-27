"""Interactive Streamlit web application for EV Route Energy Consumption Simulation."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from config import (
    DEFAULT_DEST,
    DEFAULT_MIN_SOC_PCT,
    DEFAULT_ORIGIN,
    DRIVING_MODES,
    VEHICLE_PRESETS,
    VehicleParams,
    suggested_hvac_kw,
)
from route_extractor import extract_route_profile, find_nearby_chargers
from vehicle_model import simulate_route

st.set_page_config(
    page_title="Simulador de Consumo EV",
    page_icon="⚡",
    layout="wide",
)

# Initialize session state defaults
defaults = VehicleParams()
default_preset_name = next(iter(VEHICLE_PRESETS))
default_preset = VEHICLE_PRESETS[default_preset_name]

st.session_state.setdefault("origin", DEFAULT_ORIGIN)
st.session_state.setdefault("destination", DEFAULT_DEST)
st.session_state.setdefault("preset_name", default_preset_name)
st.session_state.setdefault("mass_kg", int(default_preset["mass_kg"]))
st.session_state.setdefault("payload_kg", 0)
st.session_state.setdefault("battery_capacity_kwh", int(default_preset["battery_capacity_kwh"]))
st.session_state.setdefault("regen_eff", float(default_preset["regen_eff"]))
st.session_state.setdefault("cd", float(default_preset["cd"]))
st.session_state.setdefault("frontal_area_m2", float(default_preset["frontal_area_m2"]))
st.session_state.setdefault("crr", float(default_preset["crr"]))
st.session_state.setdefault("max_regen_kw", float(default_preset["max_regen_kw"]))
st.session_state.setdefault("ambient_temp_c", int(defaults.ambient_temp_c))
st.session_state.setdefault("aux_power_kw", float(defaults.aux_power_kw))
st.session_state.setdefault("driving_mode", "Normal (100%)")
st.session_state.setdefault("wind_speed_kmh", 0)
st.session_state.setdefault("pinned_scenario", None)
st.session_state.setdefault("nearby_chargers", None)
st.session_state.setdefault("nearby_chargers_key", None)
st.session_state.setdefault("active_charging_stop", None)


def _swap_route() -> None:
    st.session_state["origin"], st.session_state["destination"] = (
        st.session_state["destination"],
        st.session_state["origin"],
    )
    st.session_state["nearby_chargers"] = None
    st.session_state["active_charging_stop"] = None


def _apply_preset() -> None:
    preset = VEHICLE_PRESETS[st.session_state["preset_name"]]
    st.session_state["mass_kg"] = int(preset["mass_kg"])
    st.session_state["battery_capacity_kwh"] = int(preset["battery_capacity_kwh"])
    st.session_state["regen_eff"] = float(preset["regen_eff"])
    st.session_state["cd"] = float(preset["cd"])
    st.session_state["frontal_area_m2"] = float(preset["frontal_area_m2"])
    st.session_state["crr"] = float(preset["crr"])
    st.session_state["max_regen_kw"] = float(preset["max_regen_kw"])


def _on_temp_change() -> None:
    st.session_state["aux_power_kw"] = suggested_hvac_kw(
        float(st.session_state["ambient_temp_c"])
    )


def _format_duration(minutes: float) -> str:
    total_min = int(round(minutes))
    hours, mins = divmod(total_min, 60)
    return f"{hours}h {mins:02d}min" if hours > 0 else f"{mins} min"


def _simulate_with_charging_stop(
    origin_str: str,
    dest_str: str,
    charger: dict,
    base_params: VehicleParams,
    use_cache: bool,
) -> tuple[pd.DataFrame, dict]:
    """Simulate a 2-leg trip (Origin -> Charger -> Destination) with DC charging up to 80%."""
    waypoint = f"{charger['lat']:.6f},{charger['lon']:.6f}"
    r1_df, _ = extract_route_profile(origin_str, waypoint, use_cache=use_cache)
    s1_df, k1 = simulate_route(r1_df, base_params)

    arrival_soc = float(k1["final_soc_pct"])
    target_soc = min(95.0, max(80.0, arrival_soc + 15.0))
    eff_cap = float(k1["effective_battery_kwh"])
    charge_kwh = max(((target_soc - arrival_soc) / 100.0) * eff_cap, 0.0)
    charger_kw = float(charger.get("max_kw") or 50.0)
    charge_min = (charge_kwh / (charger_kw * 0.88)) * 60.0 if charge_kwh > 0 else 0.0

    leg2_params = VehicleParams(
        mass_kg=base_params.mass_kg,
        payload_kg=base_params.payload_kg,
        cd=base_params.cd,
        frontal_area_m2=base_params.frontal_area_m2,
        crr=base_params.crr,
        delta=base_params.delta,
        battery_capacity_kwh=base_params.battery_capacity_kwh,
        initial_soc_pct=target_soc,
        drivetrain_eff=base_params.drivetrain_eff,
        nominal_power_kw=base_params.nominal_power_kw,
        regen_eff=base_params.regen_eff,
        max_regen_kw=base_params.max_regen_kw,
        aux_power_kw=base_params.aux_power_kw,
        regen_derate_start_soc_pct=base_params.regen_derate_start_soc_pct,
        regen_derate_full_soc_pct=base_params.regen_derate_full_soc_pct,
        speed_factor=base_params.speed_factor,
        ambient_temp_c=base_params.ambient_temp_c,
        wind_speed_kmh=base_params.wind_speed_kmh,
        max_lat_accel_ms2=base_params.max_lat_accel_ms2,
    )
    r2_df, _ = extract_route_profile(waypoint, dest_str, use_cache=use_cache)
    s2_df, k2 = simulate_route(r2_df, leg2_params)

    s2_shifted = s2_df.copy()
    s2_shifted["distance_km"] = s2_shifted["distance_km"] + float(s1_df["distance_km"].iloc[-1])
    s2_shifted["time_s"] = s2_shifted["time_s"] + float(s1_df["time_s"].iloc[-1]) + charge_min * 60.0
    combined_df = pd.concat([s1_df, s2_shifted], ignore_index=True)

    total_dist = k1["distance_km"] + k2["distance_km"]
    net_energy = k1["net_energy_kwh"] + k2["net_energy_kwh"]
    bd1, bd2 = k1["energy_breakdown_kwh"], k2["energy_breakdown_kwh"]
    combined_bd = {k: bd1[k] + bd2[k] for k in bd1}
    avg_wh_km = (net_energy * 1000.0) / total_dist if total_dist > 0 else 0.0

    combined_kpis = {
        "distance_km": total_dist,
        "duration_min": k1["duration_min"] + charge_min + k2["duration_min"],
        "elevation_gain_m": k1["elevation_gain_m"] + k2["elevation_gain_m"],
        "energy_consumed_kwh": k1["energy_consumed_kwh"] + k2["energy_consumed_kwh"],
        "energy_regen_kwh": k1["energy_regen_kwh"] + k2["energy_regen_kwh"],
        "energy_aux_kwh": k1["energy_aux_kwh"] + k2["energy_aux_kwh"],
        "regen_derated_loss_kwh": k1["regen_derated_loss_kwh"] + k2["regen_derated_loss_kwh"],
        "net_energy_kwh": net_energy,
        "avg_consumption_wh_km": avg_wh_km,
        "initial_soc_pct": k1["initial_soc_pct"],
        "final_soc_pct": k2["final_soc_pct"],
        "estimated_remaining_range_km": k2["estimated_remaining_range_km"],
        "total_mass_kg": k1["total_mass_kg"],
        "rho_air_kg_m3": k1["rho_air_kg_m3"],
        "effective_battery_kwh": eff_cap,
        "cold_capacity_factor": k1["cold_capacity_factor"],
        "cold_regen_factor": k1["cold_regen_factor"],
        "energy_breakdown_kwh": combined_bd,
        "charging_stop": {
            "name": charger["name"],
            "lat": charger["lat"],
            "lon": charger["lon"],
            "stop_km": float(s1_df["distance_km"].iloc[-1]),
            "arrival_soc_pct": arrival_soc,
            "departure_soc_pct": target_soc,
            "charge_kwh": charge_kwh,
            "charge_min": charge_min,
            "charger_kw": charger_kw,
        },
    }
    return combined_df, combined_kpis


def _build_trip_report_md(
    origin_str: str,
    dest_str: str,
    preset_name: str,
    driving_mode_str: str,
    params_obj: VehicleParams,
    kpis_dict: dict,
) -> str:
    bd = kpis_dict["energy_breakdown_kwh"]
    lines = [
        f"# Relatório Técnico de Simulação EV: {origin_str} → {dest_str}",
        "",
        "## 1. Configuração do Veículo e Cenário",
        f"- **Preset:** {preset_name}",
        f"- **Massa Total:** {kpis_dict['total_mass_kg']:.0f} kg (base {params_obj.mass_kg:.0f} kg + carga {params_obj.payload_kg:.0f} kg)",
        f"- **Aerodinâmica:** Cd = {params_obj.cd:.2f} | Af = {params_obj.frontal_area_m2:.2f} m² | Crr = {params_obj.crr:.3f}",
        f"- **Bateria Nominal / Efetiva:** {params_obj.battery_capacity_kwh:.1f} kWh / {kpis_dict['effective_battery_kwh']:.1f} kWh",
        f"- **Condução & Clima:** {driving_mode_str} | Temp = {params_obj.ambient_temp_c:.0f} °C (ρ = {kpis_dict['rho_air_kg_m3']:.3f} kg/m³) | Vento = {params_obj.wind_speed_kmh:+.0f} km/h | HVAC = {params_obj.aux_power_kw:.1f} kW",
        "",
        "## 2. KPIs da Viagem",
        f"- **Distância Total:** {kpis_dict['distance_km']:.1f} km",
        f"- **Tempo Estimado:** {_format_duration(kpis_dict['duration_min'])}",
        f"- **Ganho de Elevação:** {kpis_dict['elevation_gain_m']:.0f} m",
        f"- **Consumo Líquido:** {kpis_dict['net_energy_kwh']:.2f} kWh ({kpis_dict['avg_consumption_wh_km']:.1f} Wh/km)",
        f"- **Energia Regenerada:** {kpis_dict['energy_regen_kwh']:.2f} kWh",
        f"- **SOC:** {kpis_dict['initial_soc_pct']:.1f}% → {kpis_dict['final_soc_pct']:.1f}% (Autonomia restante: {kpis_dict['estimated_remaining_range_km']:.0f} km)",
        "",
        "## 3. Decomposição Energética (kWh)",
        f"- Aerodinâmica: {bd['aero_kwh']:.2f} kWh",
        f"- Rolamento: {bd['rolling_kwh']:.2f} kWh",
        f"- Topografia (Líquido): {bd['grade_net_kwh']:+.2f} kWh",
        f"- Inércia (Líquido): {bd['inertia_net_kwh']:+.2f} kWh",
        f"- Auxiliares / HVAC: {bd['aux_hvac_kwh']:.2f} kWh",
        f"- Perdas de Tração: {bd['drivetrain_loss_kwh']:.2f} kWh",
        f"- Perdas Regen / Freio: {bd['regen_brake_loss_kwh']:.2f} kWh",
    ]
    if "charging_stop" in kpis_dict:
        cs = kpis_dict["charging_stop"]
        lines.extend(
            [
                "",
                "## 4. Parada de Recarga Planejada",
                f"- **Eletroposto:** {cs['name']} (km {cs['stop_km']:.1f})",
                f"- **Recarga:** {cs['arrival_soc_pct']:.1f}% → {cs['departure_soc_pct']:.1f}% (+{cs['charge_kwh']:.1f} kWh em ~{cs['charge_min']:.0f} min @ {cs['charger_kw']:.0f} kW)",
            ]
        )
    return "\n".join(lines) + "\n"


st.title("⚡ Simulador de Consumo Energético de Rota para Veículos Elétricos")
st.caption(
    "Modelagem longitudinal veicular com topografia real (Google Routes & Elevation API), "
    "balanço energético da bateria e planejamento de viagem."
)

with st.sidebar:
    st.header("1. Rota")
    origin = st.text_input("Origem", key="origin")
    destination = st.text_input("Destino", key="destination")
    st.button(
        "⇄ Inverter Origem / Destino",
        on_click=_swap_route,
        use_container_width=True,
    )
    use_cache = st.checkbox("Usar cache local de rota", value=True)

    st.divider()
    st.header("2. Veículo (EV)")
    st.selectbox(
        "Preset de veículo",
        options=list(VEHICLE_PRESETS.keys()),
        key="preset_name",
        on_change=_apply_preset,
    )
    st.caption(
        f"Cd = {st.session_state['cd']:.2f} | "
        f"Af = {st.session_state['frontal_area_m2']:.2f} m² | "
        f"Crr = {st.session_state['crr']:.3f} | "
        f"Regen máx = {st.session_state['max_regen_kw']:.0f} kW"
    )

    mass_kg = st.slider(
        "Massa base do veículo (kg)",
        min_value=1000,
        max_value=3000,
        step=25,
        key="mass_kg",
    )
    payload_kg = st.slider(
        "Passageiros + bagagem (kg)",
        min_value=0,
        max_value=600,
        step=25,
        key="payload_kg",
        help="Carga útil adicional somada à massa base do veículo.",
    )
    battery_capacity_kwh = st.slider(
        "Capacidade útil da bateria (kWh)",
        min_value=20,
        max_value=120,
        step=5,
        key="battery_capacity_kwh",
    )
    initial_soc_pct = st.slider(
        "SOC inicial (%)",
        min_value=10,
        max_value=100,
        value=int(defaults.initial_soc_pct),
        step=5,
    )
    min_soc_pct = st.slider(
        "SOC mínimo de segurança (%)",
        min_value=5,
        max_value=40,
        value=int(DEFAULT_MIN_SOC_PCT),
        step=5,
        help="Limiar de alerta para parada de recarga ao longo da rota.",
    )
    regen_eff = st.slider(
        "Eficiência de regeneração",
        min_value=0.0,
        max_value=0.90,
        step=0.05,
        format="%.2f",
        key="regen_eff",
    )

    st.divider()
    st.header("3. Condução & Clima")
    driving_mode = st.radio(
        "Estilo de condução",
        options=list(DRIVING_MODES.keys()),
        key="driving_mode",
        horizontal=True,
    )
    ambient_temp_c = st.slider(
        "Temperatura ambiente (°C)",
        min_value=-5,
        max_value=45,
        step=1,
        key="ambient_temp_c",
        on_change=_on_temp_change,
        help="Ajusta a densidade do ar (ρ) e sugere a carga de HVAC.",
    )
    aux_power_kw = st.slider(
        "Consumo auxiliar / HVAC (kW)",
        min_value=0.0,
        max_value=4.0,
        step=0.2,
        format="%.1f",
        key="aux_power_kw",
        help="Potência contínua de ar-condicionado, aquecedor e eletrônica embarcada.",
    )
    wind_speed_kmh = st.slider(
        "Vento frontal (+) / cauda (-) (km/h)",
        min_value=-50,
        max_value=50,
        step=5,
        key="wind_speed_kmh",
        help="Valores positivos representam vento contrário (aumentam o arrasto aerodinâmico).",
    )

    map_color_mode = st.radio(
        "Colorir mapa por:",
        options=["Potência da Bateria (kW)", "Altitude (m)"],
        index=0,
    )

    st.button("Simular Rota", type="primary", use_container_width=True)

if not origin.strip() or not destination.strip():
    st.warning("Informe uma origem e um destino válidos na barra lateral.")
    st.stop()

speed_factor = DRIVING_MODES[driving_mode]
params = VehicleParams(
    mass_kg=float(mass_kg),
    payload_kg=float(payload_kg),
    cd=float(st.session_state["cd"]),
    frontal_area_m2=float(st.session_state["frontal_area_m2"]),
    crr=float(st.session_state["crr"]),
    battery_capacity_kwh=float(battery_capacity_kwh),
    initial_soc_pct=float(initial_soc_pct),
    regen_eff=float(regen_eff),
    max_regen_kw=float(st.session_state["max_regen_kw"]),
    aux_power_kw=float(aux_power_kw),
    speed_factor=float(speed_factor),
    ambient_temp_c=float(ambient_temp_c),
    wind_speed_kmh=float(wind_speed_kmh),
)

try:
    with st.spinner("Extraindo rota, elevação e executando simulação veicular..."):
        active_stop = st.session_state.get("active_charging_stop")
        if active_stop is not None:
            sim_df, kpis = _simulate_with_charging_stop(
                origin.strip(),
                destination.strip(),
                active_stop,
                params,
                use_cache=use_cache,
            )
        else:
            route_df, route_meta = extract_route_profile(
                origin=origin.strip(),
                destination=destination.strip(),
                use_cache=use_cache,
            )
            sim_df, kpis = simulate_route(route_df, params)
except Exception as exc:
    st.error(f"Falha ao executar simulação: {exc}")
    st.stop()

# Top KPIs (2 rows of 4 columns)
r1c1, r1c2, r1c3, r1c4 = st.columns(4)
r1c1.metric("Distância", f"{kpis['distance_km']:.1f} km")
r1c2.metric("Tempo Estimado", _format_duration(kpis["duration_min"]))
r1c3.metric("Ganho Elevação", f"{kpis['elevation_gain_m']:.0f} m")
r1c4.metric("Consumo Líquido", f"{kpis['net_energy_kwh']:.2f} kWh")

r2c1, r2c2, r2c3, r2c4 = st.columns(4)
r2c1.metric("Eficiência Média", f"{kpis['avg_consumption_wh_km']:.0f} Wh/km")
r2c2.metric("Energia Regen.", f"{kpis['energy_regen_kwh']:.2f} kWh")
soc_delta = kpis["final_soc_pct"] - kpis["initial_soc_pct"]
r2c3.metric("SOC Final", f"{kpis['final_soc_pct']:.1f}%", delta=f"{soc_delta:+.1f}%")
r2c4.metric("Autonomia Rest.", f"{kpis['estimated_remaining_range_km']:.0f} km")

# Critical SOC detection
crit_rows = sim_df[sim_df["soc_pct"] <= float(min_soc_pct)]
crit_pt = crit_rows.iloc[0] if not crit_rows.empty else None

# Reset cached chargers if route/critical point changed significantly
crit_key = (
    f"{origin.strip()}|{destination.strip()}|{crit_pt['distance_km']:.1f}"
    if crit_pt is not None
    else None
)
if st.session_state["nearby_chargers_key"] != crit_key:
    st.session_state["nearby_chargers"] = None
    st.session_state["nearby_chargers_key"] = crit_key

# Downsample for responsive Plotly rendering
stride = max(1, len(sim_df) // 1500)
plot_df = sim_df.iloc[::stride].copy()

# Tabs
tab_map, tab_telemetry, tab_energy, tab_compare = st.tabs(
    [
        "🗺️ Visão Geral & Mapa",
        "📈 Telemetria da Rota",
        "🔋 Bateria & Energia",
        "⚖️ Comparador de Cenários",
    ]
)

with tab_map:
    st.caption(
        f"Massa total: **{kpis['total_mass_kg']:.0f} kg** "
        f"(base {mass_kg} kg + carga {payload_kg} kg) | "
        f"Bateria efetiva: **{kpis['effective_battery_kwh']:.1f} kWh** | "
        f"Ar: **{kpis['rho_air_kg_m3']:.3f} kg/m³** ({ambient_temp_c} °C) | "
        f"Vento: **{wind_speed_kmh:+d} km/h** | "
        f"Condução: **{driving_mode}**"
    )

    if kpis["cold_capacity_factor"] < 0.999:
        st.info(
            f"❄️ Impacto térmico por frio ({ambient_temp_c} °C): capacidade útil reduzida para "
            f"**{kpis['cold_capacity_factor']*100:.0f}%** ({kpis['effective_battery_kwh']:.1f} kWh) "
            f"e regeneração máxima limitada a **{kpis['cold_regen_factor']*100:.0f}%**."
        )

    if "charging_stop" in kpis:
        cs = kpis["charging_stop"]
        cs_col1, cs_col2 = st.columns([3, 1])
        cs_col1.success(
            f"🔌 **Rota com Parada de Recarga Ativa — {cs['name']} (km {cs['stop_km']:.1f}):** "
            f"chegada com **{cs['arrival_soc_pct']:.1f}%**, recarga de **+{cs['charge_kwh']:.1f} kWh** "
            f"em ~**{cs['charge_min']:.0f} min** ({cs['charger_kw']:.0f} kW) até **{cs['departure_soc_pct']:.0f}%**."
        )
        if cs_col2.button("✖️ Voltar à Rota Direta", use_container_width=True):
            st.session_state["active_charging_stop"] = None
            st.rerun()

    if crit_pt is not None:
        target_charge_soc = 80.0
        charge_kwh = max(
            ((target_charge_soc - float(min_soc_pct)) / 100.0) * params.battery_capacity_kwh,
            5.0,
        )
        t_50kw_min = (charge_kwh / (50.0 * 0.90)) * 60.0
        t_150kw_min = (charge_kwh / (150.0 * 0.85)) * 60.0
        st.warning(
            f"⚠️ **Alerta de SOC crítico (≤ {min_soc_pct}%):** atingido no **km {crit_pt['distance_km']:.1f}** "
            f"(altitude {crit_pt['elevation_m']:.0f} m). "
            f"Recarga sugerida até 80% (~**{charge_kwh:.1f} kWh**): "
            f"~**{t_50kw_min:.0f} min** em DC 50 kW ou ~**{t_150kw_min:.0f} min** em DC 150 kW."
        )
        if st.button("⚡ Buscar Eletropostos Próximos ao Ponto Crítico"):
            try:
                with st.spinner("Consultando Google Places API por eletropostos próximos..."):
                    st.session_state["nearby_chargers"] = find_nearby_chargers(
                        float(crit_pt["lat"]),
                        float(crit_pt["lon"]),
                        radius_m=20_000.0,
                        max_results=5,
                    )
            except Exception as exc:
                st.error(f"Não foi possível buscar eletropostos: {exc}")

    if kpis["regen_derated_loss_kwh"] > 0.005:
        st.info(
            f"Derating de regeneração ativo em SOC alto (> {params.regen_derate_start_soc_pct:.0f}%): "
            f"{kpis['regen_derated_loss_kwh']:.2f} kWh deixaram de ser regenerados para proteção da bateria."
        )

    color_col = "p_bat_kw" if map_color_mode.startswith("Potência") else "elevation_m"
    color_scale = "RdYlGn_r" if color_col == "p_bat_kw" else "Viridis"
    center_lat = float(plot_df["lat"].mean())
    center_lon = float(plot_df["lon"].mean())

    fig_map = px.scatter_map(
        plot_df,
        lat="lat",
        lon="lon",
        color=color_col,
        color_continuous_scale=color_scale,
        hover_data={
            "distance_km": ":.2f",
            "elevation_m": ":.1f",
            "speed_kmh": ":.1f",
            "p_bat_kw": ":.1f",
            "soc_pct": ":.1f",
        },
        zoom=8,
        center={"lat": center_lat, "lon": center_lon},
        map_style="open-street-map",
        height=460,
        title=f"Mapa da Rota ({map_color_mode})",
    )
    if crit_pt is not None:
        fig_map.add_trace(
            go.Scattermap(
                lat=[float(crit_pt["lat"])],
                lon=[float(crit_pt["lon"])],
                mode="markers+text",
                marker=dict(size=16, color="#ff4b4b"),
                text=[f"SOC ≤ {min_soc_pct}% (km {crit_pt['distance_km']:.1f})"],
                textposition="top right",
                name="Ponto de SOC Crítico",
            )
        )
    chargers = st.session_state.get("nearby_chargers")
    if chargers:
        fig_map.add_trace(
            go.Scattermap(
                lat=[c["lat"] for c in chargers],
                lon=[c["lon"] for c in chargers],
                mode="markers+text",
                marker=dict(size=13, color="#00D4AA"),
                text=[c["name"] for c in chargers],
                textposition="bottom right",
                name="Eletropostos Próximos",
            )
        )
    fig_map.update_layout(template="plotly_dark", margin=dict(l=0, r=0, t=42, b=0))
    st.plotly_chart(fig_map, use_container_width=True)

    if chargers is not None:
        if chargers:
            st.subheader("Eletropostos Encontrados Próximos ao Ponto Crítico")
            st.dataframe(
                pd.DataFrame(chargers)[["name", "distance_km", "connectors", "max_kw", "address"]].rename(
                    columns={
                        "name": "Estação",
                        "distance_km": "Dist. do Ponto Crítico (km)",
                        "connectors": "Conectores",
                        "max_kw": "Potência Máx (kW)",
                        "address": "Endereço",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
            sel_col1, sel_col2 = st.columns([2, 1])
            charger_names = [
                f"{c['name']} ({c['distance_km']} km | {c['max_kw'] or 50:.0f} kW)"
                for c in chargers
            ]
            chosen_idx = sel_col1.selectbox(
                "Selecionar eletroposto para parada de recarga:",
                options=range(len(chargers)),
                format_func=lambda idx: charger_names[idx],
            )
            if sel_col2.button("🔌 Simular com Parada de Recarga", use_container_width=True):
                st.session_state["active_charging_stop"] = chargers[chosen_idx]
                st.rerun()
        else:
            st.info("Nenhum eletroposto encontrado num raio de 20 km do ponto crítico.")

with tab_telemetry:
    # Elevation & Road Grade
    fig_elev = make_subplots(specs=[[{"secondary_y": True}]])
    fig_elev.add_trace(
        go.Scatter(
            x=plot_df["distance_km"],
            y=plot_df["elevation_m"],
            name="Altitude (m)",
            fill="tozeroy",
            line=dict(color="#38bdf8", width=2),
        ),
        secondary_y=False,
    )
    fig_elev.add_trace(
        go.Scatter(
            x=plot_df["distance_km"],
            y=plot_df["grade_pct"],
            name="Inclinação (%)",
            line=dict(color="#fb923c", width=1.2),
            opacity=0.8,
        ),
        secondary_y=True,
    )
    fig_elev.update_layout(
        template="plotly_dark",
        title="Perfil de Altitude e Inclinação da Via",
        xaxis_title="Distância (km)",
        hovermode="x unified",
        height=350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=55, b=20),
    )
    fig_elev.update_yaxes(title_text="Altitude (m)", secondary_y=False)
    fig_elev.update_yaxes(title_text="Inclinação (%)", secondary_y=True)
    st.plotly_chart(fig_elev, use_container_width=True)

    # Speed & Battery Power
    fig_power = make_subplots(specs=[[{"secondary_y": True}]])
    fig_power.add_trace(
        go.Scatter(
            x=plot_df["distance_km"],
            y=plot_df["speed_kmh"],
            name="Velocidade (km/h)",
            line=dict(color="#00D4AA", width=2),
        ),
        secondary_y=False,
    )
    fig_power.add_trace(
        go.Scatter(
            x=plot_df["distance_km"],
            y=plot_df["p_bat_kw"],
            name="Potência Bateria (kW)",
            line=dict(color="#f87171", width=1.4),
            opacity=0.85,
        ),
        secondary_y=True,
    )
    fig_power.update_layout(
        template="plotly_dark",
        title="Velocidade e Potência Elétrica da Bateria",
        xaxis_title="Distância (km)",
        hovermode="x unified",
        height=350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=55, b=20),
    )
    fig_power.update_yaxes(title_text="Velocidade (km/h)", secondary_y=False)
    fig_power.update_yaxes(title_text="Potência da Bateria (kW)", secondary_y=True)
    st.plotly_chart(fig_power, use_container_width=True)

with tab_energy:
    col_soc, col_bd = st.columns([1.15, 1.0])

    with col_soc:
        fig_soc = go.Figure()
        fig_soc.add_trace(
            go.Scatter(
                x=plot_df["distance_km"],
                y=plot_df["soc_pct"],
                name="SOC (%)",
                fill="tozeroy",
                line=dict(color="#a78bfa", width=2.5),
            )
        )
        fig_soc.add_hline(
            y=float(min_soc_pct),
            line_dash="dash",
            line_color="#f87171",
            annotation_text=f"SOC mínimo ({min_soc_pct}%)",
            annotation_position="top right",
        )
        if crit_pt is not None:
            fig_soc.add_trace(
                go.Scatter(
                    x=[float(crit_pt["distance_km"])],
                    y=[float(crit_pt["soc_pct"])],
                    mode="markers",
                    marker=dict(size=10, color="#f87171"),
                    name="Ponto Crítico",
                )
            )
        fig_soc.update_layout(
            template="plotly_dark",
            title="Evolução do Estado de Carga (SOC)",
            xaxis_title="Distância (km)",
            yaxis_title="SOC (%)",
            yaxis=dict(range=[0, 105]),
            hovermode="x unified",
            height=360,
            margin=dict(l=20, r=20, t=48, b=20),
        )
        st.plotly_chart(fig_soc, use_container_width=True)

    with col_bd:
        bd = kpis["energy_breakdown_kwh"]
        breakdown_labels = [
            "Aerodinâmica",
            "Rolamento",
            "Topografia (Líquido)",
            "Auxiliares / HVAC",
            "Perdas de Tração",
            "Perdas Regen / Freio",
        ]
        breakdown_values = [
            bd["aero_kwh"],
            bd["rolling_kwh"],
            bd["grade_net_kwh"],
            bd["aux_hvac_kwh"],
            bd["drivetrain_loss_kwh"],
            bd["regen_brake_loss_kwh"],
        ]
        breakdown_colors = [
            "#38bdf8",
            "#fb923c",
            "#00D4AA",
            "#22d3ee",
            "#f87171",
            "#a78bfa",
        ]

        fig_breakdown = go.Figure(
            go.Bar(
                x=breakdown_values,
                y=breakdown_labels,
                orientation="h",
                marker_color=breakdown_colors,
                text=[
                    f"{v:+.2f} kWh" if lbl == "Topografia (Líquido)" else f"{v:.2f} kWh"
                    for lbl, v in zip(breakdown_labels, breakdown_values)
                ],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_breakdown.update_layout(
            template="plotly_dark",
            title=f"Decomposição Energética ({kpis['net_energy_kwh']:.2f} kWh)",
            xaxis_title="Energia (kWh)",
            yaxis=dict(autorange="reversed"),
            height=360,
            margin=dict(l=20, r=70, t=48, b=20),
        )
        st.plotly_chart(fig_breakdown, use_container_width=True)

    dl_col1, dl_col2 = st.columns(2)
    csv_bytes = sim_df.to_csv(index=False).encode("utf-8")
    dl_col1.download_button(
        label="📥 Exportar Série Temporal (CSV)",
        data=csv_bytes,
        file_name="simulacao_consumo_ev.csv",
        mime="text/csv",
        use_container_width=True,
    )
    report_md = _build_trip_report_md(
        origin.strip(),
        destination.strip(),
        st.session_state["preset_name"],
        driving_mode,
        params,
        kpis,
    )
    dl_col2.download_button(
        label="📄 Exportar Relatório Técnico (Markdown)",
        data=report_md.encode("utf-8"),
        file_name="relatorio_simulacao_ev.md",
        mime="text/markdown",
        use_container_width=True,
    )

with tab_compare:
    current_label = (
        f"{origin.strip()} → {destination.strip()} | "
        f"{st.session_state['preset_name']} | {driving_mode}"
    )
    btn_col1, btn_col2 = st.columns([1, 1])
    if btn_col1.button("📌 Fixar Cenário Atual como Referência", use_container_width=True):
        st.session_state["pinned_scenario"] = {
            "label": current_label,
            "kpis": kpis,
            "plot_df": plot_df[["distance_km", "soc_pct", "p_bat_kw"]].copy(),
        }
        st.success("Cenário fixado! Altere rota, veículo, condução ou clima na barra lateral para comparar.")
    if btn_col2.button("🗑️ Limpar Referência", use_container_width=True):
        st.session_state["pinned_scenario"] = None

    pinned = st.session_state.get("pinned_scenario")
    if pinned is None:
        st.info(
            "Clique em **📌 Fixar Cenário Atual como Referência** acima e depois altere "
            "a rota (ex.: inverter Ida/Volta), o preset de veículo ou o estilo de condução "
            "para comparar os dois cenários lado a lado."
        )
    else:
        ref_kpis = pinned["kpis"]
        st.markdown(f"**Referência:** {pinned['label']}  \n**Atual:** {current_label}")

        comp_df = pd.DataFrame(
            [
                {
                    "Métrica": "Distância (km)",
                    "Referência": round(ref_kpis["distance_km"], 1),
                    "Atual": round(kpis["distance_km"], 1),
                    "Diferença": f"{kpis['distance_km'] - ref_kpis['distance_km']:+.1f}",
                },
                {
                    "Métrica": "Tempo Estimado (min)",
                    "Referência": round(ref_kpis["duration_min"], 1),
                    "Atual": round(kpis["duration_min"], 1),
                    "Diferença": f"{kpis['duration_min'] - ref_kpis['duration_min']:+.1f}",
                },
                {
                    "Métrica": "Consumo Líquido (kWh)",
                    "Referência": round(ref_kpis["net_energy_kwh"], 2),
                    "Atual": round(kpis["net_energy_kwh"], 2),
                    "Diferença": f"{kpis['net_energy_kwh'] - ref_kpis['net_energy_kwh']:+.2f}",
                },
                {
                    "Métrica": "Eficiência Média (Wh/km)",
                    "Referência": round(ref_kpis["avg_consumption_wh_km"], 1),
                    "Atual": round(kpis["avg_consumption_wh_km"], 1),
                    "Diferença": f"{kpis['avg_consumption_wh_km'] - ref_kpis['avg_consumption_wh_km']:+.1f}",
                },
                {
                    "Métrica": "Energia Regenerada (kWh)",
                    "Referência": round(ref_kpis["energy_regen_kwh"], 2),
                    "Atual": round(kpis["energy_regen_kwh"], 2),
                    "Diferença": f"{kpis['energy_regen_kwh'] - ref_kpis['energy_regen_kwh']:+.2f}",
                },
                {
                    "Métrica": "SOC Final (%)",
                    "Referência": round(ref_kpis["final_soc_pct"], 1),
                    "Atual": round(kpis["final_soc_pct"], 1),
                    "Diferença": f"{kpis['final_soc_pct'] - ref_kpis['final_soc_pct']:+.1f}%",
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        # Overlaid SOC comparison
        fig_comp_soc = go.Figure()
        fig_comp_soc.add_trace(
            go.Scatter(
                x=pinned["plot_df"]["distance_km"],
                y=pinned["plot_df"]["soc_pct"],
                name="SOC — Referência",
                line=dict(color="#94a3b8", width=2, dash="dash"),
            )
        )
        fig_comp_soc.add_trace(
            go.Scatter(
                x=plot_df["distance_km"],
                y=plot_df["soc_pct"],
                name="SOC — Atual",
                line=dict(color="#00D4AA", width=2.5),
            )
        )
        fig_comp_soc.update_layout(
            template="plotly_dark",
            title="Comparativo de Evolução do SOC (%)",
            xaxis_title="Distância (km)",
            yaxis_title="SOC (%)",
            yaxis=dict(range=[0, 105]),
            hovermode="x unified",
            height=330,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=55, b=20),
        )
        st.plotly_chart(fig_comp_soc, use_container_width=True)
