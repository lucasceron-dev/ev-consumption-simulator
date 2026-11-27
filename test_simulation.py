"""Automated end-to-end test for EV route simulation, energy breakdown, HVAC, and regen derating."""

import numpy as np

from config import DEFAULT_DEST, DEFAULT_ORIGIN, VehicleParams
from route_extractor import _cache_path, extract_route_profile
from vehicle_model import simulate_route


def run_test(use_cache: bool = True) -> None:
    route_df, meta = extract_route_profile(
        origin=DEFAULT_ORIGIN,
        destination=DEFAULT_DEST,
        use_cache=use_cache,
    )

    assert not route_df.empty, "route_df está vazio."
    assert not route_df.isna().any().any(), "NaNs encontrados em route_df."
    assert np.isfinite(route_df.to_numpy()).all(), "Valores não finitos em route_df."

    cache_file = _cache_path(DEFAULT_ORIGIN, DEFAULT_DEST)
    assert cache_file.exists(), f"Cache não foi criado em {cache_file}."

    # 1. Default simulation (includes default 1.0 kW HVAC/aux)
    params = VehicleParams()
    sim_df, kpis = simulate_route(route_df, params)

    assert not sim_df.empty, "sim_df está vazio."
    assert not sim_df.isna().any().any(), "NaNs encontrados em sim_df."
    assert np.isfinite(sim_df.to_numpy()).all(), "Valores não finitos em sim_df."

    # Physical sanity assertions
    assert 100.0 < kpis["distance_km"] < 250.0, f"Distância inesperada: {kpis['distance_km']}"
    assert kpis["elevation_gain_m"] > 800.0, f"Ganho de elevação baixo: {kpis['elevation_gain_m']}"
    assert kpis["net_energy_kwh"] > 0.0, "Consumo líquido deve ser positivo."
    assert 0.0 < kpis["final_soc_pct"] < params.initial_soc_pct, "SOC final fora do esperado."

    # 2. Exact energy breakdown conservation check
    bd = kpis["energy_breakdown_kwh"]
    bd_sum = sum(bd.values())
    assert abs(bd_sum - kpis["net_energy_kwh"]) < 1e-6, (
        f"Balanço energético não fecha: soma={bd_sum:.6f} vs net={kpis['net_energy_kwh']:.6f}"
    )

    # 3. HVAC / Auxiliary load check
    _, kpis_no_aux = simulate_route(route_df, VehicleParams(aux_power_kw=0.0))
    _, kpis_high_aux = simulate_route(route_df, VehicleParams(aux_power_kw=2.0))
    assert kpis_high_aux["net_energy_kwh"] > kpis_no_aux["net_energy_kwh"] + 4.0, (
        "Consumo auxiliar (HVAC) não refletiu corretamente no consumo líquido."
    )

    # 4. High-SOC regen derating check (deterministic 5 km -6% downhill segment)
    import pandas as pd

    s_down = np.arange(0.0, 5050.0, 50.0)
    grade_val = -0.06
    theta_val = np.arctan(grade_val)
    downhill_df = pd.DataFrame(
        {
            "distance_m": s_down,
            "lat": np.full_like(s_down, -25.8),
            "lon": np.full_like(s_down, -48.9),
            "elevation_raw_m": 800.0 + s_down * grade_val,
            "elevation_m": 800.0 + s_down * grade_val,
            "theta_rad": np.full_like(s_down, theta_val),
            "grade_pct": np.full_like(s_down, grade_val * 100.0),
            "target_speed_ms": np.full_like(s_down, 22.0),
        }
    )

    _, kpis_soc80 = simulate_route(
        downhill_df, VehicleParams(initial_soc_pct=80.0, aux_power_kw=0.0)
    )
    _, kpis_soc98 = simulate_route(
        downhill_df, VehicleParams(initial_soc_pct=98.0, aux_power_kw=0.0)
    )
    assert kpis_soc98["regen_derated_loss_kwh"] > 0.1, (
        "Derating de regeneração em SOC alto não foi acionado."
    )
    assert kpis_soc98["energy_regen_kwh"] < kpis_soc80["energy_regen_kwh"], (
        "Energia regenerada em SOC 98% deveria ser menor que em SOC 80%."
    )

    # 5. Driving style (Eco vs Rápido), payload, and temperature air density checks
    _, kpis_eco = simulate_route(route_df, VehicleParams(speed_factor=0.85))
    _, kpis_fast = simulate_route(route_df, VehicleParams(speed_factor=1.15))
    assert kpis_eco["net_energy_kwh"] < kpis_fast["net_energy_kwh"], (
        "Modo Eco (85%) deve consumir menos energia que Rápido (115%)."
    )
    _, kpis_loaded = simulate_route(route_df, VehicleParams(payload_kg=350.0))
    assert kpis_loaded["net_energy_kwh"] > kpis["net_energy_kwh"], (
        "Carga extra (+350 kg) deve aumentar o consumo líquido."
    )
    _, kpis_cold = simulate_route(route_df, VehicleParams(ambient_temp_c=0.0, aux_power_kw=0.0))
    _, kpis_hot = simulate_route(route_df, VehicleParams(ambient_temp_c=35.0, aux_power_kw=0.0))
    assert kpis_cold["energy_breakdown_kwh"]["aero_kwh"] > kpis_hot["energy_breakdown_kwh"]["aero_kwh"], (
        "Ar frio (mais denso) deve gerar maior arrasto aerodinâmico que ar quente."
    )
    assert kpis["estimated_remaining_range_km"] > 50.0, "Autonomia restante estimada inválida."

    print("=== TESTE AUTOMATIZADO CONCLUÍDO COM SUCESSO ===")
    print(f"Rota: {meta['origin']} -> {meta['destination']}")
    print(
        f"Distância: {kpis['distance_km']:.2f} km | "
        f"Tempo: {kpis['duration_min']:.1f} min | "
        f"Ganho elev.: {kpis['elevation_gain_m']:.1f} m"
    )
    print(
        f"Consumo líquido: {kpis['net_energy_kwh']:.2f} kWh ({kpis['avg_consumption_wh_km']:.1f} Wh/km) | "
        f"SOC: {kpis['initial_soc_pct']:.1f}% -> {kpis['final_soc_pct']:.1f}% | "
        f"Autonomia rest.: {kpis['estimated_remaining_range_km']:.0f} km"
    )
    print(
        f"Modo condução: Eco={kpis_eco['net_energy_kwh']:.2f} kWh vs "
        f"Normal={kpis['net_energy_kwh']:.2f} kWh vs Rápido={kpis_fast['net_energy_kwh']:.2f} kWh"
    )
    print(
        f"Carga útil: base={kpis['net_energy_kwh']:.2f} kWh vs +350kg={kpis_loaded['net_energy_kwh']:.2f} kWh"
    )
    print(
        f"Densidade ar (aero): 0°C={kpis_cold['energy_breakdown_kwh']['aero_kwh']:.2f} kWh vs "
        f"35°C={kpis_hot['energy_breakdown_kwh']['aero_kwh']:.2f} kWh"
    )
    print(f"Check conservação: soma={bd_sum:.4f} kWh == net={kpis['net_energy_kwh']:.4f} kWh")
    print(
        f"Check derating SOC alto: "
        f"regen@80%={kpis_soc80['energy_regen_kwh']:.2f} kWh vs "
        f"regen@98%={kpis_soc98['energy_regen_kwh']:.2f} kWh "
        f"(perdido p/ derating={kpis_soc98['regen_derated_loss_kwh']:.2f} kWh)"
    )


if __name__ == "__main__":
    run_test(use_cache=True)
