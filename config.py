"""Physical constants and default Electric Vehicle (EV) parameters."""

from dataclasses import dataclass
import os
from dotenv import load_dotenv

# Physical constants
G: float = 9.81          # Gravitational acceleration [m/s^2]
RHO_AIR: float = 1.225   # Standard air density at 15°C, sea level [kg/m^3]
P0_PA: float = 101_325.0 # Standard atmospheric pressure [Pa]
R_AIR: float = 287.05    # Specific gas constant for dry air [J/(kg*K)]


def air_density_from_temp(temp_c: float) -> float:
    """Compute dry air density [kg/m^3] at sea level from ambient temperature [°C]."""
    temp_k = max(temp_c + 273.15, 200.0)
    return P0_PA / (R_AIR * temp_k)


def suggested_hvac_kw(temp_c: float) -> float:
    """Estimate typical EV auxiliary + HVAC power draw [kW] from ambient temperature [°C]."""
    base_electronics_kw = 0.4
    if 18.0 <= temp_c <= 23.0:
        hvac = 0.2
    elif temp_c > 23.0:
        # Cooling (AC)
        hvac = min(2.2, 0.2 + 0.14 * (temp_c - 23.0))
    else:
        # Cabin heating (heat pump / PTC)
        hvac = min(3.2, 0.2 + 0.18 * (18.0 - temp_c))
    return round(base_electronics_kw + hvac, 1)


def cold_capacity_factor(temp_c: float) -> float:
    """Return usable battery capacity multiplier [0.85, 1.0] due to cold temperature."""
    if temp_c >= 15.0:
        return 1.0
    if temp_c <= -5.0:
        return 0.85
    return 0.85 + 0.15 * ((temp_c + 5.0) / 20.0)


def cold_regen_factor(temp_c: float) -> float:
    """Return max regenerative power multiplier [0.55, 1.0] due to cold battery cells."""
    if temp_c >= 15.0:
        return 1.0
    if temp_c <= -5.0:
        return 0.55
    return 0.55 + 0.45 * ((temp_c + 5.0) / 20.0)


@dataclass(frozen=True)
class VehicleParams:
    """Physical and powertrain parameters of a passenger EV."""

    mass_kg: float = 1850.0              # Base vehicle mass [kg]
    payload_kg: float = 0.0              # Extra passengers + cargo mass [kg]
    cd: float = 0.28                     # Aerodynamic drag coefficient [-]
    frontal_area_m2: float = 2.35        # Frontal area Af [m^2]
    crr: float = 0.011                   # Rolling resistance coefficient [-]
    delta: float = 1.05                  # Rotational inertia factor [-]
    battery_capacity_kwh: float = 60.0   # Usable battery capacity [kWh]
    initial_soc_pct: float = 90.0        # Initial State of Charge [%]
    drivetrain_eff: float = 0.88         # Nominal motor/transmission traction efficiency [-]
    nominal_power_kw: float = 150.0      # Nominal peak motor power for efficiency map [kW]
    regen_eff: float = 0.65              # Regenerative braking efficiency [-]
    max_regen_kw: float = 60.0           # Maximum regenerative power [kW]
    aux_power_kw: float = 1.0            # Auxiliary & HVAC constant power draw [kW]
    regen_derate_start_soc_pct: float = 90.0  # SOC where regen derating begins [%]
    regen_derate_full_soc_pct: float = 98.0   # SOC where regen is fully disabled [%]
    speed_factor: float = 1.0            # Driving style target speed multiplier [-]
    ambient_temp_c: float = 20.0         # Ambient temperature [°C]
    wind_speed_kmh: float = 0.0          # Headwind (+) / Tailwind (-) speed [km/h]

    # Kinematic simulation limits
    dt_s: float = 1.0                    # Time step [s]
    max_accel_ms2: float = 1.5           # Maximum longitudinal acceleration [m/s^2]
    max_decel_ms2: float = 2.0           # Maximum longitudinal braking deceleration [m/s^2]
    max_lat_accel_ms2: float = 2.5       # Comfortable lateral acceleration limit in curves [m/s^2]

    @property
    def total_mass_kg(self) -> float:
        return self.mass_kg + self.payload_kg


DEFAULT_ORIGIN: str = "Jaraguá do Sul, SC"
DEFAULT_DEST: str = "Curitiba, PR"
DEFAULT_MIN_SOC_PCT: float = 15.0
CACHE_DIR: str = "cache_rotas"

DRIVING_MODES: dict[str, float] = {
    "Eco (85%)": 0.85,
    "Normal (100%)": 1.00,
    "Rápido (115%)": 1.15,
}

VEHICLE_PRESETS: dict[str, dict[str, float]] = {
    "EV Padrão (Passeio)": {
        "mass_kg": 1850.0,
        "cd": 0.28,
        "frontal_area_m2": 2.35,
        "crr": 0.011,
        "battery_capacity_kwh": 60.0,
        "regen_eff": 0.65,
        "max_regen_kw": 60.0,
    },
    "Compacto Urbano (BYD Dolphin)": {
        "mass_kg": 1500.0,
        "cd": 0.30,
        "frontal_area_m2": 2.22,
        "crr": 0.011,
        "battery_capacity_kwh": 45.0,
        "regen_eff": 0.65,
        "max_regen_kw": 45.0,
    },
    "Sedã Aerodinâmico (Tesla Model 3)": {
        "mass_kg": 1830.0,
        "cd": 0.23,
        "frontal_area_m2": 2.22,
        "crr": 0.010,
        "battery_capacity_kwh": 60.0,
        "regen_eff": 0.70,
        "max_regen_kw": 75.0,
    },
    "SUV Compacto (Volvo EX30)": {
        "mass_kg": 1920.0,
        "cd": 0.28,
        "frontal_area_m2": 2.48,
        "crr": 0.012,
        "battery_capacity_kwh": 64.0,
        "regen_eff": 0.65,
        "max_regen_kw": 65.0,
    },
}


def get_google_api_key() -> str:
    """Load and return Google API key from .env (with GOOGLE_PLACES_API_KEY fallback)."""
    load_dotenv()
    api_key = os.getenv("GOOGLE_MAPS_API_KEY") or os.getenv("GOOGLE_PLACES_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Chave de API não encontrada. Defina GOOGLE_MAPS_API_KEY ou "
            "GOOGLE_PLACES_API_KEY no arquivo .env."
        )
    return api_key.strip()
