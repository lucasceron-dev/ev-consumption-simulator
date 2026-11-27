# ⚡ EV Route Energy Consumption Simulator

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Telemetry%20Charts-3F4F75?style=flat&logo=plotly&logoColor=white)
![Pytest](https://img.shields.io/badge/Tested%20with-Pytest-0A9EDC?style=flat&logo=pytest&logoColor=white)

An interactive **Electric Vehicle (EV) longitudinal energy consumption simulator** built with **Python** and **Streamlit** that models real-world highway trips over actual elevation profiles using the **Google Routes API v2** and **Google Maps Elevation API**.

---

## ✨ Key Features

- **Real-World Topography & Traffic:** Extracts routes via Google Routes API v2 (`TRAFFIC_AWARE` + speed reading intervals), resamples every ~50 m (Haversine), queries elevation in batches, and applies DEM smoothing for accurate road grade calculation.
- **Physics-Based Longitudinal EV Model:**
  - Rolling resistance, aerodynamic drag (with headwind/tailwind & temperature-dependent air density), gravitational grade forces, and rotational inertia.
  - Lateral acceleration speed limiting on tight curves.
  - Load-dependent motor efficiency curve and regenerative braking with high-SOC derating (`90%–98%`).
  - Cold-weather modeling (ambient temperature effects on usable battery capacity, regen power limits, and HVAC/auxiliary draw).
- **EV Presets & Driving Modes:** Pre-configured profiles (BYD Dolphin, Tesla Model 3, Volvo EX30, Standard EV) + Eco / Normal / Fast driving modes and custom payload settings.
- **2-Leg Charging Stop Planner:** Finds nearby EV chargers along the route and simulates a full trip with an intermediate DC charging stop.
- **Scenario Comparator & Export:** Pin a baseline scenario to compare energy consumption side-by-side across parameters and export telemetry to CSV.
- **Automated Test Suite:** Unit and integration tests covering energy conservation, aerodynamic wind impact, curvature speed limits, cold-weather derating, motor efficiency bounds, and SOC clamping.

---

## 📸 Screenshots

| Route Overview & Map | Route Telemetry |
| :---: | :---: |
| ![Route Overview](screenshots/01_visao_geral_mapa.png) | ![Route Telemetry](screenshots/02_telemetria_rota.png) |

| Battery & Energy Breakdown | Scenario Comparator |
| :---: | :---: |
| ![Battery & Energy](screenshots/03_bateria_energia.png) | ![Scenario Comparator](screenshots/04_comparador_cenarios.png) |

---

## 🏗️ Architecture

```text
├── app.py                   # Interactive Streamlit UI, Plotly dashboards, scenario comparator & CSV export
├── config.py                # Physical constants, EV presets, cold-weather/HVAC models & .env loader
├── route_extractor.py       # Google Routes v2 + Elevation API integration, smoothing & local JSON caching
├── vehicle_model.py         # Time-stepped kinematic solver (dt=1s), energy breakdown & SOC integration
├── tests/
│   └── test_simulator.py    # Pytest unit & integration suite
├── test_simulation.py       # Standalone end-to-end simulation verification script
├── requirements.txt         # Project dependencies
└── .env.example             # Environment variable template
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/lucasceron-dev/ev-consumption-simulator.git
cd ev-consumption-simulator
```

### 2. Configure environment variables
Copy `.env.example` to `.env` and add your Google Cloud API key (with **Routes API**, **Maps Elevation API**, and **Places API** enabled):
```bash
cp .env.example .env
```
```env
GOOGLE_MAPS_API_KEY=your_google_cloud_api_key_here
```

### 3. Install dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 4. Run the application
```bash
streamlit run app.py
```

---

## 🧪 Running Tests

Run the automated test suite with `pytest`:
```bash
pytest -v
```
