import math
from typing import Dict, Tuple

import pandas as pd
import requests


def default_profile_df() -> pd.DataFrame:
    """Perfil inicial genérico (editável livremente na interface)."""
    return pd.DataFrame(
        [
            {
                "hora": 0,
                "vento_nos": 18.0,
                "vento_dir_origem": 210.0,
                "corrente_nos": 1.0,
                "corrente_dir_destino": 35.0,
                "onda_m": 1.8,
                "recolhimento_m3_h": 0.0,
            },
            {
                "hora": 6,
                "vento_nos": 22.0,
                "vento_dir_origem": 215.0,
                "corrente_nos": 1.2,
                "corrente_dir_destino": 35.0,
                "onda_m": 2.2,
                "recolhimento_m3_h": 0.0,
            },
            {
                "hora": 12,
                "vento_nos": 20.0,
                "vento_dir_origem": 200.0,
                "corrente_nos": 1.0,
                "corrente_dir_destino": 30.0,
                "onda_m": 2.0,
                "recolhimento_m3_h": 0.0,
            },
        ]
    )


def _to_knots(value: float, unit: str) -> float:
    if value is None:
        return 0.0
    u = (unit or "").lower()
    if "kn" in u:
        return float(value)
    if "m/s" in u:
        return float(value) * 1.943844
    # Padrão Open-Meteo para velocidades costuma ser km/h
    return float(value) / 1.852


def fetch_open_meteo_profile(lat: float, lon: float, hours: int) -> Tuple[pd.DataFrame, str]:
    """
    Consulta previsão horária de vento (Weather API) e corrente/onda (Marine API)
    da Open-Meteo e devolve um DataFrame pronto para a tabela editável.
    """
    forecast_days = max(1, min(7, math.ceil(hours / 24) + 1))
    warnings = []

    # 1) Vento a 10m
    w_resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "hourly": "wind_speed_10m,wind_direction_10m",
            "wind_speed_unit": "kn",
            "forecast_days": forecast_days,
            "timezone": "America/Sao_Paulo",
        },
        timeout=15,
    )
    w_resp.raise_for_status()
    w_data = w_resp.json()
    w_hourly = w_data.get("hourly", {})
    w_speeds = w_hourly.get("wind_speed_10m", [])
    w_dirs = w_hourly.get("wind_direction_10m", [])

    # 2) Corrente oceânica e onda
    c_speeds, c_dirs, waves = [], [], []
    c_unit = "km/h"
    try:
        m_resp = requests.get(
            "https://marine-api.open-meteo.com/v1/marine",
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "ocean_current_velocity,ocean_current_direction,wave_height",
                "forecast_days": forecast_days,
                "timezone": "America/Sao_Paulo",
            },
            timeout=15,
        )
        m_resp.raise_for_status()
        m_data = m_resp.json()
        m_hourly = m_data.get("hourly", {})
        c_unit = m_data.get("hourly_units", {}).get("ocean_current_velocity", "km/h")
        c_speeds = m_hourly.get("ocean_current_velocity", [])
        c_dirs = m_hourly.get("ocean_current_direction", [])
        waves = m_hourly.get("wave_height", [])
    except Exception:
        warnings.append(
            "A grade marinha global não retornou dados para este ponto costeiro; "
            "corrente e onda foram preenchidas com valores padrão para ajuste manual."
        )

    rows = []
    n_rows = min(hours + 1, len(w_speeds))
    missing_marine = False

    for h in range(n_rows):
        ws = float(w_speeds[h]) if w_speeds[h] is not None else 10.0
        wd = float(w_dirs[h]) if w_dirs[h] is not None else 180.0

        raw_cs = c_speeds[h] if h < len(c_speeds) else None
        raw_cd = c_dirs[h] if h < len(c_dirs) else None
        raw_wv = waves[h] if h < len(waves) else None

        if raw_cs is None or raw_cd is None:
            missing_marine = True
            cs, cd = 0.5, (wd + 180.0) % 360.0
        else:
            cs = _to_knots(raw_cs, c_unit)
            cd = float(raw_cd)

        wv = float(raw_wv) if raw_wv is not None else 1.0

        rows.append(
            {
                "hora": h,
                "vento_nos": round(ws, 2),
                "vento_dir_origem": round(wd, 1),
                "corrente_nos": round(cs, 2),
                "corrente_dir_destino": round(cd, 1),
                "onda_m": round(wv, 2),
                "recolhimento_m3_h": 0.0,
            }
        )

    if missing_marine and not warnings:
        warnings.append(
            "Ponto muito próximo à costa ou em canal estreito sem célula oceânica global; "
            "corrente estimada automaticamente — ajuste na tabela se tiver medição local."
        )

    return pd.DataFrame(rows), " ".join(warnings)


def lookup_forcing(profile_df: pd.DataFrame, t_hour: float) -> Dict[str, float]:
    """
    Aplica patamares por hora (hold): usa a última linha da tabela com hora <= t_hour.
    """
    df = profile_df.dropna(subset=["hora"]).sort_values("hora")
    valid = df[df["hora"] <= t_hour]
    row = valid.iloc[-1] if not valid.empty else df.iloc[0]

    return {
        "vento_nos": float(row.get("vento_nos", 0.0) or 0.0),
        "vento_dir_origem": float(row.get("vento_dir_origem", 0.0) or 0.0),
        "corrente_nos": float(row.get("corrente_nos", 0.0) or 0.0),
        "corrente_dir_destino": float(row.get("corrente_dir_destino", 0.0) or 0.0),
        "onda_m": float(row.get("onda_m", 1.0) or 0.0),
        "recolhimento_m3_h": max(0.0, float(row.get("recolhimento_m3_h", 0.0) or 0.0)),
    }
