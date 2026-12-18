import io
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from shapely.geometry import MultiPoint, Point, mapping, shape
from shapely.ops import transform, unary_union
from shapely.prepared import prep

from core.cmems import fetch_cmems_currents_grid
from core.pdf_report import (
    OBS_SAR,
    OBS_TOUCH,
    _clean_observations,
    _draw_scale_bar_and_north,
    _fit_bounds_to_aspect,
    _get_basemap_image,
    _init_pdf,
    _lat_to_my,
    _lon_to_mx,
    _plot_geojson_fc,
    _plot_observations_mpl,
    _plot_shapely_geom,
    _txt,
)

METERS_PER_DEG_LAT = 111320.0
EARTH_RADIUS_KM = 6371.0
KMH_TO_MS = 1.0 / 3.6
HEADERS = {"User-Agent": "SimDeriva-IBAMA/1.0 (https://github.com/tlfarani/simderiva)"}

WEATHER_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
MARINE_API_URL = "https://marine-api.open-meteo.com/v1/marine"

CDSE_ODATA_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CDSE_STAC_URL = "https://stac.dataspace.copernicus.eu/v1/search"

CURR_SRC_OPENMETEO = "Open-Meteo Marine (Padrão, gratuito)"
CURR_SRC_CMEMS = "Copernicus Marine — CMEMS (~9 km, conta gratuita)"

SeedInput = Union[Tuple[float, float], Dict[str, Any]]


@dataclass
class RegionalConfig:
    mode: str = "Encadeado (Regressivo → Progressivo)"
    ref_dt_utc: datetime = datetime(2026, 12, 17, 15, 0)
    backward_days: int = 16
    forward_days: int = 4
    beaching_window_h: float = 24.0     # Janela retroativa de incerteza de chegada na praia (0 a 48h)
    n_particles: int = 600
    wind_drift_factor: float = 0.005    # 0.5% padrão para óleo intemperizado / pelotas em longa deriva
    wind_deflection_deg: float = 15.0
    diffusivity_m2_s: float = 18.0
    grid_size: int = 5
    grid_pad_deg: float = 2.5
    alert_buffer_km: float = 18.0
    dt_hours: float = 1.0
    seed: int = 42
    currents_source: str = CURR_SRC_OPENMETEO
    cmems_username: Optional[str] = None
    cmems_password: Optional[str] = None


def _round_coords(obj: Any, ndigits: int = 5) -> Any:
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, (list, tuple)):
        return [_round_coords(v, ndigits) for v in obj]
    if isinstance(obj, dict):
        return {k: _round_coords(v, ndigits) for k, v in obj.items()}
    return obj


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def parse_utc_datetime(val: Any, fallback_dt: datetime) -> datetime:
    """Converte strings de data/hora (BR ou ISO) para datetime UTC naive; usa fallback_dt se vazio."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return fallback_dt
    if isinstance(val, datetime):
        return val.replace(tzinfo=None)

    s = str(val).strip()
    if not s:
        return fallback_dt
    s_clean = s.replace("UTC", "").replace("utc", "").replace("Z", "").strip()

    try:
        return datetime.fromisoformat(s_clean).replace(tzinfo=None)
    except ValueError:
        pass

    for fmt in (
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%d/%m/%Y %Hh%M",
        "%d/%m/%Y %Hh",
        "%d/%m/%Y",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
    ):
        try:
            dt = datetime.strptime(s_clean, fmt)
            if fmt in ("%d/%m/%Y", "%Y-%m-%d"):
                dt = dt.replace(hour=fallback_dt.hour, minute=fallback_dt.minute)
            return dt
        except ValueError:
            continue

    return fallback_dt


def _normalize_seed_points(seeds: List[SeedInput], fallback_dt: datetime) -> List[Dict[str, Any]]:
    """Aceita tuplas (lat, lon) ou dicionários {lat, lon, dt_utc/data_hora, label}."""
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(seeds, start=1):
        if isinstance(item, dict):
            lat = float(item["lat"])
            lon = float(item["lon"])
            raw_dt = item.get("dt_utc") if item.get("dt_utc") is not None else item.get("data_hora")
            dt_utc = parse_utc_datetime(raw_dt, fallback_dt)
            label = str(item.get("label") or item.get("local") or f"Ponto {idx}").strip()
        else:
            lat, lon = float(item[0]), float(item[1])
            dt_utc = fallback_dt
            label = f"Ponto {idx}"
        out.append({"lat": lat, "lon": lon, "dt_utc": dt_utc, "label": label})
    return out


def _fill_spatial_nans(arr: np.ndarray, default_val: float = 0.0) -> np.ndarray:
    """Preenche nós de terra (NaN) na grade 3D (T, NY, NX) propagando o nó oceânico válido mais próximo."""
    out = arr.astype(float).copy()
    if not np.isnan(out).any():
        return out

    nt, ny, nx = out.shape
    for j in range(ny):
        for i in range(nx):
            col = out[:, j, i]
            valid = ~np.isnan(col)
            if valid.any() and not valid.all():
                idx = np.where(valid)[0]
                out[:, j, i] = np.interp(np.arange(nt), idx, col[valid])

    valid_nodes = ~np.isnan(out[0])
    if not valid_nodes.any():
        return np.full_like(out, default_val)

    vj, vi = np.where(valid_nodes)
    nan_j, nan_i = np.where(~valid_nodes)
    for j, i in zip(nan_j, nan_i):
        d2 = (vj - j) ** 2 + (vi - i) ** 2
        nearest = int(np.argmin(d2))
        out[:, j, i] = out[:, vj[nearest], vi[nearest]]

    return np.nan_to_num(out, nan=default_val)


def _wind_to_uv(speed_ms: np.ndarray, dir_from_deg: np.ndarray, deflection_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    to_rad = np.radians((dir_from_deg + 180.0 - deflection_deg) % 360.0)
    return speed_ms * np.sin(to_rad), speed_ms * np.cos(to_rad)


def _curr_to_uv(speed_ms: np.ndarray, dir_to_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    to_rad = np.radians(dir_to_deg % 360.0)
    return speed_ms * np.sin(to_rad), speed_ms * np.cos(to_rad)


def build_grid_bbox(seed_points: List[Dict[str, Any]], pad_deg: float = 2.5) -> Tuple[float, float, float, float]:
    lats = [p["lat"] for p in seed_points]
    lons = [p["lon"] for p in seed_points]
    lat_min = max(-60.0, min(lats) - pad_deg)
    lat_max = min(15.0, max(lats) + pad_deg)
    lon_min = max(-60.0, min(lons) - pad_deg)
    lon_max = min(-20.0, max(lons) + pad_deg)
    if lat_max - lat_min < 2.5:
        mid = 0.5 * (lat_min + lat_max)
        lat_min, lat_max = mid - 1.25, mid + 1.25
    if lon_max - lon_min < 2.5:
        mid = 0.5 * (lon_min + lon_max)
        lon_min, lon_max = mid - 1.25, mid + 1.25
    return round(lat_min, 3), round(lat_max, 3), round(lon_min, 3), round(lon_max, 3)


def build_copernicus_browser_url(
    lat: float,
    lon: float,
    center_dt_utc: datetime,
    window_days: int = 2,
    zoom: int = 9,
) -> str:
    """Gera link direto do Copernicus Data Space Browser centrado na área para inspeção de Sentinel-1 SAR (VV/VH)."""
    t_from = (center_dt_utc - timedelta(days=window_days)).strftime("%Y-%m-%dT00:00:00.000Z")
    t_to = (center_dt_utc + timedelta(days=window_days)).strftime("%Y-%m-%dT23:59:59.999Z")
    return (
        f"https://browser.dataspace.copernicus.eu/?zoom={zoom}&lat={lat:.5f}&lng={lon:.5f}"
        f"&fromTime={t_from}&toTime={t_to}&datasetId=S1_AWS_IW_VVVH"
    )


def _parse_s1_polarization(prod_name: str) -> str:
    upper = prod_name.upper()
    if "1SDV" in upper or "_DV_" in upper:
        return "VV+VH"
    if "1SSV" in upper or "_SV_" in upper:
        return "VV"
    if "1SDH" in upper or "_DH_" in upper:
        return "HH+HV"
    if "1SSH" in upper or "_SH_" in upper:
        return "HH"
    return "SAR IW"


def search_sentinel1_passes(
    bbox: Tuple[float, float, float, float],
    start_dt_utc: datetime,
    end_dt_utc: datetime,
    target_geojson: Optional[Dict[str, Any]] = None,
    origin_point: Optional[Tuple[float, float]] = None,
    max_results: int = 25,
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Consulta passagens gratuitas do satélite Sentinel-1 (modo IW_GRD) sobre a área de busca
    na API aberta do Copernicus Data Space Ecosystem (OData v1 com fallback STAC v1).
    Não requer autenticação para listagem de metadados e footprints.
    """
    lat_min, lat_max, lon_min, lon_max = bbox
    start_iso = start_dt_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    end_iso = end_dt_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z")

    target_geom = None
    if target_geojson:
        try:
            target_geom = shape(target_geojson)
            if not target_geom.is_valid:
                target_geom = target_geom.buffer(0)
        except Exception:
            target_geom = None

    origin_pt = Point(origin_point[1], origin_point[0]) if origin_point else None

    raw_scenes: List[Dict[str, Any]] = []
    source_used = ""
    errors: List[str] = []

    # 1) Tentativa primária: OData v1 (retorna GeoFootprint e filtra IW_GRD diretamente)
    poly_wkt = (
        f"POLYGON(({lon_min:.4f} {lat_min:.4f}, {lon_max:.4f} {lat_min:.4f}, "
        f"{lon_max:.4f} {lat_max:.4f}, {lon_min:.4f} {lat_max:.4f}, {lon_min:.4f} {lat_min:.4f}))"
    )
    odata_filter = (
        "Collection/Name eq 'SENTINEL-1' "
        f"and OData.CSC.Intersects(area=geography'SRID=4326;{poly_wkt}') "
        f"and ContentDate/Start gt {start_iso} "
        f"and ContentDate/Start lt {end_iso} "
        "and contains(Name,'IW_GRD')"
    )
    try:
        resp = requests.get(
            CDSE_ODATA_URL,
            params={"$filter": odata_filter, "$orderby": "ContentDate/Start desc", "$top": str(max_results)},
            headers=HEADERS,
            timeout=30,
        )
        resp.raise_for_status()
        items = resp.json().get("value", [])
        for it in items:
            name = str(it.get("Name") or it.get("Id") or "")
            dt_str = (it.get("ContentDate") or {}).get("Start")
            fp = it.get("GeoFootprint")
            if not dt_str or not fp:
                continue
            raw_scenes.append({"id": str(it.get("Id") or name), "name": name, "dt_str": dt_str, "footprint": fp})
        source_used = "Copernicus Data Space (OData v1)"
    except Exception as exc:
        errors.append(f"OData: {str(exc)[:120]}")

    # 2) Fallback: STAC v1
    if not raw_scenes and errors:
        try:
            payload = {
                "collections": ["sentinel-1-grd"],
                "bbox": [float(lon_min), float(lat_min), float(lon_max), float(lat_max)],
                "datetime": f"{start_iso}/{end_iso}",
                "limit": int(max_results),
            }
            resp = requests.post(CDSE_STAC_URL, json=payload, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            feats = resp.json().get("features", [])
            for ft in feats:
                props = ft.get("properties") or {}
                name = str(ft.get("id") or "")
                dt_str = props.get("datetime") or props.get("start_datetime")
                fp = ft.get("geometry")
                if not dt_str or not fp:
                    continue
                if "IW" not in name.upper() and str(props.get("sar:instrument_mode", "")).upper() != "IW":
                    continue
                raw_scenes.append({"id": name, "name": name, "dt_str": dt_str, "footprint": fp})
            source_used = "Copernicus Data Space (STAC v1)"
        except Exception as exc:
            errors.append(f"STAC: {str(exc)[:120]}")

    if not raw_scenes:
        if errors:
            return [], "Não foi possível consultar o catálogo Copernicus Data Space: " + " | ".join(errors)
        return [], "Nenhuma passagem Sentinel-1 IW_GRD encontrada nesta área e janela temporal."

    passes: List[Dict[str, Any]] = []
    for sc in raw_scenes:
        dt_utc = parse_utc_datetime(sc["dt_str"], end_dt_utc)
        name = sc["name"]
        fp_gj = sc["footprint"]
        try:
            fp_geom = shape(fp_gj)
            c_lat, c_lon = float(fp_geom.centroid.y), float(fp_geom.centroid.x)
        except Exception:
            continue

        covers_corridor = bool(target_geom is not None and fp_geom.intersects(target_geom))
        covers_origin = bool(origin_pt is not None and fp_geom.contains(origin_pt))

        focus_lat, focus_lon = c_lat, c_lon
        if covers_origin and origin_point is not None:
            focus_lat, focus_lon = origin_point[0], origin_point[1]
        elif covers_corridor and target_geom is not None:
            inter = fp_geom.intersection(target_geom)
            if not inter.is_empty:
                focus_lat, focus_lon = float(inter.centroid.y), float(inter.centroid.x)

        passes.append(
            {
                "id": sc["id"],
                "nome": name,
                "satelite": name[:3].upper() if len(name) >= 3 else "S1",
                "polarizacao": _parse_s1_polarization(name),
                "dt_utc": dt_utc,
                "dt_label": dt_utc.strftime("%d/%m/%Y %H:%M UTC"),
                "cobre_corredor": covers_corridor,
                "cobre_origem": covers_origin,
                "lat_foco": round(focus_lat, 5),
                "lon_foco": round(focus_lon, 5),
                "footprint_geojson": _round_coords(fp_gj, 4),
                "browser_url": build_copernicus_browser_url(focus_lat, focus_lon, dt_utc, window_days=0, zoom=10),
            }
        )

    passes.sort(key=lambda p: (not p["cobre_origem"], not p["cobre_corredor"], -p["dt_utc"].timestamp()))
    n_cov = sum(1 for p in passes if p["cobre_corredor"] or p["cobre_origem"])
    msg = f"{len(passes)} passagem(ns) Sentinel-1 IW_GRD encontrada(s) via {source_used} ({n_cov} cobrindo o corredor/origem)."
    return passes, msg


def fetch_open_meteo_2d_grid(
    bbox: Tuple[float, float, float, float],
    start_dt_utc: datetime,
    end_dt_utc: datetime,
    grid_size: int = 5,
    wind_deflection_deg: float = 15.0,
    fetch_marine_currents: bool = True,
) -> Tuple[Dict[str, Any], str]:
    """Baixa em lote a grade 2D espaço-temporal de vento (10 m) e ondas/correntes na Open-Meteo."""
    lat_min, lat_max, lon_min, lon_max = bbox
    n = max(3, min(7, int(grid_size)))
    lats_1d = np.linspace(lat_min, lat_max, n)
    lons_1d = np.linspace(lon_min, lon_max, n)

    coord_lats: List[float] = []
    coord_lons: List[float] = []
    for la in lats_1d:
        for lo in lons_1d:
            coord_lats.append(round(float(la), 4))
            coord_lons.append(round(float(lo), 4))

    lat_str = ",".join(str(x) for x in coord_lats)
    lon_str = ",".join(str(x) for x in coord_lons)

    now_utc = datetime.utcnow()
    max_forecast = now_utc + timedelta(days=7)
    eff_end = min(end_dt_utc, max_forecast)
    eff_start = min(start_dt_utc, eff_end - timedelta(hours=6))

    start_date_str = eff_start.strftime("%Y-%m-%d")
    end_date_str = eff_end.strftime("%Y-%m-%d")

    warnings: List[str] = []
    if end_dt_utc > max_forecast + timedelta(hours=6):
        warnings.append(f"Horizonte futuro limitado a {eff_end.strftime('%d/%m/%Y')} (teto da previsão Open-Meteo).")

    days_ago = (now_utc - eff_start).days
    weather_url = WEATHER_ARCHIVE_URL if days_ago > 80 else WEATHER_FORECAST_URL

    w_params = {
        "latitude": lat_str,
        "longitude": lon_str,
        "hourly": "wind_speed_10m,wind_direction_10m",
        "wind_speed_unit": "ms",
        "timezone": "UTC",
        "start_date": start_date_str,
        "end_date": end_date_str,
    }
    w_resp = requests.get(weather_url, params=w_params, headers=HEADERS, timeout=45)
    w_resp.raise_for_status()
    w_json = w_resp.json()
    w_list = w_json if isinstance(w_json, list) else [w_json]

    times_str = w_list[0]["hourly"]["time"]
    times_dt = [datetime.fromisoformat(ts) for ts in times_str]
    t0_grid = times_dt[0]
    times_h = np.array([(dt - t0_grid).total_seconds() / 3600.0 for dt in times_dt], dtype=float)
    nt = len(times_h)

    w_spd = np.full((nt, n, n), np.nan, dtype=float)
    w_dir = np.full((nt, n, n), np.nan, dtype=float)
    for idx, item in enumerate(w_list):
        j, i = divmod(idx, n)
        hdata = item.get("hourly") or {}
        spd = hdata.get("wind_speed_10m") or []
        dr = hdata.get("wind_direction_10m") or []
        m_len = min(nt, len(spd), len(dr))
        if m_len > 0:
            w_spd[:m_len, j, i] = np.array([np.nan if v is None else float(v) for v in spd[:m_len]])
            w_dir[:m_len, j, i] = np.array([np.nan if v is None else float(v) for v in dr[:m_len]])

    w_spd = _fill_spatial_nans(w_spd, default_val=5.0)
    w_dir = _fill_spatial_nans(w_dir, default_val=135.0)
    u_wind, v_wind = _wind_to_uv(w_spd, w_dir, wind_deflection_deg)

    u_curr = np.zeros((nt, n, n), dtype=float)
    v_curr = np.zeros((nt, n, n), dtype=float)
    wave_m = np.full((nt, n, n), 1.2, dtype=float)
    has_currents = False
    curr_source = "Sem correntes (vento puro)"

    m_vars = "ocean_current_velocity,ocean_current_direction,wave_height" if fetch_marine_currents else "wave_height"
    m_params = {
        "latitude": lat_str,
        "longitude": lon_str,
        "hourly": m_vars,
        "timezone": "UTC",
        "start_date": start_date_str,
        "end_date": end_date_str,
    }
    try:
        m_resp = requests.get(MARINE_API_URL, params=m_params, headers=HEADERS, timeout=45)
        m_resp.raise_for_status()
        m_json = m_resp.json()
        m_list = m_json if isinstance(m_json, list) else [m_json]

        c_spd_raw = np.full((nt, n, n), np.nan, dtype=float)
        c_dir_raw = np.full((nt, n, n), np.nan, dtype=float)
        wv_raw = np.full((nt, n, n), np.nan, dtype=float)

        m_times = m_list[0].get("hourly", {}).get("time", [])
        time_idx_map = {ts: k for k, ts in enumerate(times_str)}
        mapped_pos = [time_idx_map.get(ts, -1) for ts in m_times]

        for idx, item in enumerate(m_list):
            j, i = divmod(idx, n)
            hdata = item.get("hourly") or {}
            cv = hdata.get("ocean_current_velocity") or []
            cd = hdata.get("ocean_current_direction") or []
            wh = hdata.get("wave_height") or []
            for k_m, k_w in enumerate(mapped_pos):
                if k_w < 0:
                    continue
                if fetch_marine_currents and k_m < len(cv) and cv[k_m] is not None:
                    c_spd_raw[k_w, j, i] = float(cv[k_m]) * KMH_TO_MS
                if fetch_marine_currents and k_m < len(cd) and cd[k_m] is not None:
                    c_dir_raw[k_w, j, i] = float(cd[k_m])
                if k_m < len(wh) and wh[k_m] is not None:
                    wv_raw[k_w, j, i] = float(wh[k_m])

        if fetch_marine_currents:
            if not np.isnan(c_spd_raw).all() and not np.isnan(c_dir_raw).all():
                c_spd_filled = _fill_spatial_nans(c_spd_raw, default_val=0.0)
                c_dir_filled = _fill_spatial_nans(c_dir_raw, default_val=0.0)
                u_curr, v_curr = _curr_to_uv(c_spd_filled, c_dir_filled)
                has_currents = True
                curr_source = f"Open-Meteo Marine ({n * n} nós)"
            else:
                warnings.append("Open-Meteo Marine sem dados de corrente para esta janela; usando deriva eólica pura.")

        if not np.isnan(wv_raw).all():
            wave_m = _fill_spatial_nans(wv_raw, default_val=1.2)
    except Exception as exc:
        warnings.append(f"Marine API indisponível ({exc}); simulação executada apenas com vento 2D.")

    grid = {
        "lats": lats_1d,
        "lons": lons_1d,
        "t0_utc": t0_grid,
        "times_h": times_h,
        "u_wind": u_wind,
        "v_wind": v_wind,
        "wave_m": wave_m,
        "curr_lats": lats_1d,
        "curr_lons": lons_1d,
        "curr_t0_utc": t0_grid,
        "curr_times_h": times_h,
        "u_curr": u_curr,
        "v_curr": v_curr,
        "curr_source": curr_source,
        "curr_n_nodes": n * n,
        "bbox": bbox,
        "has_currents": has_currents,
        "n_nodes": n * n,
        "n_hours": nt,
    }
    return grid, " ".join(warnings)


def _interp_3d_trilinear(
    field_3d: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    times_h: np.ndarray,
    p_lat: np.ndarray,
    p_lon: np.ndarray,
    t_h: float,
) -> np.ndarray:
    if len(times_h) == 1:
        it0, it1, wt = 0, 0, 0.0
    else:
        t_c = float(np.clip(t_h, times_h[0], times_h[-1]))
        it1 = int(np.searchsorted(times_h, t_c, side="right"))
        it1 = min(max(it1, 1), len(times_h) - 1)
        it0 = it1 - 1
        wt = (t_c - times_h[it0]) / max(times_h[it1] - times_h[it0], 1e-9)

    ny, nx = len(lats), len(lons)
    if ny < 2 or nx < 2:
        val = (1.0 - wt) * field_3d[it0, 0, 0] + wt * field_3d[it1, 0, 0]
        return np.full(len(p_lat), float(val), dtype=float)

    lat_c = np.clip(p_lat, lats[0], lats[-1])
    lon_c = np.clip(p_lon, lons[0], lons[-1])

    fy = (lat_c - lats[0]) / max(lats[-1] - lats[0], 1e-9) * (ny - 1)
    fx = (lon_c - lons[0]) / max(lons[-1] - lons[0], 1e-9) * (nx - 1)

    j0 = np.clip(np.floor(fy).astype(int), 0, ny - 2)
    i0 = np.clip(np.floor(fx).astype(int), 0, nx - 2)
    j1 = j0 + 1
    i1 = i0 + 1
    wy = fy - j0
    wx = fx - i0

    w00 = (1.0 - wy) * (1.0 - wx)
    w01 = (1.0 - wy) * wx
    w10 = wy * (1.0 - wx)
    w11 = wy * wx

    f0 = field_3d[it0]
    f1 = field_3d[it1]
    v0 = w00 * f0[j0, i0] + w01 * f0[j0, i1] + w10 * f0[j1, i0] + w11 * f0[j1, i1]
    v1 = w00 * f1[j0, i0] + w01 * f1[j0, i1] + w10 * f1[j1, i0] + w11 * f1[j1, i1]
    return (1.0 - wt) * v0 + wt * v1


def interpolate_grid_uv(
    grid: Dict[str, Any],
    p_lat: np.ndarray,
    p_lon: np.ndarray,
    cur_dt_utc: datetime,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_w_h = (cur_dt_utc - grid["t0_utc"]).total_seconds() / 3600.0
    u_w = _interp_3d_trilinear(grid["u_wind"], grid["lats"], grid["lons"], grid["times_h"], p_lat, p_lon, t_w_h)
    v_w = _interp_3d_trilinear(grid["v_wind"], grid["lats"], grid["lons"], grid["times_h"], p_lat, p_lon, t_w_h)
    wv = _interp_3d_trilinear(grid["wave_m"], grid["lats"], grid["lons"], grid["times_h"], p_lat, p_lon, t_w_h)

    curr_t0 = grid.get("curr_t0_utc", grid["t0_utc"])
    curr_lats = grid.get("curr_lats", grid["lats"])
    curr_lons = grid.get("curr_lons", grid["lons"])
    curr_times_h = grid.get("curr_times_h", grid["times_h"])
    t_c_h = (cur_dt_utc - curr_t0).total_seconds() / 3600.0

    u_c = _interp_3d_trilinear(grid["u_curr"], curr_lats, curr_lons, curr_times_h, p_lat, p_lon, t_c_h)
    v_c = _interp_3d_trilinear(grid["v_curr"], curr_lats, curr_lons, curr_times_h, p_lat, p_lon, t_c_h)
    return u_w, v_w, u_c, v_c, wv


def _prepare_land(land_geojson: Optional[Dict[str, Any]]):
    if not land_geojson:
        return None, None
    geoms = []
    feats = land_geojson.get("features", []) if land_geojson.get("type") == "FeatureCollection" else [land_geojson]
    for feat in feats:
        g_raw = feat.get("geometry") if isinstance(feat, dict) and "geometry" in feat else feat
        if not g_raw:
            continue
        g = shape(g_raw)
        geoms.append(g if g.is_valid else g.buffer(0))
    if not geoms:
        return None, None
    merged = unary_union(geoms)
    if not merged.is_valid:
        merged = merged.buffer(0)
    return prep(merged), merged


def _nudge_off_land(lat: float, lon: float, land_mask, land_geom) -> Tuple[float, float]:
    if land_mask is None or land_geom is None:
        return lat, lon
    if not land_mask.contains(Point(lon, lat)):
        return lat, lon

    for r_deg in (0.015, 0.03, 0.06, 0.10, 0.16, 0.25):
        for ang_deg in range(0, 360, 15):
            ang = math.radians(ang_deg)
            c_lon = lon + r_deg * math.cos(ang)
            c_lat = lat + r_deg * math.sin(ang)
            if not land_mask.contains(Point(c_lon, c_lat)):
                return c_lat, c_lon
    return lat, lon


def _build_corridor_geojson(
    lons: np.ndarray,
    lats: np.ndarray,
    buffer_km: float = 4.5,
    land_geom=None,
) -> Optional[Dict[str, Any]]:
    if len(lons) == 0:
        return None
    if len(lons) > 900:
        idx = np.linspace(0, len(lons) - 1, 900, dtype=int)
        lons_s, lats_s = lons[idx], lats[idx]
    else:
        lons_s, lats_s = lons, lats

    lat0 = float(np.mean(lats_s))
    lon0 = float(np.mean(lons_s))
    cos_lat = max(math.cos(math.radians(lat0)), 0.15)

    xs = (lons_s - lon0) * METERS_PER_DEG_LAT * cos_lat
    ys = (lats_s - lat0) * METERS_PER_DEG_LAT
    pts = MultiPoint(np.column_stack([xs, ys]))

    rad_m = max(1500.0, float(buffer_km) * 1000.0)
    poly_m = pts.buffer(rad_m, quad_segs=5).simplify(rad_m * 0.25, preserve_topology=True)

    def _m_to_deg(x, y, z=None):
        return (lon0 + x / (METERS_PER_DEG_LAT * cos_lat), lat0 + y / METERS_PER_DEG_LAT)

    poly_deg = transform(_m_to_deg, poly_m)
    if not poly_deg.is_valid:
        poly_deg = poly_deg.buffer(0)

    if land_geom is not None:
        clipped = poly_deg.difference(land_geom)
        if not clipped.is_empty:
            poly_deg = clipped
            if not poly_deg.is_valid:
                poly_deg = poly_deg.buffer(0)

    if poly_deg.geom_type == "GeometryCollection":
        polys = [g for g in poly_deg.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
        if not polys:
            return None
        poly_deg = unary_union(polys)

    return _round_coords(mapping(poly_deg), 5)


def extract_alert_coastline(
    land_geom,
    fwd_lons: np.ndarray,
    fwd_lats: np.ndarray,
    beached_pts: List[List[float]],
    alert_buffer_km: float = 18.0,
) -> Tuple[Optional[Dict[str, Any]], float]:
    if land_geom is None:
        return None, 0.0

    all_lons = list(fwd_lons)
    all_lats = list(fwd_lats)
    for la, lo in beached_pts:
        all_lats.append(la)
        all_lons.append(lo)

    if not all_lons:
        return None, 0.0

    lons_arr = np.array(all_lons, dtype=float)
    lats_arr = np.array(all_lats, dtype=float)
    if len(lons_arr) > 700:
        idx = np.linspace(0, len(lons_arr) - 1, 700, dtype=int)
        lons_arr, lats_arr = lons_arr[idx], lats_arr[idx]

    lat0 = float(np.mean(lats_arr))
    lon0 = float(np.mean(lons_arr))
    cos_lat = max(math.cos(math.radians(lat0)), 0.15)

    def _m_to_deg(x, y, z=None):
        return (lon0 + x / (METERS_PER_DEG_LAT * cos_lat), lat0 + y / METERS_PER_DEG_LAT)

    def _deg_to_m(lon, lat, z=None):
        return ((lon - lon0) * METERS_PER_DEG_LAT * cos_lat, (lat - lat0) * METERS_PER_DEG_LAT)

    xs = (lons_arr - lon0) * METERS_PER_DEG_LAT * cos_lat
    ys = (lats_arr - lat0) * METERS_PER_DEG_LAT
    buf_m = max(3000.0, float(alert_buffer_km) * 1000.0)
    risk_zone_deg = transform(_m_to_deg, MultiPoint(np.column_stack([xs, ys])).buffer(buf_m, quad_segs=4))

    alert_geom = land_geom.boundary.intersection(risk_zone_deg)
    if alert_geom.is_empty:
        return None, 0.0

    if alert_geom.geom_type == "GeometryCollection":
        lines = [g for g in alert_geom.geoms if g.geom_type in ("LineString", "MultiLineString")]
        if not lines:
            return None, 0.0
        alert_geom = unary_union(lines)

    length_km = transform(_deg_to_m, alert_geom).length / 1000.0
    return _round_coords(mapping(alert_geom), 5), round(length_km, 1)


def _group_spread_km(p_lat: np.ndarray, p_lon: np.ndarray, p_group: np.ndarray, mask: np.ndarray, n_groups: int) -> Optional[Tuple[float, Tuple[float, float]]]:
    """Calcula a maior distância entre centróides de grupos ativos (métrica de convergência entre praias)."""
    centroids: List[Tuple[float, float]] = []
    for g_id in range(n_groups):
        gm = mask & (p_group == g_id)
        if not np.any(gm):
            return None
        centroids.append((float(np.mean(p_lat[gm])), float(np.mean(p_lon[gm]))))

    max_d = 0.0
    for a in range(len(centroids)):
        for b in range(a + 1, len(centroids)):
            d = _haversine_km(centroids[a][0], centroids[a][1], centroids[b][0], centroids[b][1])
            if d > max_d:
                max_d = d
    grand_lat = sum(c[0] for c in centroids) / len(centroids)
    grand_lon = sum(c[1] for c in centroids) / len(centroids)
    return max_d, (round(grand_lat, 6), round(grand_lon, 6))


def _run_lagrangian_leg(
    seed_points: List[Dict[str, Any]],
    grid: Dict[str, Any],
    master_start_dt: datetime,
    master_end_dt: datetime,
    direction: int,  # -1 = regressivo (master_start > master_end), +1 = progressivo (master_start < master_end)
    cfg: RegionalConfig,
    land_mask=None,
    land_geom=None,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """
    Executa uma perna lagrangiana sincronizada em UTC respeitando a data/hora individual de cada ponto
    e a janela de incerteza de encalhe (beaching_window_h) no modo regressivo.
    """
    rng = rng or np.random.default_rng(cfg.seed)
    n_seeds = len(seed_points)
    per_seed = max(25, int(round(cfg.n_particles / max(1, n_seeds))))

    p_lat_list, p_lon_list, p_rel_list, p_grp_list = [], [], [], []
    end_epoch_guard = master_end_dt.timestamp()

    for g_idx, sp in enumerate(seed_points):
        w_lat, w_lon = _nudge_off_land(sp["lat"], sp["lon"], land_mask, land_geom)
        cos_lat = max(math.cos(math.radians(w_lat)), 0.15)
        jx = rng.normal(0.0, 450.0, per_seed)
        jy = rng.normal(0.0, 450.0, per_seed)
        p_lon_list.append(w_lon + jx / (METERS_PER_DEG_LAT * cos_lat))
        p_lat_list.append(w_lat + jy / METERS_PER_DEG_LAT)

        base_ep = sp["dt_utc"].timestamp()
        if direction == -1 and cfg.beaching_window_h > 0:
            # Distribui a partida retroativa na janela [dt_avistagem - beaching_window_h, dt_avistagem]
            offsets_sec = rng.uniform(0.0, float(cfg.beaching_window_h) * 3600.0, per_seed)
            rel_ep = np.maximum(base_ep - offsets_sec, end_epoch_guard + 3600.0)
        else:
            rel_ep = np.full(per_seed, base_ep, dtype=float)

        p_rel_list.append(rel_ep)
        p_grp_list.append(np.full(per_seed, g_idx, dtype=int))

    p_lat = np.concatenate(p_lat_list)
    p_lon = np.concatenate(p_lon_list)
    p_rel_epoch = np.concatenate(p_rel_list)
    p_group = np.concatenate(p_grp_list)
    p_status = np.zeros(len(p_lat), dtype=int)

    dt_h = float(cfg.dt_hours)
    dt_s = dt_h * 3600.0
    span_h = abs((master_end_dt - master_start_dt).total_seconds()) / 3600.0
    n_steps = max(1, int(math.ceil(span_h / dt_h)))

    corridor_lons: List[np.ndarray] = []
    corridor_lats: List[np.ndarray] = []
    centroid_track: List[List[float]] = []
    daily_frames: List[Dict[str, Any]] = []
    beached_records: List[Dict[str, Any]] = []
    cloud_history: List[Dict[str, Any]] = []

    cloud_stride = max(1, int(round(3.0 / dt_h)))
    sample_stride = max(1, int(round(6.0 / dt_h)))
    daily_stride = max(1, int(round(24.0 / dt_h)))

    # Referência inicial de separação entre praias (para avaliar convergência no regressivo)
    init_spread_km = 0.0
    if n_seeds >= 2:
        for a in range(n_seeds):
            for b in range(a + 1, n_seeds):
                d_ab = _haversine_km(seed_points[a]["lat"], seed_points[a]["lon"], seed_points[b]["lat"], seed_points[b]["lon"])
                if d_ab > init_spread_km:
                    init_spread_km = d_ab

    best_conv: Optional[Dict[str, Any]] = None

    for step in range(1, n_steps + 1):
        cur_dt_mid = master_start_dt + timedelta(hours=direction * (step - 0.5) * dt_h)
        cur_dt_step = master_start_dt + timedelta(hours=direction * step * dt_h)
        mid_ep = cur_dt_mid.timestamp()
        step_ep = cur_dt_step.timestamp()

        released_mid = (p_rel_epoch >= mid_ep) if direction == -1 else (p_rel_epoch <= mid_ep)
        active = (p_status == 0) & released_mid
        n_act = int(np.sum(active))

        if n_act > 0:
            u_w, v_w, u_c, v_c, wv = interpolate_grid_uv(grid, p_lat[active], p_lon[active], cur_dt_mid)

            u_adv = direction * (u_c + cfg.wind_drift_factor * u_w)
            v_adv = direction * (v_c + cfg.wind_drift_factor * v_w)

            wave_boost = 1.0 + 0.25 * np.maximum(0.0, wv)
            sigma_m = np.sqrt(2.0 * cfg.diffusivity_m2_s * wave_boost * dt_s)

            dx_m = u_adv * dt_s + rng.normal(0.0, sigma_m, n_act)
            dy_m = v_adv * dt_s + rng.normal(0.0, sigma_m, n_act)

            cos_lat = np.clip(np.cos(np.radians(p_lat[active])), 0.15, 1.0)
            cand_lon = p_lon[active] + dx_m / (METERS_PER_DEG_LAT * cos_lat)
            cand_lat = p_lat[active] + dy_m / METERS_PER_DEG_LAT

            new_status = np.zeros(n_act, dtype=int)
            if land_mask is not None:
                for idx_i in range(n_act):
                    if land_mask.contains(Point(float(cand_lon[idx_i]), float(cand_lat[idx_i]))):
                        if direction == 1:
                            new_status[idx_i] = 1
                            cand_lon[idx_i] = p_lon[active][idx_i]
                            cand_lat[idx_i] = p_lat[active][idx_i]
                            beached_records.append(
                                {
                                    "lat": round(float(cand_lat[idx_i]), 5),
                                    "lon": round(float(cand_lon[idx_i]), 5),
                                    "dt_utc": cur_dt_step.strftime("%d/%m/%Y %H:%M UTC"),
                                    "hora_rel": round(step * dt_h, 1),
                                }
                            )
                        else:
                            alt1_lon, alt1_lat = p_lon[active][idx_i], cand_lat[idx_i]
                            alt2_lon, alt2_lat = cand_lon[idx_i], p_lat[active][idx_i]
                            if not land_mask.contains(Point(float(alt1_lon), float(alt1_lat))):
                                cand_lon[idx_i], cand_lat[idx_i] = alt1_lon, alt1_lat
                            elif not land_mask.contains(Point(float(alt2_lon), float(alt2_lat))):
                                cand_lon[idx_i], cand_lat[idx_i] = alt2_lon, alt2_lat
                            else:
                                cand_lon[idx_i], cand_lat[idx_i] = p_lon[active][idx_i], p_lat[active][idx_i]

            p_lon[active] = cand_lon
            p_lat[active] = cand_lat
            p_status[active] = new_status

        released_step = (p_rel_epoch >= step_ep) if direction == -1 else (p_rel_epoch <= step_ep)
        alive_rel = (p_status == 0) & released_step

        if (step % cloud_stride == 0 or step == n_steps) and np.any(alive_rel):
            c_lat = float(np.mean(p_lat[alive_rel]))
            c_lon = float(np.mean(p_lon[alive_rel]))
            cloud_history.append(
                {
                    "dt_utc": cur_dt_step,
                    "lats": p_lat[alive_rel].astype(np.float32).copy(),
                    "lons": p_lon[alive_rel].astype(np.float32).copy(),
                    "centroid": (c_lat, c_lon),
                }
            )
            # Checa convergência entre múltiplos pontos no modo regressivo
            if direction == -1 and n_seeds >= 2:
                spread_res = _group_spread_km(p_lat, p_lon, p_group, alive_rel, n_seeds)
                if spread_res is not None:
                    sp_km, sp_cent = spread_res
                    if best_conv is None or sp_km < best_conv["spread_km"]:
                        best_conv = {
                            "dt_utc": cur_dt_step,
                            "spread_km": round(sp_km, 1),
                            "centroid": sp_cent,
                            "lats": p_lat[alive_rel].copy(),
                            "lons": p_lon[alive_rel].copy(),
                        }

        if (step % sample_stride == 0 or step == n_steps) and np.any(alive_rel):
            corridor_lons.append(p_lon[alive_rel].copy())
            corridor_lats.append(p_lat[alive_rel].copy())
            centroid_track.append([float(np.mean(p_lat[alive_rel])), float(np.mean(p_lon[alive_rel]))])

        if (step % daily_stride == 0 or step == n_steps) and np.any(released_step):
            beached_n = int(np.sum((p_status == 1) & released_step))
            n_rel = max(1, int(np.sum(released_step)))
            daily_frames.append(
                {
                    "passo_h": round(direction * step * dt_h, 1),
                    "dt_utc": cur_dt_step.strftime("%d/%m/%Y %H:%M UTC"),
                    "lat_centro": round(float(np.mean(p_lat[alive_rel])) if np.any(alive_rel) else float(np.mean(p_lat[released_step])), 5),
                    "lon_centro": round(float(np.mean(p_lon[alive_rel])) if np.any(alive_rel) else float(np.mean(p_lon[released_step])), 5),
                    "pct_no_mar": round(100.0 * float(np.sum(alive_rel)) / n_rel, 1),
                    "pct_encalhado": round(100.0 * beached_n / n_rel, 1),
                }
            )

    if not corridor_lons:
        corridor_lons = [p_lon.copy()]
        corridor_lats = [p_lat.copy()]

    all_lons = np.concatenate(corridor_lons)
    all_lats = np.concatenate(corridor_lats)
    corridor_gj = _build_corridor_geojson(all_lons, all_lats, buffer_km=5.5, land_geom=land_geom)

    # Determina origem/fim: se regressivo com 2+ pontos e houve convergência, usa o ponto de convergência
    final_mask = (p_status == 0) if np.any(p_status == 0) else np.ones(len(p_lat), dtype=bool)
    end_dt_out = master_start_dt + timedelta(hours=direction * n_steps * dt_h)
    origin_method = "Centróide no horizonte regressivo"
    convergence_spread_km = None

    if direction == -1 and n_seeds >= 2 and best_conv is not None:
        convergence_spread_km = best_conv["spread_km"]
        if init_spread_km > 1.0 and best_conv["spread_km"] < init_spread_km * 0.85:
            end_lat, end_lon = best_conv["centroid"]
            end_dt_out = best_conv["dt_utc"]
            end_envelope = _build_corridor_geojson(best_conv["lons"], best_conv["lats"], buffer_km=6.5, land_geom=land_geom)
            origin_method = f"Convergência entre {n_seeds} pontos (dispersão {best_conv['spread_km']:.0f} km vs. {init_spread_km:.0f} km iniciais)"
        else:
            end_lat = round(float(np.mean(p_lat[final_mask])), 6)
            end_lon = round(float(np.mean(p_lon[final_mask])), 6)
            end_envelope = _build_corridor_geojson(p_lon[final_mask], p_lat[final_mask], buffer_km=6.5, land_geom=land_geom)
            origin_method = (
                f"Sem convergência clara entre os {n_seeds} pontos (dispersão mín. {best_conv['spread_km']:.0f} km) "
                "— avalie rodar praias separadamente ou ajustar arraste eólico"
            )
    else:
        end_lat = round(float(np.mean(p_lat[final_mask])), 6)
        end_lon = round(float(np.mean(p_lon[final_mask])), 6)
        end_envelope = _build_corridor_geojson(p_lon[final_mask], p_lat[final_mask], buffer_km=6.5, land_geom=land_geom)

    return {
        "direction": direction,
        "start_dt_utc": master_start_dt,
        "end_dt_utc": end_dt_out,
        "corridor_geojson": corridor_gj,
        "end_envelope_geojson": end_envelope,
        "end_centroid": (end_lat, end_lon),
        "origin_method": origin_method,
        "convergence_spread_km": convergence_spread_km,
        "centroid_track": [[round(p[0], 5), round(p[1], 5)] for p in centroid_track],
        "cloud_history": cloud_history,
        "all_lons": all_lons,
        "all_lats": all_lats,
        "beached_records": beached_records,
        "daily_df": pd.DataFrame(daily_frames),
    }


def run_regional_analysis(
    cfg: RegionalConfig,
    seed_points: List[SeedInput],
    land_geojson: Optional[Dict[str, Any]] = None,
    extra_forward_points: Optional[List[SeedInput]] = None,
    preloaded_grid: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Orquestra a modelagem regional multi-dias em grade 2D (Open-Meteo ou CMEMS) com:
    - data/hora individual por ponto observado;
    - janela retroativa de incerteza de encalhe (beaching_window_h);
    - detecção de origem por convergência entre múltiplos pontos.
    """
    if not seed_points:
        raise ValueError("Informe ao menos um ponto de referência (origem ou toque confirmado).")

    norm_seeds = _normalize_seed_points(seed_points, cfg.ref_dt_utc)
    norm_extra = _normalize_seed_points(extra_forward_points or [], cfg.ref_dt_utc)
    land_mask, land_geom = _prepare_land(land_geojson)

    do_back = "Regressivo" in cfg.mode
    do_fwd = "Progressivo" in cfg.mode

    seed_dts = [s["dt_utc"] for s in norm_seeds]
    extra_dts = [s["dt_utc"] for s in norm_extra]

    if do_back:
        back_start_dt = max(seed_dts)
        min_seed_dt = min(seed_dts)
        target_origin_dt = cfg.ref_dt_utc - timedelta(days=cfg.backward_days)
        min_allowed_origin = min_seed_dt - timedelta(hours=max(24.0, float(cfg.beaching_window_h) + 12.0))
        if target_origin_dt > min_allowed_origin:
            target_origin_dt = min_allowed_origin
        grid_start_dt = target_origin_dt - timedelta(hours=6)
    else:
        back_start_dt = max(seed_dts)
        target_origin_dt = min(seed_dts)
        grid_start_dt = min(seed_dts + extra_dts) - timedelta(hours=6)

    if do_fwd:
        fwd_end_dt = max([cfg.ref_dt_utc] + seed_dts + extra_dts) + timedelta(days=cfg.forward_days)
        grid_end_dt = fwd_end_dt + timedelta(hours=6)
    else:
        fwd_end_dt = back_start_dt
        grid_end_dt = back_start_dt + timedelta(hours=6)

    all_ref_pts = norm_seeds + norm_extra
    bbox = build_grid_bbox(all_ref_pts, pad_deg=cfg.grid_pad_deg)

    status_notes: List[str] = []
    if preloaded_grid is not None:
        grid = preloaded_grid
        met_msg = ""
    else:
        want_cmems = "Copernicus" in cfg.currents_source or "CMEMS" in cfg.currents_source
        cmems_arrays = None
        if want_cmems:
            cmems_arrays, cmems_msg = fetch_cmems_currents_grid(
                bbox=bbox,
                start_dt_utc=grid_start_dt,
                end_dt_utc=grid_end_dt,
                username=cfg.cmems_username or "",
                password=cfg.cmems_password or "",
            )
            if cmems_msg:
                status_notes.append(cmems_msg)

        grid, met_msg = fetch_open_meteo_2d_grid(
            bbox=bbox,
            start_dt_utc=grid_start_dt,
            end_dt_utc=grid_end_dt,
            grid_size=cfg.grid_size,
            wind_deflection_deg=cfg.wind_deflection_deg,
            fetch_marine_currents=(cmems_arrays is None),
        )
        if cmems_arrays is not None:
            grid.update(cmems_arrays)
            grid["has_currents"] = True

    if met_msg:
        status_notes.append(met_msg)

    rng = np.random.default_rng(cfg.seed)
    back_res = None
    fwd_res = None
    estimated_origin = None

    if do_back:
        back_res = _run_lagrangian_leg(
            seed_points=norm_seeds,
            grid=grid,
            master_start_dt=back_start_dt,
            master_end_dt=target_origin_dt,
            direction=-1,
            cfg=cfg,
            land_mask=land_mask,
            land_geom=land_geom,
            rng=rng,
        )
        estimated_origin = {
            "lat": back_res["end_centroid"][0],
            "lon": back_res["end_centroid"][1],
            "dt_utc": back_res["end_dt_utc"],
            "dt_label": back_res["end_dt_utc"].strftime("%d/%m/%Y %H:%M UTC"),
            "method": back_res["origin_method"],
            "convergence_spread_km": back_res["convergence_spread_km"],
            "copernicus_browser_url": build_copernicus_browser_url(
                back_res["end_centroid"][0], back_res["end_centroid"][1], back_res["end_dt_utc"]
            ),
        }

    if do_fwd:
        if do_back and estimated_origin is not None:
            fwd_seeds = [
                {
                    "lat": estimated_origin["lat"],
                    "lon": estimated_origin["lon"],
                    "dt_utc": estimated_origin["dt_utc"],
                    "label": "Origem Estimada",
                }
            ]
            if norm_extra:
                fwd_seeds.extend(norm_extra)
        else:
            fwd_seeds = list(norm_seeds) + list(norm_extra)

        fwd_start_dt = min(s["dt_utc"] for s in fwd_seeds)
        fwd_res = _run_lagrangian_leg(
            seed_points=fwd_seeds,
            grid=grid,
            master_start_dt=fwd_start_dt,
            master_end_dt=fwd_end_dt,
            direction=+1,
            cfg=cfg,
            land_mask=land_mask,
            land_geom=land_geom,
            rng=rng,
        )

    alert_coast_gj = None
    alert_coast_km = 0.0
    if fwd_res is not None and land_geom is not None:
        beached_pts = [[r["lat"], r["lon"]] for r in fwd_res["beached_records"]]
        alert_coast_gj, alert_coast_km = extract_alert_coastline(
            land_geom,
            fwd_res["all_lons"],
            fwd_res["all_lats"],
            beached_pts,
            alert_buffer_km=cfg.alert_buffer_km,
        )

    # Bounding box justo da trajetória para a busca de passagens Sentinel-1
    search_lats = [s["lat"] for s in all_ref_pts]
    search_lons = [s["lon"] for s in all_ref_pts]
    for leg in (back_res, fwd_res):
        if leg and len(leg.get("all_lats", [])) > 0:
            search_lats.extend([float(np.min(leg["all_lats"])), float(np.max(leg["all_lats"]))])
            search_lons.extend([float(np.min(leg["all_lons"])), float(np.max(leg["all_lons"]))])
    corridor_bbox = (
        round(min(search_lats) - 0.35, 4),
        round(max(search_lats) + 0.35, 4),
        round(min(search_lons) - 0.35, 4),
        round(max(search_lons) + 0.35, 4),
    )

    return {
        "mode": cfg.mode,
        "ref_dt_utc": cfg.ref_dt_utc,
        "beaching_window_h": cfg.beaching_window_h,
        "wind_drift_pct": round(cfg.wind_drift_factor * 100.0, 2),
        "grid_info": {
            "bbox": grid["bbox"],
            "corridor_bbox": corridor_bbox,
            "n_nodes": grid["n_nodes"],
            "curr_n_nodes": grid.get("curr_n_nodes", grid["n_nodes"]),
            "curr_source": grid.get("curr_source", "Open-Meteo Marine"),
            "n_hours": grid["n_hours"],
            "has_currents": grid["has_currents"],
            "warning": " ".join(status_notes),
        },
        "seed_points": [(s["lat"], s["lon"]) for s in norm_seeds],
        "seed_points_detailed": norm_seeds,
        "backward": back_res,
        "forward": fwd_res,
        "estimated_origin": estimated_origin,
        "alert_coast_geojson": alert_coast_gj,
        "alert_coast_km": alert_coast_km,
    }


def regional_to_geojson_bytes(
    reg_result: Dict[str, Any],
    observations_df: Optional[pd.DataFrame] = None,
    ais_match: Optional[Dict[str, Any]] = None,
    top_ais: int = 5,
    s1_passes: Optional[List[Dict[str, Any]]] = None,
) -> bytes:
    """Exporta corredores, envelope de origem, costa em alerta, observações, trilhas AIS e footprints Sentinel-1."""
    features: List[Dict[str, Any]] = []

    if reg_result.get("backward") and reg_result["backward"].get("corridor_geojson"):
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "camada": "1ª Modelagem Regressiva (Corredor)",
                    "inicio_utc": reg_result["backward"]["start_dt_utc"].isoformat(),
                    "fim_utc": reg_result["backward"]["end_dt_utc"].isoformat(),
                    "janela_encalhe_h": reg_result.get("beaching_window_h", 0),
                },
                "geometry": reg_result["backward"]["corridor_geojson"],
            }
        )
    if reg_result.get("backward") and reg_result["backward"].get("end_envelope_geojson"):
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "camada": "Envelope Provável de Origem",
                    "dt_utc": reg_result["backward"]["end_dt_utc"].isoformat(),
                    "metodo": reg_result["backward"].get("origin_method", ""),
                },
                "geometry": reg_result["backward"]["end_envelope_geojson"],
            }
        )
    if reg_result.get("estimated_origin"):
        eo = reg_result["estimated_origin"]
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "camada": "Centroide de Origem Estimada",
                    "dt_utc": eo["dt_label"],
                    "metodo": eo.get("method", ""),
                    "lat": eo["lat"],
                    "lon": eo["lon"],
                },
                "geometry": {"type": "Point", "coordinates": [eo["lon"], eo["lat"]]},
            }
        )
    if reg_result.get("forward") and reg_result["forward"].get("corridor_geojson"):
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "camada": "2ª Modelagem Progressiva (Corredor)",
                    "inicio_utc": reg_result["forward"]["start_dt_utc"].isoformat(),
                    "fim_utc": reg_result["forward"]["end_dt_utc"].isoformat(),
                },
                "geometry": reg_result["forward"]["corridor_geojson"],
            }
        )
    if reg_result.get("alert_coast_geojson"):
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "camada": "Linha de Costa em Alerta",
                    "extensao_km": reg_result["alert_coast_km"],
                },
                "geometry": reg_result["alert_coast_geojson"],
            }
        )

    for obs in _clean_observations(observations_df):
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "camada": obs["tipo"],
                    "local": obs["local"],
                    "data_hora": obs["data_hora"],
                    "observacao": obs["observacao"],
                },
                "geometry": {"type": "Point", "coordinates": [obs["lon"], obs["lat"]]},
            }
        )

    if ais_match and ais_match.get("summary_df") is not None and not ais_match["summary_df"].empty:
        tracks = ais_match.get("suspect_tracks", {})
        for _, row in ais_match["summary_df"].head(top_ais).iterrows():
            info = tracks.get(row["vessel_key"])
            if not info:
                continue
            if len(info["track_coords"]) >= 2:
                features.append(
                    {
                        "type": "Feature",
                        "properties": {
                            "camada": "Trilha AIS Suspeita",
                            "embarcacao": info["vessel_name"],
                            "mmsi": info["mmsi"],
                            "dist_min_nuvem_km": info["dist_min_km"],
                            "encontro_utc": info["cpa_dt_utc"],
                        },
                        "geometry": {"type": "LineString", "coordinates": [[p[1], p[0]] for p in info["track_coords"]]},
                    }
                )
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "camada": "CPA Navio Suspeito (AIS)",
                        "embarcacao": info["vessel_name"],
                        "mmsi": info["mmsi"],
                        "dist_min_nuvem_km": info["dist_min_km"],
                        "encontro_utc": info["cpa_dt_utc"],
                    },
                    "geometry": {"type": "Point", "coordinates": [info["cpa_lon"], info["cpa_lat"]]},
                }
            )

    for sp in (s1_passes or [])[:10]:
        if sp.get("footprint_geojson"):
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "camada": "Passagem Sentinel-1 (IW_GRD)",
                        "satelite": sp["satelite"],
                        "dt_utc": sp["dt_label"],
                        "polarizacao": sp["polarizacao"],
                        "nome_cena": sp["nome"],
                        "browser_url": sp["browser_url"],
                    },
                    "geometry": sp["footprint_geojson"],
                }
            )

    return json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False, indent=2).encode("utf-8")


def render_situational_map_png(
    reg_result: Dict[str, Any],
    title: str,
    basemap: str = "Satélite (Esri)",
    land_geojson: Optional[Dict[str, Any]] = None,
    observations_df: Optional[pd.DataFrame] = None,
    ais_match: Optional[Dict[str, Any]] = None,
    top_ais: int = 5,
    dpi: int = 180,
) -> Tuple[bytes, str]:
    obs_rows = _clean_observations(observations_df)
    mxs: List[float] = []
    mys: List[float] = []

    for la, lo in reg_result.get("seed_points", []):
        mys.append(_lat_to_my(la))
        mxs.append(_lon_to_mx(lo))
    for leg_key in ("backward", "forward"):
        leg = reg_result.get(leg_key)
        if leg:
            for la, lo in leg.get("centroid_track", []):
                mys.append(_lat_to_my(la))
                mxs.append(_lon_to_mx(lo))
            if len(leg.get("all_lons", [])) > 0:
                mxs.extend([_lon_to_mx(float(np.min(leg["all_lons"]))), _lon_to_mx(float(np.max(leg["all_lons"])))])
                mys.extend([_lat_to_my(float(np.min(leg["all_lats"]))), _lat_to_my(float(np.max(leg["all_lats"])))])
    for obs in obs_rows:
        mys.append(_lat_to_my(obs["lat"]))
        mxs.append(_lon_to_mx(obs["lon"]))

    bounds = _fit_bounds_to_aspect(min(mxs), max(mxs), min(mys), max(mys), aspect=2.0, min_ground_w_m=30000.0, pad_frac=0.18)

    fig = plt.figure(figsize=(11.0, 5.5), dpi=dpi)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_facecolor("#12344E")

    bm = _get_basemap_image(bounds, basemap, target_tiles_x=5.5)
    has_bm = bm is not None
    if has_bm:
        img_arr, extent = bm
        ax.imshow(img_arr, extent=extent, origin="upper", zorder=1, interpolation="bilinear")

    if land_geojson:
        _plot_geojson_fc(
            ax,
            land_geojson,
            facecolor="#D6D3C4" if not has_bm else "none",
            edgecolor="#94A3B8" if has_bm else "#475569",
            linewidth=0.6,
            alpha=0.95 if not has_bm else 0.55,
            zorder=2,
        )

    handles = []

    back = reg_result.get("backward")
    if back and back.get("corridor_geojson"):
        _plot_shapely_geom(ax, shape(back["corridor_geojson"]), facecolor="#65FF00", edgecolor="#166534", linewidth=0.9, alpha=0.72, zorder=5)
        handles.append(Patch(facecolor="#65FF00", edgecolor="#166534", alpha=0.75, label="1ª Modelagem Regressiva"))

    fwd = reg_result.get("forward")
    if fwd and fwd.get("corridor_geojson"):
        _plot_shapely_geom(ax, shape(fwd["corridor_geojson"]), facecolor="#00F0D5", edgecolor="#0F766E", linewidth=0.9, alpha=0.68, zorder=6)
        handles.append(Patch(facecolor="#00F0D5", edgecolor="#0F766E", alpha=0.72, label="2ª Modelagem Progressiva"))

    if reg_result.get("alert_coast_geojson"):
        ag = shape(reg_result["alert_coast_geojson"])
        _plot_shapely_geom(ax, ag, edgecolor="#111827", linewidth=4.8, alpha=0.95, zorder=8)
        _plot_shapely_geom(ax, ag, edgecolor="#FACC15", linewidth=2.6, alpha=1.0, zorder=9)
        handles.append(Line2D([0], [0], color="#FACC15", lw=3.0, label=f"Linha de Costa em Alerta ({reg_result['alert_coast_km']:.0f} km)"))

    if ais_match and ais_match.get("summary_df") is not None and not ais_match["summary_df"].empty:
        tracks = ais_match.get("suspect_tracks", {})
        plotted_ais = False
        for _, row in ais_match["summary_df"].head(top_ais).iterrows():
            info = tracks.get(row["vessel_key"])
            if not info:
                continue
            plotted_ais = True
            if len(info["track_coords"]) >= 2:
                tx = [_lon_to_mx(p[1]) for p in info["track_coords"]]
                ty = [_lat_to_my(p[0]) for p in info["track_coords"]]
                ax.plot(tx, ty, color="#E879F9", linewidth=1.7, linestyle="-", alpha=0.92, zorder=10)
            ax.scatter(
                [_lon_to_mx(info["cpa_lon"])], [_lat_to_my(info["cpa_lat"])],
                marker="^", s=75, color="#C026D3", edgecolors="white", linewidths=0.9, zorder=11,
            )
        if plotted_ais:
            handles.append(Line2D([0], [0], color="#E879F9", marker="^", markerfacecolor="#C026D3", markeredgecolor="white", lw=1.6, markersize=7, label="Trilhas AIS Suspeitas (CPA)"))

    eo = reg_result.get("estimated_origin")
    if eo:
        ax.scatter([_lon_to_mx(eo["lon"])], [_lat_to_my(eo["lat"])], marker="o", s=95, color="#16A34A", edgecolors="white", linewidths=1.5, zorder=12)
        handles.append(Line2D([0], [0], marker="o", color="w", label=f"Origem Estimada ({eo['dt_label']})", markerfacecolor="#16A34A", markeredgecolor="white", markersize=7))

    _plot_observations_mpl(ax, obs_rows, is_inset=False)
    if any("Sentinel" not in r["tipo"] and "SAR" not in r["tipo"] for r in obs_rows):
        handles.append(Line2D([0], [0], marker="d", color="w", label=OBS_TOUCH, markerfacecolor="#DC2626", markeredgecolor="#111827", markersize=7))
    if any("Sentinel" in r["tipo"] or "SAR" in r["tipo"] for r in obs_rows):
        handles.append(Line2D([0], [0], marker="*", color="w", label=OBS_SAR, markerfacecolor="#EF4444", markeredgecolor="#111827", markersize=9))

    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])

    scale_str, _ = _draw_scale_bar_and_north(ax, bounds)

    if handles:
        leg = ax.legend(
            handles=handles, title="Legenda", title_fontsize=8.2, loc="upper left",
            frameon=True, facecolor="white", edgecolor="#334155", framealpha=0.92, fontsize=7.2,
        )
        leg.set_zorder(15)

    ax.text(
        0.5, 0.985, title, transform=ax.transAxes,
        fontsize=9.5, fontweight="bold", color="white", ha="center", va="top",
        bbox=dict(boxstyle="square,pad=0.4", facecolor="#0F172A", edgecolor="none", alpha=0.86),
        zorder=16,
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    return buf.getvalue(), scale_str


def build_situational_pdf_bytes(
    reg_result: Dict[str, Any],
    title: str,
    basemap: str = "Satélite (Esri)",
    land_geojson: Optional[Dict[str, Any]] = None,
    observations_df: Optional[pd.DataFrame] = None,
    ais_match: Optional[Dict[str, Any]] = None,
    top_ais: int = 5,
) -> bytes:
    png_bytes, scale_str = render_situational_map_png(
        reg_result, title=title, basemap=basemap,
        land_geojson=land_geojson, observations_df=observations_df,
        ais_match=ais_match, top_ais=top_ais, dpi=180,
    )
    pdf, font_family, is_utf8 = _init_pdf()
    t = lambda s: _txt(s, is_utf8)
    pdf.add_page()

    ginfo = reg_result["grid_info"]
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 297, 18, style="F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font(font_family, "B", 12.5)
    pdf.set_xy(10, 3.0)
    pdf.cell(205, 6, t(title[:76]))

    pdf.set_font(font_family, "", 8.0)
    pdf.set_text_color(203, 213, 225)
    pdf.set_xy(10, 9.8)
    pdf.cell(
        205, 5,
        t(
            f"SimDeriva 2D  |  Correntes: {ginfo.get('curr_source', 'Open-Meteo')}  |  "
            f"Vento: {reg_result.get('wind_drift_pct', 0.5):.1f}%  |  Janela encalhe: {reg_result.get('beaching_window_h', 0):.0f}h"
        ),
    )

    pdf.set_fill_color(2, 132, 199)
    pdf.rect(218, 2.8, 69, 12.4, style="F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font(font_family, "B", 9.0)
    pdf.set_xy(218, 4.0)
    pdf.cell(69, 5, t(reg_result["ref_dt_utc"].strftime("%d/%m/%Y %H:%M UTC")), align="C")
    pdf.set_font(font_family, "", 7.2)
    pdf.set_xy(218, 9.5)
    pdf.cell(69, 4.5, t(f"Escala aprox.: {scale_str}"), align="C")

    map_x, map_y, map_w, map_h = 13.5, 21.0, 270.0, 135.0
    pdf.image(io.BytesIO(png_bytes), x=map_x, y=map_y, w=map_w, h=map_h)
    pdf.set_draw_color(100, 116, 139)
    pdf.rect(map_x, map_y, map_w, map_h, style="D")

    cards_y = 159.0
    eo = reg_result.get("estimated_origin")
    n_beached = len(reg_result["forward"]["beached_records"]) if reg_result.get("forward") else 0
    n_ais = ais_match.get("n_suspects", 0) if ais_match else 0

    cards = [
        (
            "ORIGEM ESTIMADA (REGRESSIVA)",
            f"{eo['lat']:.5f}, {eo['lon']:.5f}" if eo else "Não executada",
            eo["dt_label"] if eo else "Modo somente progressivo",
        ),
        (
            "LINHA DE COSTA EM ALERTA",
            f"{reg_result['alert_coast_km']:.1f} km",
            f"Toques projetados: {n_beached} partículas",
        ),
        (
            "FONTE DE CORRENTES",
            str(ginfo.get("curr_source", "Open-Meteo"))[:28],
            f"Grade vento: {ginfo['n_nodes']} nós | {ginfo['n_hours']}h",
        ),
        (
            "CRUZAMENTO AIS (OFFLINE)",
            f"{n_ais} embarcação(ões)" if ais_match else "Não executado",
            "Navios dentro do raio espaço-temporal" if ais_match else "Carregue CSV/GeoJSON na aba AIS",
        ),
    ]
    gap = 3.0
    card_w = (277.0 - gap * 3) / 4.0
    for i, (lbl, val, sub) in enumerate(cards):
        cx = 10.0 + i * (card_w + gap)
        pdf.set_fill_color(248, 250, 252)
        pdf.set_draw_color(203, 213, 225)
        pdf.rect(cx, cards_y, card_w, 18.0, style="DF")
        pdf.set_text_color(100, 116, 139)
        pdf.set_font(font_family, "B", 6.8)
        pdf.set_xy(cx + 2.5, cards_y + 2.0)
        pdf.cell(card_w - 5, 3.5, t(lbl))
        pdf.set_text_color(15, 23, 42)
        pdf.set_font(font_family, "B", 9.0)
        pdf.set_xy(cx + 2.5, cards_y + 6.2)
        pdf.cell(card_w - 5, 5.0, t(val))
        pdf.set_text_color(71, 85, 105)
        pdf.set_font(font_family, "", 6.7)
        pdf.set_xy(cx + 2.5, cards_y + 12.2)
        pdf.cell(card_w - 5, 3.5, t(sub))

    pdf.set_fill_color(255, 251, 235)
    pdf.set_draw_color(252, 211, 77)
    pdf.rect(10.0, 180.0, 277.0, 18.0, style="DF")
    pdf.set_font(font_family, "B", 7.4)
    pdf.set_text_color(146, 64, 14)
    pdf.set_xy(12.5, 181.8)
    if ais_match and ais_match.get("summary_df") is not None and not ais_match["summary_df"].empty:
        pdf.cell(272, 4.0, t("EMBARCAÇÕES PRIORITÁRIAS NO CRUZAMENTO AIS OFFLINE:"))
        top_items = []
        for _, r in ais_match["summary_df"].head(4).iterrows():
            top_items.append(
                f"{r['Embarcação']} (MMSI {r['MMSI']}) — {r['Dist. Mín. Nuvem (km)']:.1f} km em {r['Encontro (UTC)']} UTC"
            )
        note = "  •  ".join(top_items)
    else:
        pdf.cell(272, 4.0, t("MÉTODO DE ORIGEM E NOTA OPERACIONAL:"))
        m_txt = f"Origem: {eo['method']}. " if eo and eo.get("method") else ""
        note = (
            f"{m_txt}Modelagem lagrangiana 2D expedita para apoio imediato ao planejamento de campo, sobrevoos e alerta "
            "preventivo de praias. Para cruzamento oficial AIS/SISTRAM/LRIT, encaminhe o GeoJSON à Autoridade Marítima e CENSIPAM."
        )
    pdf.set_font(font_family, "", 7.1)
    pdf.set_text_color(30, 41, 59)
    pdf.set_xy(12.5, 186.2)
    pdf.multi_cell(272, 3.8, t(note[:420]))

    return bytes(pdf.output())
