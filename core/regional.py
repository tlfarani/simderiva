import io
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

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
KMH_TO_MS = 1.0 / 3.6
HEADERS = {"User-Agent": "SimDeriva-IBAMA/1.0 (https://github.com/tlfarani/simderiva)"}

WEATHER_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
MARINE_API_URL = "https://marine-api.open-meteo.com/v1/marine"

CURR_SRC_OPENMETEO = "Open-Meteo Marine (Padrão, gratuito)"
CURR_SRC_CMEMS = "Copernicus Marine — CMEMS (~9 km, conta gratuita)"


@dataclass
class RegionalConfig:
    mode: str = "Encadeado (Regressivo → Progressivo)"
    ref_dt_utc: datetime = datetime(2026, 12, 17, 15, 0)
    backward_days: int = 10
    forward_days: int = 5
    n_particles: int = 600
    wind_drift_factor: float = 0.03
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


def build_grid_bbox(seed_points: List[Tuple[float, float]], pad_deg: float = 2.5) -> Tuple[float, float, float, float]:
    lats = [p[0] for p in seed_points]
    lons = [p[1] for p in seed_points]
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


def build_copernicus_browser_url(lat: float, lon: float, center_dt_utc: datetime, window_days: int = 2) -> str:
    """Gera link direto do Copernicus Data Space Browser centrado na origem estimada para busca de Sentinel-1 SAR."""
    t_from = (center_dt_utc - timedelta(days=window_days)).strftime("%Y-%m-%dT00:00:00.000Z")
    t_to = (center_dt_utc + timedelta(days=window_days)).strftime("%Y-%m-%dT23:59:59.999Z")
    return (
        f"https://browser.dataspace.copernicus.eu/?zoom=9&lat={lat:.5f}&lng={lon:.5f}"
        f"&fromTime={t_from}&toTime={t_to}&datasetId=S1_AWS_IW_VVVH"
    )


def fetch_open_meteo_2d_grid(
    bbox: Tuple[float, float, float, float],
    start_dt_utc: datetime,
    end_dt_utc: datetime,
    grid_size: int = 5,
    wind_deflection_deg: float = 15.0,
    fetch_marine_currents: bool = True,
) -> Tuple[Dict[str, Any], str]:
    """
    Baixa em lote a grade 2D espaço-temporal de vento (10 m) e ondas/correntes na Open-Meteo.
    Mantém eixos de vento e corrente desacoplados para permitir substituição por CMEMS (~9 km) sem perda de resolução.
    """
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
    """Interpolação trilinear (tempo + bilinear lat/lon) vetorizada em NumPy puro."""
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
    """Interpola vento/onda (eixo Open-Meteo) e correntes (eixo Open-Meteo ou CMEMS nativo) em cur_dt_utc."""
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


def _run_lagrangian_leg(
    seed_points: List[Tuple[float, float]],
    grid: Dict[str, Any],
    start_dt_utc: datetime,
    duration_hours: int,
    direction: int,
    cfg: RegionalConfig,
    land_mask=None,
    land_geom=None,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    rng = rng or np.random.default_rng(cfg.seed)
    n_seeds = len(seed_points)
    per_seed = max(20, int(round(cfg.n_particles / max(1, n_seeds))))

    p_lat_list, p_lon_list = [], []
    for s_lat, s_lon in seed_points:
        w_lat, w_lon = _nudge_off_land(s_lat, s_lon, land_mask, land_geom)
        cos_lat = max(math.cos(math.radians(w_lat)), 0.15)
        jx = rng.normal(0.0, 450.0, per_seed)
        jy = rng.normal(0.0, 450.0, per_seed)
        p_lon_list.append(w_lon + jx / (METERS_PER_DEG_LAT * cos_lat))
        p_lat_list.append(w_lat + jy / METERS_PER_DEG_LAT)

    p_lat = np.concatenate(p_lat_list)
    p_lon = np.concatenate(p_lon_list)
    p_status = np.zeros(len(p_lat), dtype=int)

    dt_h = float(cfg.dt_hours)
    dt_s = dt_h * 3600.0
    n_steps = max(1, int(round(duration_hours / dt_h)))

    corridor_lons: List[np.ndarray] = [p_lon.copy()]
    corridor_lats: List[np.ndarray] = [p_lat.copy()]
    centroid_track: List[List[float]] = [[float(np.mean(p_lat)), float(np.mean(p_lon))]]
    daily_frames: List[Dict[str, Any]] = []
    beached_records: List[Dict[str, Any]] = []

    cloud_stride = max(1, int(round(3.0 / dt_h)))
    cloud_history: List[Dict[str, Any]] = [
        {
            "dt_utc": start_dt_utc,
            "lats": p_lat.astype(np.float32).copy(),
            "lons": p_lon.astype(np.float32).copy(),
            "centroid": (float(np.mean(p_lat)), float(np.mean(p_lon))),
        }
    ]

    sample_stride = max(1, int(round(6.0 / dt_h)))

    for step in range(1, n_steps + 1):
        cur_dt_mid = start_dt_utc + timedelta(hours=direction * (step - 0.5) * dt_h)
        cur_dt_step = start_dt_utc + timedelta(hours=direction * step * dt_h)
        active = p_status == 0
        n_act = int(np.sum(active))
        if n_act == 0:
            break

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

        if step % cloud_stride == 0 or step == n_steps:
            alive = p_status == 0
            if np.any(alive):
                cloud_history.append(
                    {
                        "dt_utc": cur_dt_step,
                        "lats": p_lat[alive].astype(np.float32).copy(),
                        "lons": p_lon[alive].astype(np.float32).copy(),
                        "centroid": (float(np.mean(p_lat[alive])), float(np.mean(p_lon[alive]))),
                    }
                )

        if step % sample_stride == 0 or step == n_steps:
            alive = p_status == 0
            if np.any(alive):
                corridor_lons.append(p_lon[alive].copy())
                corridor_lats.append(p_lat[alive].copy())
                centroid_track.append([float(np.mean(p_lat[alive])), float(np.mean(p_lon[alive]))])

        if step % int(round(24.0 / dt_h)) == 0 or step == n_steps:
            alive = p_status == 0
            beached_n = int(np.sum(p_status == 1))
            daily_frames.append(
                {
                    "passo_h": round(direction * step * dt_h, 1),
                    "dt_utc": cur_dt_step.strftime("%d/%m/%Y %H:%M UTC"),
                    "lat_centro": round(float(np.mean(p_lat[alive])) if np.any(alive) else float(np.mean(p_lat)), 5),
                    "lon_centro": round(float(np.mean(p_lon[alive])) if np.any(alive) else float(np.mean(p_lon)), 5),
                    "pct_no_mar": round(100.0 * float(np.sum(alive)) / len(p_status), 1),
                    "pct_encalhado": round(100.0 * beached_n / len(p_status), 1),
                }
            )

    all_lons = np.concatenate(corridor_lons)
    all_lats = np.concatenate(corridor_lats)
    corridor_gj = _build_corridor_geojson(all_lons, all_lats, buffer_km=5.5, land_geom=land_geom)

    end_dt = start_dt_utc + timedelta(hours=direction * n_steps * dt_h)
    final_mask = (p_status == 0) if np.any(p_status == 0) else np.ones(len(p_lat), dtype=bool)
    end_lat = round(float(np.mean(p_lat[final_mask])), 6)
    end_lon = round(float(np.mean(p_lon[final_mask])), 6)
    end_envelope = _build_corridor_geojson(p_lon[final_mask], p_lat[final_mask], buffer_km=6.5, land_geom=land_geom)

    return {
        "direction": direction,
        "start_dt_utc": start_dt_utc,
        "end_dt_utc": end_dt,
        "corridor_geojson": corridor_gj,
        "end_envelope_geojson": end_envelope,
        "end_centroid": (end_lat, end_lon),
        "centroid_track": [[round(p[0], 5), round(p[1], 5)] for p in centroid_track],
        "cloud_history": cloud_history,
        "all_lons": all_lons,
        "all_lats": all_lats,
        "beached_records": beached_records,
        "daily_df": pd.DataFrame(daily_frames),
    }


def run_regional_analysis(
    cfg: RegionalConfig,
    seed_points: List[Tuple[float, float]],
    land_geojson: Optional[Dict[str, Any]] = None,
    extra_forward_points: Optional[List[Tuple[float, float]]] = None,
    preloaded_grid: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Orquestra a modelagem regional multi-dias em grade 2D com correntes Open-Meteo ou Copernicus Marine (CMEMS)."""
    if not seed_points:
        raise ValueError("Informe ao menos um ponto de referência (origem ou toque confirmado).")

    land_mask, land_geom = _prepare_land(land_geojson)

    do_back = "Regressivo" in cfg.mode
    do_fwd = "Progressivo" in cfg.mode

    start_dt = cfg.ref_dt_utc - timedelta(days=cfg.backward_days if do_back else 0)
    end_dt = cfg.ref_dt_utc + timedelta(days=cfg.forward_days if do_fwd else 0)

    all_ref_pts = list(seed_points) + (extra_forward_points or [])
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
                start_dt_utc=start_dt,
                end_dt_utc=end_dt,
                username=cfg.cmems_username or "",
                password=cfg.cmems_password or "",
            )
            if cmems_msg:
                status_notes.append(cmems_msg)

        grid, met_msg = fetch_open_meteo_2d_grid(
            bbox=bbox,
            start_dt_utc=start_dt,
            end_dt_utc=end_dt,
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
            seed_points=seed_points,
            grid=grid,
            start_dt_utc=cfg.ref_dt_utc,
            duration_hours=cfg.backward_days * 24,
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
            "copernicus_browser_url": build_copernicus_browser_url(
                back_res["end_centroid"][0], back_res["end_centroid"][1], back_res["end_dt_utc"]
            ),
        }

    if do_fwd:
        if do_back and estimated_origin is not None:
            fwd_seeds = [(estimated_origin["lat"], estimated_origin["lon"])]
            if extra_forward_points:
                fwd_seeds.extend(extra_forward_points)
            fwd_start = estimated_origin["dt_utc"]
            fwd_duration_h = (cfg.backward_days + cfg.forward_days) * 24
        else:
            fwd_seeds = list(seed_points) + (extra_forward_points or [])
            fwd_start = cfg.ref_dt_utc
            fwd_duration_h = cfg.forward_days * 24

        fwd_res = _run_lagrangian_leg(
            seed_points=fwd_seeds,
            grid=grid,
            start_dt_utc=fwd_start,
            duration_hours=fwd_duration_h,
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

    return {
        "mode": cfg.mode,
        "ref_dt_utc": cfg.ref_dt_utc,
        "grid_info": {
            "bbox": grid["bbox"],
            "n_nodes": grid["n_nodes"],
            "curr_n_nodes": grid.get("curr_n_nodes", grid["n_nodes"]),
            "curr_source": grid.get("curr_source", "Open-Meteo Marine"),
            "n_hours": grid["n_hours"],
            "has_currents": grid["has_currents"],
            "warning": " ".join(status_notes),
        },
        "seed_points": seed_points,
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
) -> bytes:
    """Exporta corredores, envelope de origem, costa em alerta, observações e trilhas AIS suspeitas em GeoJSON."""
    features: List[Dict[str, Any]] = []

    if reg_result.get("backward") and reg_result["backward"].get("corridor_geojson"):
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "camada": "1ª Modelagem Regressiva (Corredor)",
                    "inicio_utc": reg_result["backward"]["start_dt_utc"].isoformat(),
                    "fim_utc": reg_result["backward"]["end_dt_utc"].isoformat(),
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
    """Gera Mapa Situacional em alta definição no padrão IBAMA (com trilhas AIS suspeitas se disponíveis)."""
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
    """Monta Mapa Situacional executivo em PDF (A4 Paisagem) incluindo fonte de correntes e top suspeitos AIS."""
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
    pdf.cell(205, 5, t(f"SimDeriva — Triagem Regional 2D  |  Correntes: {ginfo.get('curr_source', 'Open-Meteo')}"))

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
        pdf.cell(272, 4.0, t("NOTA OPERACIONAL — TRIAGEM RÁPIDA PARA OS NUPAEMS:"))
        note = (
            "Modelagem lagrangiana 2D expedita para apoio imediato ao planejamento de campo, sobrevoos e alerta preventivo de praias. "
            "Para cruzamento oficial de tráfego marítimo (AIS/SISTRAM/LRIT), encaminhe o Envelope de Origem Estimada (GeoJSON) "
            "à Autoridade Marítima (CISMAR/Capitania) e ao CENSIPAM."
        )
    pdf.set_font(font_family, "", 7.1)
    pdf.set_text_color(30, 41, 59)
    pdf.set_xy(12.5, 186.2)
    pdf.multi_cell(272, 3.8, t(note[:420]))

    return bytes(pdf.output())
