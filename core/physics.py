import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from shapely import concave_hull
from shapely.geometry import MultiPoint, Point, mapping, shape
from shapely.ops import unary_union
from shapely.prepared import prep

from core.metocean import lookup_forcing
from core.oils import OilSpec

METERS_PER_DEG_LAT = 111320.0
KNOTS_TO_MS = 0.514444


@dataclass
class SimulationConfig:
    lat: float
    lon: float
    oil: OilSpec
    discharge_mode: str         # "Contínuo" ou "Instantâneo (Único)"
    volume_m3: float            # Volume total (se único)
    leak_rate_m3_h: float       # Vazão m3/h (se contínuo)
    discharge_duration_h: float # Duração do vazamento (se contínuo)
    sim_hours: int
    n_particles: int = 800
    wind_drift_factor: float = 0.03
    wind_deflection_deg: float = 15.0  # Deflexão à esquerda no Hemisfério Sul
    diffusivity_m2_s: float = 6.0
    seed: int = 42


def load_land_mask(geojson_obj: Optional[Dict[str, Any]]):
    """Carrega polígonos de terra de um GeoJSON e prepara estrutura espacial rápida."""
    if not geojson_obj:
        return None
    geoms = []
    if geojson_obj.get("type") == "FeatureCollection":
        for feat in geojson_obj.get("features", []):
            if feat.get("geometry"):
                geoms.append(shape(feat["geometry"]))
    elif geojson_obj.get("type") == "Feature" and geojson_obj.get("geometry"):
        geoms.append(shape(geojson_obj["geometry"]))
    elif "coordinates" in geojson_obj:
        geoms.append(shape(geojson_obj))

    if not geoms:
        return None
    merged = unary_union(geoms)
    return prep(merged)


def load_sensitive_areas(geojson_obj: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Carrega áreas sensíveis (ex.: Cartas SAO / ISL 10) de um GeoJSON."""
    if not geojson_obj:
        return []
    features = (
        geojson_obj.get("features", [])
        if geojson_obj.get("type") == "FeatureCollection"
        else [geojson_obj]
    )
    areas = []
    for idx, feat in enumerate(features, start=1):
        geom_raw = feat.get("geometry")
        if not geom_raw:
            continue
        props = feat.get("properties") or {}
        name = (
            props.get("nome")
            or props.get("name")
            or props.get("Name")
            or props.get("LOCAL")
            or props.get("ISL")
            or f"Área Sensível {idx}"
        )
        geom = shape(geom_raw)
        areas.append(
            {
                "name": str(name),
                "isl": props.get("ISL") or props.get("isl") or "-",
                "prepared": prep(geom),
                "geojson": geom_raw,
            }
        )
    return areas


def _meters_to_deg(dx_m: np.ndarray, dy_m: np.ndarray, lat_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    cos_lat = np.clip(np.cos(np.radians(lat_deg)), 0.1, 1.0)
    dlat = dy_m / METERS_PER_DEG_LAT
    dlon = dx_m / (METERS_PER_DEG_LAT * cos_lat)
    return dlon, dlat


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _build_slick_polygon(
    lons: np.ndarray,
    lats: np.ndarray,
    oil_vol_m3: float,
    spread_factor: float,
) -> Tuple[Optional[Dict[str, Any]], float]:
    """
    Constrói a envoltória geométrica (Concave Hull) das partículas flutuantes
    em coordenadas métricas locais e retorna (GeoJSON, área em km²).
    """
    if len(lons) == 0 or oil_vol_m3 <= 0.01:
        return None, 0.0

    lat0 = float(np.mean(lats))
    lon0 = float(np.mean(lons))
    cos_lat = max(math.cos(math.radians(lat0)), 0.1)

    xs = (lons - lon0) * METERS_PER_DEG_LAT * cos_lat
    ys = (lats - lat0) * METERS_PER_DEG_LAT

    pts = MultiPoint(np.column_stack([xs, ys]))
    buffer_m = max(35.0, min(220.0, math.sqrt(max(oil_vol_m3, 1.0)) * spread_factor * 14.0))

    if len(lons) >= 4:
        try:
            hull = concave_hull(pts, ratio=0.38)
        except Exception:
            hull = pts.convex_hull
    else:
        hull = pts.convex_hull

    poly_m = hull.buffer(buffer_m)
    area_km2 = poly_m.area / 1e6

    def _to_lonlat_ring(coords):
        return [
            [
                round(lon0 + x / (METERS_PER_DEG_LAT * cos_lat), 6),
                round(lat0 + y / METERS_PER_DEG_LAT, 6),
            ]
            for x, y in coords
        ]

    if poly_m.geom_type == "Polygon":
        exterior = _to_lonlat_ring(poly_m.exterior.coords)
        geojson = {"type": "Polygon", "coordinates": [exterior]}
    elif poly_m.geom_type == "MultiPolygon":
        polys = [[_to_lonlat_ring(p.exterior.coords)] for p in poly_m.geoms]
        geojson = {"type": "MultiPolygon", "coordinates": polys}
    else:
        geojson = mapping(poly_m)

    return geojson, round(area_km2, 4)


def run_simulation(
    cfg: SimulationConfig,
    profile_df: pd.DataFrame,
    land_geojson: Optional[Dict[str, Any]] = None,
    sensitive_geojson: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Executa a simulação lagrangiana determinística hora a hora."""
    rng = np.random.default_rng(cfg.seed)
    land_mask = load_land_mask(land_geojson)
    sensitive_areas = load_sensitive_areas(sensitive_geojson)

    dt_h = 0.25  # Sub-passo de 15 minutos
    dt_s = dt_h * 3600.0
    total_steps = int(cfg.sim_hours / dt_h)

    # Vetores dinâmicos de partículas
    p_lon = np.empty(0, dtype=float)
    p_lat = np.empty(0, dtype=float)
    p_age_h = np.empty(0, dtype=float)
    p_vol0 = np.empty(0, dtype=float)     # Volume inicial de óleo puro na partícula (m3)
    p_vol_rem = np.empty(0, dtype=float)  # Volume remanescente de óleo puro (m3)
    p_emuls_f = np.empty(0, dtype=float)  # Fração de água na emulsão (0 a max_water)
    p_status = np.empty(0, dtype=int)     # 0=flutuando, 1=encalhada, 2=recolhida

    # Parâmetros de liberação
    is_continuous = cfg.discharge_mode == "Contínuo"
    if is_continuous:
        release_steps = max(1, int(math.ceil(min(cfg.discharge_duration_h, cfg.sim_hours) / dt_h)))
        particles_per_step = max(2, int(round(cfg.n_particles / release_steps)))
    else:
        release_steps = 1
        particles_per_step = cfg.n_particles

    cum_leaked_m3 = 0.0
    cum_recovered_m3 = 0.0

    snapshots: Dict[int, Dict[str, Any]] = {}
    summary_rows: List[Dict[str, Any]] = []
    centroid_track: List[List[float]] = [[cfg.lat, cfg.lon]]
    eta_map: Dict[str, Optional[float]] = {a["name"]: None for a in sensitive_areas}

    for step in range(total_steps + 1):
        t_h = round(step * dt_h, 4)
        forcing = lookup_forcing(profile_df, t_h)

        # 1) Liberação de partículas
        if step == 0 and not is_continuous:
            vol_step = cfg.volume_m3
            cum_leaked_m3 += vol_step
            n_new = particles_per_step
        elif is_continuous and step < release_steps:
            gross_step = cfg.leak_rate_m3_h * dt_h
            rec_step = forcing["recolhimento_m3_h"] * dt_h
            cum_leaked_m3 += gross_step
            rec_at_source = min(gross_step, rec_step)
            cum_recovered_m3 += rec_at_source
            vol_step = max(0.0, gross_step - rec_at_source)
            n_new = particles_per_step if vol_step > 0 else 0

            # Se a capacidade de recolhimento superar a taxa do vazamento, remove parte do óleo flutuante
            excess_rec = max(0.0, rec_step - gross_step)
            if excess_rec > 0 and len(p_status) > 0:
                floating_idx = np.where(p_status == 0)[0]
                if len(floating_idx) > 0:
                    total_float = float(np.sum(p_vol_rem[floating_idx]))
                    if total_float > 0:
                        removed = min(excess_rec, total_float)
                        frac_keep = max(0.0, 1.0 - removed / total_float)
                        p_vol_rem[floating_idx] *= frac_keep
                        cum_recovered_m3 += removed
        else:
            vol_step = 0.0
            n_new = 0
            # Recolhimento após cessar vazamento
            rec_step = forcing["recolhimento_m3_h"] * dt_h
            if rec_step > 0 and len(p_status) > 0:
                floating_idx = np.where(p_status == 0)[0]
                if len(floating_idx) > 0:
                    total_float = float(np.sum(p_vol_rem[floating_idx]))
                    if total_float > 0:
                        removed = min(rec_step, total_float)
                        frac_keep = max(0.0, 1.0 - removed / total_float)
                        p_vol_rem[floating_idx] *= frac_keep
                        cum_recovered_m3 += removed

        if n_new > 0 and vol_step > 0:
            jitter_x = rng.normal(0.0, 18.0, n_new)
            jitter_y = rng.normal(0.0, 18.0, n_new)
            dlon0, dlat0 = _meters_to_deg(jitter_x, jitter_y, np.full(n_new, cfg.lat))

            p_lon = np.concatenate([p_lon, cfg.lon + dlon0])
            p_lat = np.concatenate([p_lat, cfg.lat + dlat0])
            p_age_h = np.concatenate([p_age_h, np.zeros(n_new)])
            vp = np.full(n_new, vol_step / n_new)
            p_vol0 = np.concatenate([p_vol0, vp])
            p_vol_rem = np.concatenate([p_vol_rem, vp.copy()])
            p_emuls_f = np.concatenate([p_emuls_f, np.zeros(n_new)])
            p_status = np.concatenate([p_status, np.zeros(n_new, dtype=int)])

        # 2) Avanço físico (para step > 0)
        if step > 0 and len(p_status) > 0:
            floating = p_status == 0
            n_f = int(np.sum(floating))
            if n_f > 0:
                # Vetor de vento (de onde sopra -> para onde empurra, com deflexão Coriolis/Ekman)
                wind_ms = forcing["vento_nos"] * KNOTS_TO_MS
                wind_to_rad = math.radians(
                    (forcing["vento_dir_origem"] + 180.0 - cfg.wind_deflection_deg) % 360.0
                )
                u_wind = cfg.wind_drift_factor * wind_ms * math.sin(wind_to_rad)
                v_wind = cfg.wind_drift_factor * wind_ms * math.cos(wind_to_rad)

                # Vetor de corrente (já na convenção oceanográfica: para onde flui)
                curr_ms = forcing["corrente_nos"] * KNOTS_TO_MS
                curr_to_rad = math.radians(forcing["corrente_dir_destino"] % 360.0)
                u_curr = curr_ms * math.sin(curr_to_rad)
                v_curr = curr_ms * math.cos(curr_to_rad)

                # Difusão turbulenta (Random Walk) amplificada por onda e espalhamento
                wave_boost = 1.0 + 0.35 * max(0.0, forcing["onda_m"])
                sigma_m = math.sqrt(2.0 * cfg.diffusivity_m2_s * wave_boost * cfg.oil.spread_factor * dt_s)

                dx_m = (u_curr + u_wind) * dt_s + rng.normal(0.0, sigma_m, n_f)
                dy_m = (v_curr + v_wind) * dt_s + rng.normal(0.0, sigma_m, n_f)

                dlon, dlat = _meters_to_deg(dx_m, dy_m, p_lat[floating])
                cand_lon = p_lon[floating] + dlon
                cand_lat = p_lat[floating] + dlat

                # Checagem de encalhe na linha de costa (se GeoJSON fornecido)
                new_status = np.zeros(n_f, dtype=int)
                if land_mask is not None:
                    for i in range(n_f):
                        if land_mask.contains(Point(cand_lon[i], cand_lat[i])):
                            new_status[i] = 1
                            # Mantém a partícula encostada na borda da água
                            cand_lon[i] = p_lon[floating][i]
                            cand_lat[i] = p_lat[floating][i]

                p_lon[floating] = cand_lon
                p_lat[floating] = cand_lat
                p_status[floating] = new_status

                # Intemperismo (evaporação e emulsificação) nas partículas ainda flutuando
                still_float = p_status == 0
                if np.any(still_float):
                    p_age_h[still_float] += dt_h
                    wind_factor = 1.0 + 0.03 * forcing["vento_nos"]
                    # Fração evaporada acumulada pela idade
                    evap_frac = cfg.oil.evap_max_frac * (
                        1.0 - np.exp(-cfg.oil.evap_rate_h * wind_factor * p_age_h[still_float])
                    )
                    target_rem = p_vol0[still_float] * (1.0 - evap_frac)
                    p_vol_rem[still_float] = np.minimum(p_vol_rem[still_float], target_rem)

                    # Emulsificação acelerada por vento e onda
                    energy = max(0.2, (forcing["vento_nos"] / 15.0) * (1.0 + 0.5 * forcing["onda_m"]))
                    p_emuls_f[still_float] = cfg.oil.emuls_max_water * (
                        1.0 - np.exp(-cfg.oil.emuls_rate_h * energy * p_age_h[still_float])
                    )

        # 3) Checagem de toque em áreas sensíveis (ETA)
        if sensitive_areas and len(p_lon) > 0:
            active_mask = (p_status == 0) | (p_status == 1)
            act_lons = p_lon[active_mask]
            act_lats = p_lat[active_mask]
            for area in sensitive_areas:
                if eta_map[area["name"]] is not None:
                    continue
                prep_geom = area["prepared"]
                for i in range(len(act_lons)):
                    if prep_geom.contains(Point(act_lons[i], act_lats[i])):
                        eta_map[area["name"]] = round(t_h, 2)
                        break

        # 4) Registro de snapshot a cada hora cheia
        if step % 4 == 0:
            h_int = int(round(t_h))
            float_mask = p_status == 0
            beach_mask = p_status == 1

            vol_mar = float(np.sum(p_vol_rem[float_mask])) if np.any(float_mask) else 0.0
            vol_emuls = (
                float(np.sum(p_vol_rem[float_mask] / np.clip(1.0 - p_emuls_f[float_mask], 0.15, 1.0)))
                if np.any(float_mask)
                else 0.0
            )
            vol_encalhado = float(np.sum(p_vol_rem[beach_mask])) if np.any(beach_mask) else 0.0
            vol_evaporado = max(0.0, cum_leaked_m3 - cum_recovered_m3 - vol_mar - vol_encalhado)

            slick_geojson, area_km2 = _build_slick_polygon(
                p_lon[float_mask], p_lat[float_mask], vol_mar, cfg.oil.spread_factor
            )

            if np.any(float_mask):
                c_lat = float(np.mean(p_lat[float_mask]))
                c_lon = float(np.mean(p_lon[float_mask]))
                dist_km = _haversine_km(cfg.lat, cfg.lon, c_lat, c_lon)
                if h_int > 0:
                    centroid_track.append([c_lat, c_lon])
            else:
                c_lat, c_lon, dist_km = cfg.lat, cfg.lon, 0.0

            beached_pts = (
                [[round(float(la), 6), round(float(lo), 6)] for la, lo in zip(p_lat[beach_mask], p_lon[beach_mask])]
                if np.any(beach_mask)
                else []
            )
            sample_step = max(1, len(p_lon[float_mask]) // 250)
            float_pts = (
                [
                    [round(float(la), 6), round(float(lo), 6)]
                    for la, lo in zip(p_lat[float_mask][::sample_step], p_lon[float_mask][::sample_step])
                ]
                if np.any(float_mask)
                else []
            )

            snapshots[h_int] = {
                "hora": h_int,
                "slick_geojson": slick_geojson,
                "area_km2": area_km2,
                "area_ha": round(area_km2 * 100.0, 2),
                "centroid": [round(c_lat, 6), round(c_lon, 6)],
                "dist_km": round(dist_km, 2),
                "vol_vazado_m3": round(cum_leaked_m3, 2),
                "vol_mar_m3": round(vol_mar, 2),
                "vol_emulsionado_m3": round(vol_emuls, 2),
                "vol_encalhado_m3": round(vol_encalhado, 2),
                "vol_evaporado_m3": round(vol_evaporado, 2),
                "vol_recolhido_m3": round(cum_recovered_m3, 2),
                "vento_nos": forcing["vento_nos"],
                "vento_dir_origem": forcing["vento_dir_origem"],
                "corrente_nos": forcing["corrente_nos"],
                "corrente_dir_destino": forcing["corrente_dir_destino"],
                "float_points": float_pts,
                "beached_points": beached_pts[:300],
            }

            summary_rows.append(
                {
                    "Hora (T+h)": h_int,
                    "Vazado Acum. (m³)": round(cum_leaked_m3, 1),
                    "No Mar (m³)": round(vol_mar, 1),
                    "Emulsionado Total (m³)": round(vol_emuls, 1),
                    "Encalhado (m³)": round(vol_encalhado, 1),
                    "Evaporado (m³)": round(vol_evaporado, 1),
                    "Recolhido (m³)": round(cum_recovered_m3, 1),
                    "Área (km²)": round(area_km2, 3),
                    "Área (ha)": round(area_km2 * 100.0, 1),
                    "Distância (km)": round(dist_km, 2),
                }
            )

    etas = [
        {
            "Área Sensível": a["name"],
            "ISL": a["isl"],
            "ETA (T+h)": eta_map[a["name"]] if eta_map[a["name"]] is not None else "Não atingida",
        }
        for a in sensitive_areas
    ]

    return {
        "snapshots": snapshots,
        "summary_df": pd.DataFrame(summary_rows),
        "centroid_track": centroid_track,
        "etas": etas,
    }
