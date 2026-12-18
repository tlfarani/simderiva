import io
import json
import math
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0

# Mapeamento flexível de colunas (SISTRAM, CENSIPAM, MarineTraffic, GFW, CSV genérico)
COLUMN_ALIASES = {
    "mmsi": ("mmsi", "ssvid", "id_navio", "vessel_id"),
    "imo": ("imo", "imo_number", "num_imo"),
    "vessel_name": ("vessel_name", "shipname", "ship_name", "nome", "nome_navio", "embarcacao", "name"),
    "ship_type": ("ship_type", "type", "tipo", "tipo_navio", "categoria", "vessel_type"),
    "timestamp": (
        "timestamp", "dt_utc", "datetime", "date_time", "data_hora",
        "data_hora_utc", "time", "base_date_time", "last_pos_utc",
    ),
    "lat": ("lat", "latitude", "y"),
    "lon": ("lon", "lng", "long", "longitude", "x"),
    "sog": ("sog", "speed", "velocidade", "velocidade_nos", "speed_kn"),
    "cog": ("cog", "course", "rumo", "heading", "dir"),
}


def _parse_utc_timestamp(val: Any) -> Optional[datetime]:
    """Converte strings ISO, BR (dd/mm/yyyy HH:MM) ou epoch (s/ms) para datetime UTC naive."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    if isinstance(val, datetime):
        return val.replace(tzinfo=None)
    if isinstance(val, (int, float)):
        num = float(val)
        if num > 1e12:
            num /= 1000.0
        try:
            return datetime.utcfromtimestamp(num)
        except Exception:
            return None

    s = str(val).strip()
    if not s:
        return None
    s_clean = s.replace("UTC", "").replace("utc", "").replace("Z", "").strip()

    try:
        return datetime.fromisoformat(s_clean).replace(tzinfo=None)
    except ValueError:
        pass

    fmts = (
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%d/%m/%Y %Hh%M",
        "%d/%m/%Y",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
    )
    for fmt in fmts:
        try:
            return datetime.strptime(s_clean, fmt)
        except ValueError:
            continue

    try:
        dt = pd.to_datetime(s_clean, utc=True, dayfirst=True, errors="coerce")
        if pd.notna(dt):
            return dt.tz_localize(None).to_pydatetime()
    except Exception:
        pass
    return None


def _normalize_ais_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Padroniza colunas, filtra coordenadas/horários válidos e ordena por embarcação e tempo."""
    cols_out = ["vessel_key", "mmsi", "imo", "vessel_name", "ship_type", "dt_utc", "lat", "lon", "sog", "cog"]
    if df_raw is None or df_raw.empty:
        return pd.DataFrame(columns=cols_out)

    rename_map: Dict[str, str] = {}
    used_targets = set()
    for orig_col in df_raw.columns:
        norm = str(orig_col).strip().lower().replace(" ", "_").replace("-", "_")
        for target, aliases in COLUMN_ALIASES.items():
            if target in used_targets:
                continue
            if norm in aliases:
                rename_map[orig_col] = target
                used_targets.add(target)
                break

    df = df_raw.rename(columns=rename_map).copy()
    if "lat" not in df.columns or "lon" not in df.columns:
        raise ValueError("Arquivo AIS precisa conter colunas de latitude ('lat'/'latitude') e longitude ('lon'/'longitude').")
    if "timestamp" not in df.columns:
        raise ValueError("Arquivo AIS precisa conter coluna de data/hora ('timestamp', 'dt_utc' ou 'data_hora').")

    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["dt_utc"] = df["timestamp"].apply(_parse_utc_timestamp)
    df = df.dropna(subset=["lat", "lon", "dt_utc"]).copy()

    if df.empty:
        raise ValueError("Nenhuma posição AIS válida (lat, lon e data/hora reconhecíveis) encontrada no arquivo.")

    for col in ("mmsi", "imo", "vessel_name", "ship_type"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str).str.strip().replace({"nan": "", "None": ""})

    for col in ("sog", "cog"):
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    def _mk_key(row):
        if row["mmsi"]:
            return f"MMSI:{row['mmsi']}"
        if row["imo"]:
            return f"IMO:{row['imo']}"
        if row["vessel_name"]:
            return f"NOME:{row['vessel_name']}"
        return "NAVIO_SEM_ID"

    df["vessel_key"] = df.apply(_mk_key, axis=1)
    df = df.sort_values(["vessel_key", "dt_utc"]).reset_index(drop=True)
    return df[cols_out]


def load_ais_file(file_name: str, raw_bytes: bytes) -> pd.DataFrame:
    """
    Lê trilhas ou posições AIS em formato CSV (separador ',' ou ';') ou GeoJSON
    (Point, MultiPoint ou LineString com timestamps em properties).
    """
    lower = file_name.lower()
    if lower.endswith(".csv"):
        text_sample = raw_bytes[:2048].decode("utf-8-sig", errors="replace")
        sep = ";" if text_sample.count(";") > text_sample.count(",") else ","
        df_raw = pd.read_csv(io.BytesIO(raw_bytes), sep=sep)
        return _normalize_ais_dataframe(df_raw)

    gj = json.loads(raw_bytes.decode("utf-8-sig"))
    feats = gj.get("features", []) if gj.get("type") == "FeatureCollection" else [gj]
    rows: List[Dict[str, Any]] = []

    for feat in feats:
        geom = feat.get("geometry") or {}
        props = dict(feat.get("properties") or {})
        gtype = geom.get("type")

        if gtype == "Point":
            c = geom.get("coordinates") or []
            if len(c) >= 2:
                r = dict(props)
                r["lon"], r["lat"] = c[0], c[1]
                rows.append(r)
        elif gtype in ("MultiPoint", "LineString"):
            coords = geom.get("coordinates") or []
            ts_list = props.get("timestamps") or props.get("times")
            t_start = _parse_utc_timestamp(props.get("start_time") or props.get("inicio_utc") or props.get("timestamp"))
            t_end = _parse_utc_timestamp(props.get("end_time") or props.get("fim_utc"))

            n_pts = len(coords)
            for idx, c in enumerate(coords):
                if len(c) < 2:
                    continue
                r = dict(props)
                r["lon"], r["lat"] = c[0], c[1]
                if isinstance(ts_list, list) and idx < len(ts_list):
                    r["timestamp"] = ts_list[idx]
                elif t_start is not None and t_end is not None and n_pts > 1:
                    frac = idx / float(n_pts - 1)
                    r["timestamp"] = t_start + timedelta(seconds=(t_end - t_start).total_seconds() * frac)
                elif t_start is not None:
                    r["timestamp"] = t_start
                rows.append(r)

    return _normalize_ais_dataframe(pd.DataFrame(rows))


def _interpolate_vessel_tracks(ais_df: pd.DataFrame, step_hours: float = 1.5, max_gap_hours: float = 24.0) -> pd.DataFrame:
    """Interpola posições intermediárias entre pings AIS consecutivos (até max_gap_hours)."""
    if ais_df.empty or step_hours <= 0:
        return ais_df

    out_rows: List[Dict[str, Any]] = []
    for _, grp in ais_df.groupby("vessel_key", sort=False):
        recs = grp.to_dict(orient="records")
        for idx, cur in enumerate(recs):
            cur_copy = dict(cur)
            cur_copy["interpolado"] = False
            out_rows.append(cur_copy)

            if idx + 1 >= len(recs):
                continue
            nxt = recs[idx + 1]
            gap_h = (nxt["dt_utc"] - cur["dt_utc"]).total_seconds() / 3600.0
            if step_hours < gap_h <= max_gap_hours:
                n_sub = int(math.floor(gap_h / step_hours))
                for k in range(1, n_sub):
                    frac = (k * step_hours) / gap_h
                    if frac >= 0.999:
                        break
                    out_rows.append(
                        {
                            "vessel_key": cur["vessel_key"],
                            "mmsi": cur["mmsi"],
                            "imo": cur["imo"],
                            "vessel_name": cur["vessel_name"],
                            "ship_type": cur["ship_type"],
                            "dt_utc": cur["dt_utc"] + timedelta(hours=k * step_hours),
                            "lat": cur["lat"] + frac * (nxt["lat"] - cur["lat"]),
                            "lon": cur["lon"] + frac * (nxt["lon"] - cur["lon"]),
                            "sog": cur["sog"],
                            "cog": cur["cog"],
                            "interpolado": True,
                        }
                    )

    return pd.DataFrame(out_rows)


def _haversine_km_vec(lat1: float, lon1: float, lats2: np.ndarray, lons2: np.ndarray) -> np.ndarray:
    p1 = math.radians(lat1)
    p2 = np.radians(lats2)
    dp = np.radians(lats2 - lat1)
    dl = np.radians(lons2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arctan2(np.sqrt(a), np.sqrt(np.maximum(0.0, 1.0 - a)))


def match_ais_against_hindcast(
    ais_df: pd.DataFrame,
    cloud_history: List[Dict[str, Any]],
    max_dist_km: float = 35.0,
    max_time_diff_h: float = 6.0,
    interpolate_tracks: bool = True,
) -> Dict[str, Any]:
    """
    Cruza cada posição AIS (no tempo e no espaço) contra o histórico da nuvem regressiva.
    Retorna ranking consolidado por embarcação, tabela de encontros e trilhas dos suspeitos.
    """
    if ais_df is None or ais_df.empty:
        raise ValueError("Tabela AIS vazia.")
    if not cloud_history:
        raise ValueError("Histórico espaço-temporal da modelagem regressiva indisponível. Execute a regressiva primeiro.")

    work_df = _interpolate_vessel_tracks(ais_df, step_hours=1.5) if interpolate_tracks else ais_df.copy()
    if "interpolado" not in work_df.columns:
        work_df["interpolado"] = False

    snaps = sorted(cloud_history, key=lambda s: s["dt_utc"])
    snap_epochs = np.array([s["dt_utc"].timestamp() for s in snaps], dtype=float)

    encounters: List[Dict[str, Any]] = []
    max_dt_sec = float(max_time_diff_h) * 3600.0

    for row in work_df.itertuples(index=False):
        t_sec = row.dt_utc.timestamp()
        pos = int(np.searchsorted(snap_epochs, t_sec))
        cand_indices = []
        if pos < len(snap_epochs):
            cand_indices.append(pos)
        if pos > 0:
            cand_indices.append(pos - 1)

        best_idx = min(cand_indices, key=lambda idx: abs(snap_epochs[idx] - t_sec))
        dt_diff_sec = abs(snap_epochs[best_idx] - t_sec)
        if dt_diff_sec > max_dt_sec:
            continue

        snap = snaps[best_idx]
        lats_cloud = snap["lats"]
        lons_cloud = snap["lons"]
        if len(lats_cloud) == 0:
            continue

        deg_tol = (float(max_dist_km) / 111.0) + 0.5
        if (
            row.lat < float(np.min(lats_cloud)) - deg_tol
            or row.lat > float(np.max(lats_cloud)) + deg_tol
            or row.lon < float(np.min(lons_cloud)) - deg_tol
            or row.lon > float(np.max(lons_cloud)) + deg_tol
        ):
            continue

        dists = _haversine_km_vec(float(row.lat), float(row.lon), lats_cloud, lons_cloud)
        dist_min = float(np.min(dists))
        if dist_min > float(max_dist_km):
            continue

        c_lat, c_lon = snap["centroid"]
        dist_centroid = float(_haversine_km_vec(float(row.lat), float(row.lon), np.array([c_lat]), np.array([c_lon]))[0])
        hits_within_10 = int(np.sum(dists <= 10.0))
        pct_cloud_near = round(100.0 * hits_within_10 / max(1, len(lats_cloud)), 1)

        encounters.append(
            {
                "vessel_key": row.vessel_key,
                "mmsi": row.mmsi,
                "imo": row.imo,
                "vessel_name": row.vessel_name or row.mmsi or row.vessel_key,
                "ship_type": row.ship_type or "-",
                "dt_utc": row.dt_utc,
                "dt_cloud_utc": snap["dt_utc"],
                "delta_t_h": round(dt_diff_sec / 3600.0, 2),
                "lat": round(float(row.lat), 5),
                "lon": round(float(row.lon), 5),
                "dist_nuvem_km": round(dist_min, 2),
                "dist_centroide_km": round(dist_centroid, 2),
                "pct_nuvem_10km": pct_cloud_near,
                "sog": None if pd.isna(row.sog) else round(float(row.sog), 1),
                "interpolado": bool(row.interpolado),
            }
        )

    n_vessels_total = int(ais_df["vessel_key"].nunique())
    n_fixes_total = int(len(ais_df))

    if not encounters:
        return {
            "summary_df": pd.DataFrame(),
            "encounters_df": pd.DataFrame(),
            "suspect_tracks": {},
            "n_vessels_total": n_vessels_total,
            "n_fixes_total": n_fixes_total,
            "n_suspects": 0,
        }

    enc_df = pd.DataFrame(encounters)
    summary_rows: List[Dict[str, Any]] = []
    suspect_tracks: Dict[str, Dict[str, Any]] = {}

    for vkey, grp in enc_df.groupby("vessel_key", sort=False):
        best = grp.sort_values(["dist_nuvem_km", "delta_t_h"]).iloc[0]
        d_min = float(best["dist_nuvem_km"])
        if d_min <= 10.0:
            prio = "ALTA (≤ 10 km)"
        elif d_min <= 22.0:
            prio = "MÉDIA (10–22 km)"
        else:
            prio = "BAIXA (> 22 km)"

        summary_rows.append(
            {
                "Prioridade": prio,
                "Embarcação": best["vessel_name"],
                "MMSI": best["mmsi"] or "-",
                "IMO": best["imo"] or "-",
                "Tipo": best["ship_type"],
                "Dist. Mín. Nuvem (km)": d_min,
                "Dist. Centróide (km)": float(best["dist_centroide_km"]),
                "Encontro (UTC)": best["dt_utc"].strftime("%d/%m/%Y %H:%M"),
                "Δt (h)": float(best["delta_t_h"]),
                "Lat Encontro": float(best["lat"]),
                "Lon Encontro": float(best["lon"]),
                "Fixes no Raio": int(len(grp)),
                "vessel_key": vkey,
            }
        )

        v_raw = ais_df[ais_df["vessel_key"] == vkey].sort_values("dt_utc")
        suspect_tracks[vkey] = {
            "vessel_name": best["vessel_name"],
            "mmsi": best["mmsi"],
            "imo": best["imo"],
            "ship_type": best["ship_type"],
            "priority": prio,
            "dist_min_km": d_min,
            "cpa_lat": float(best["lat"]),
            "cpa_lon": float(best["lon"]),
            "cpa_dt_utc": best["dt_utc"].strftime("%d/%m/%Y %H:%M UTC"),
            "track_coords": [[round(float(r.lat), 5), round(float(r.lon), 5)] for r in v_raw.itertuples(index=False)],
        }

    sum_df = pd.DataFrame(summary_rows).sort_values(["Dist. Mín. Nuvem (km)", "Dist. Centróide (km)"]).reset_index(drop=True)
    return {
        "summary_df": sum_df,
        "encounters_df": enc_df.sort_values(["dist_nuvem_km", "dt_utc"]).reset_index(drop=True),
        "suspect_tracks": suspect_tracks,
        "n_vessels_total": n_vessels_total,
        "n_fixes_total": n_fixes_total,
        "n_suspects": int(len(sum_df)),
    }


def ais_matches_to_geojson_bytes(match_result: Dict[str, Any], top_n: int = 10) -> bytes:
    """Exporta trilhas e pontos de menor aproximação (CPA) dos navios suspeitos em GeoJSON."""
    features: List[Dict[str, Any]] = []
    sum_df = match_result.get("summary_df")
    tracks = match_result.get("suspect_tracks", {})

    if sum_df is not None and not sum_df.empty:
        for _, row in sum_df.head(top_n).iterrows():
            vkey = row["vessel_key"]
            info = tracks.get(vkey)
            if not info:
                continue
            if len(info["track_coords"]) >= 2:
                features.append(
                    {
                        "type": "Feature",
                        "properties": {
                            "camada": "Trilha AIS Suspeita",
                            "prioridade": info["priority"],
                            "embarcacao": info["vessel_name"],
                            "mmsi": info["mmsi"],
                            "imo": info["imo"],
                            "tipo": info["ship_type"],
                            "dist_min_nuvem_km": info["dist_min_km"],
                            "encontro_utc": info["cpa_dt_utc"],
                        },
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [[p[1], p[0]] for p in info["track_coords"]],
                        },
                    }
                )
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "camada": "Ponto de Menor Aproximação (CPA)",
                        "prioridade": info["priority"],
                        "embarcacao": info["vessel_name"],
                        "mmsi": info["mmsi"],
                        "dist_min_nuvem_km": info["dist_min_km"],
                        "encontro_utc": info["cpa_dt_utc"],
                    },
                    "geometry": {
                        "type": "Point",
                        "coordinates": [info["cpa_lon"], info["cpa_lat"]],
                    },
                }
            )

    return json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False, indent=2).encode("utf-8")


def generate_sample_ais_csv_bytes(cloud_history: Optional[List[Dict[str, Any]]] = None) -> bytes:
    """Gera CSV AIS sintético (3 navios fictícios) para testar o cruzamento offline imediatamente."""
    if cloud_history:
        snaps = sorted(cloud_history, key=lambda s: s["dt_utc"])
        target = snaps[0]
        t_ref = target["dt_utc"]
        c_lat, c_lon = target["centroid"]
    else:
        t_ref = datetime(2026, 12, 1, 20, 0)
        c_lat, c_lon = -9.3119, -34.4037

    rows = []
    for dh in (-6, -3, 0, 3, 6):
        rows.append(
            {
                "mmsi": "710000101",
                "imo": "9000101",
                "vessel_name": "MT EXEMPLO ALFA (FICTICIO)",
                "ship_type": "Tanker",
                "timestamp": (t_ref + timedelta(hours=dh)).strftime("%Y-%m-%d %H:%M:%S"),
                "lat": round(c_lat - 0.14 * dh, 5),
                "lon": round(c_lon + 0.03 * dh, 5),
                "sog": 11.4,
                "cog": 170.0,
            }
        )
    for dh in (-6, 0, 6):
        rows.append(
            {
                "mmsi": "710000202",
                "imo": "9000202",
                "vessel_name": "MV EXEMPLO BETA (FICTICIO)",
                "ship_type": "Cargo",
                "timestamp": (t_ref + timedelta(hours=dh)).strftime("%Y-%m-%d %H:%M:%S"),
                "lat": round(c_lat + 0.12 * dh, 5),
                "lon": round(c_lon + 0.16, 5),
                "sog": 13.0,
                "cog": 5.0,
            }
        )
    for dh in (-75, -72, -69):
        rows.append(
            {
                "mmsi": "710000303",
                "imo": "9000303",
                "vessel_name": "MV FORA JANELA (FICTICIO)",
                "ship_type": "Bulk Carrier",
                "timestamp": (t_ref + timedelta(hours=dh)).strftime("%Y-%m-%d %H:%M:%S"),
                "lat": round(c_lat + 0.05 * (dh + 72), 5),
                "lon": round(c_lon, 5),
                "sog": 10.5,
                "cog": 0.0,
            }
        )

    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")
