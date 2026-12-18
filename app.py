import io
import json
from datetime import date, datetime, time, timedelta
from typing import Any, Dict, List, Optional

import folium
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from core.ais_matcher import (
    ais_matches_to_geojson_bytes,
    generate_sample_ais_csv_bytes,
    load_ais_file,
    match_ais_against_hindcast,
)
from core.cmems import is_cmems_available, resolve_cmems_credentials
from core.exporters import (
    to_csv_bytes,
    to_field_truth_package_bytes,
    to_geojson_bytes,
    to_kml_bytes,
)
from core.metocean import default_profile_df, fetch_open_meteo_profile
from core.oils import OIL_LIBRARY
from core.pdf_report import (
    OBS_SAR,
    OBS_TOUCH,
    ReportOptions,
    build_complete_booklet_pdf_bytes,
    build_injects_zip_bytes,
    build_single_hour_pdf_bytes,
    build_storyboard_png_zip_bytes,
    format_file_stamp,
    format_hour_label,
)
from core.physics import SimulationConfig, run_simulation
from core.plans import NATIONAL_PLAN_ID, get_plan_by_id, list_available_plans, load_plan_layers
from core.regional import (
    CURR_SRC_CMEMS,
    CURR_SRC_OPENMETEO,
    RegionalConfig,
    build_situational_pdf_bytes,
    regional_to_geojson_bytes,
    render_situational_map_png,
    run_regional_analysis,
    search_sentinel1_passes,
)

st.set_page_config(
    page_title="SimDeriva — Simulador de Deriva de Óleo",
    page_icon="🛢️",
    layout="wide",
)

OBS_COLUMNS = ["tipo", "local", "lat", "lon", "data_hora", "observacao"]

MODE_PORT = "Plano de Área (Escala Portuária / Simulado)"
MODE_REGIONAL = "Regional / Manchas Órfãs (Regressivo & Multi-Dias)"

WIND_PRESETS = {
    "Óleo intemperizado / pelotas subsuperficiais (0,5% vento)": 0.5,
    "Óleo pesado / emulsão envelhecida (1,0% vento)": 1.0,
    "Óleo fresco na superfície (3,0% vento)": 3.0,
    "Personalizado (definir nos parâmetros avançados)": None,
}

DIAMOND_SVG = (
    '<svg width="18" height="18" viewBox="0 0 20 20" xmlns="http://www.w3.org/2000/svg">'
    '<polygon points="10,1 19,10 10,19 1,10" fill="#DC2626" stroke="#111827" stroke-width="1.6"/>'
    "</svg>"
)
STAR_SVG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">'
    '<polygon points="12,1.5 15.1,8.2 22.4,9.1 17,14.1 18.4,21.4 12,17.8 5.6,21.4 7,14.1 1.6,9.1 8.9,8.2" '
    'fill="#EF4444" stroke="#111827" stroke-width="1.4"/>'
    "</svg>"
)
CPA_TRIANGLE_SVG = (
    '<svg width="18" height="18" viewBox="0 0 20 20" xmlns="http://www.w3.org/2000/svg">'
    '<polygon points="10,2 19,18 1,18" fill="#C026D3" stroke="#FFFFFF" stroke-width="1.5"/>'
    "</svg>"
)


def _empty_obs_df() -> pd.DataFrame:
    return pd.DataFrame(columns=OBS_COLUMNS)


def _normalize_obs_df(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(columns=OBS_COLUMNS)
    if df is None or df.empty:
        return out
    for col in OBS_COLUMNS:
        if col in df.columns:
            out[col] = df[col]
        else:
            out[col] = OBS_TOUCH if col == "tipo" else ""
    out["lat"] = pd.to_numeric(out["lat"], errors="coerce")
    out["lon"] = pd.to_numeric(out["lon"], errors="coerce")
    out["tipo"] = out["tipo"].fillna(OBS_TOUCH).astype(str)
    for col in ("local", "data_hora", "observacao"):
        out[col] = out[col].fillna("").astype(str)
    return out.reset_index(drop=True)


def _init_state(plans: List[Dict[str, Any]]):
    base_df = default_profile_df()
    first_plan = plans[0]
    defaults = {
        "op_mode": MODE_PORT,
        "prev_op_mode": MODE_PORT,
        "plan_id": first_plan["id"],
        "prev_plan_id": first_plan["id"],
        "map_zoom": first_plan["default_zoom"],
        "lat": float(first_plan["center_lat"]),
        "lon": float(first_plan["center_lon"]),
        "last_click_key": None,
        "map_click_mode": "Definir Origem",
        "scenario_name": "Novo Cenário",
        "use_t0": False,
        "t0_date": date.today(),
        "t0_time": time(8, 0),
        "is_exercise": True,
        "oil_name": "Óleo Combustível Marítimo (Bunker / MF-380)",
        "discharge_mode": "Contínuo",
        "volume_m3": 50.0,
        "leak_rate_m3_h": 10.0,
        "discharge_duration_h": 6.0,
        "sim_hours": 12,
        "n_particles": 800,
        "seed": 42,
        "wind_factor_pct": 3.0,
        "deflection_deg": 5.0,
        "diffusivity": 6.0,
        "profile_base_df": base_df.copy(),
        "profile_df": base_df.copy(),
        "profile_editor_ver": 0,
        "obs_base_df": _empty_obs_df(),
        "obs_df": _empty_obs_df(),
        "obs_editor_ver": 0,
        "sim_result": None,
        "selected_hour": 0,
        "metocean_msg": "",
        "export_cache": {},
        # Estado do Modo Regional
        "reg_mode": "Encadeado (Regressivo → Progressivo)",
        "reg_date": date.today(),
        "reg_time": time(12, 0),
        "reg_back_days": 16,
        "reg_fwd_days": 4,
        "reg_beaching_window_h": 24,
        "reg_wind_preset": "Óleo intemperizado / pelotas subsuperficiais (0,5% vento)",
        "reg_seed_source": "Toques Confirmados (aba Observações)",
        "reg_include_sar_fwd": True,
        "reg_curr_source": CURR_SRC_OPENMETEO,
        "cmems_ui_user": "",
        "cmems_ui_pass": "",
        "reg_grid_size": 5,
        "reg_grid_pad": 2.5,
        "reg_alert_km": 18.0,
        "reg_n_particles": 600,
        "reg_wind_pct": 0.5,
        "reg_deflection": 15.0,
        "reg_diffusivity": 18.0,
        "reg_title": f"MAPA SITUACIONAL IBAMA {date.today().strftime('%d/%m/%Y')}",
        "reg_result": None,
        "reg_export_cache": {},
        # Sentinel-1 e AIS
        "s1_passes": [],
        "s1_msg": "",
        "ais_raw_df": None,
        "ais_file_name": "",
        "ais_match_result": None,
        "ais_max_dist_km": 35.0,
        "ais_max_time_h": 6.0,
        "ais_interpolate": True,
        "ais_top_plot": 5,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _get_t0_datetime() -> Optional[datetime]:
    if not st.session_state.use_t0:
        return None
    return datetime.combine(st.session_state.t0_date, st.session_state.t0_time)


def _set_profile_base(df: pd.DataFrame):
    clean = df.copy().reset_index(drop=True)
    st.session_state.profile_base_df = clean
    st.session_state.profile_df = clean.copy()
    st.session_state.profile_editor_ver += 1


def _set_obs_base(df: pd.DataFrame):
    clean = _normalize_obs_df(df)
    st.session_state.obs_base_df = clean
    st.session_state.obs_df = clean.copy()
    st.session_state.obs_editor_ver += 1


def _parse_uploaded_observations(file_name: str, raw_bytes: bytes) -> pd.DataFrame:
    lower = file_name.lower()
    if lower.endswith(".csv"):
        df_raw = pd.read_csv(io.BytesIO(raw_bytes))
        rename_map = {}
        for c in df_raw.columns:
            cl = c.strip().lower()
            if cl in ("latitude", "lat", "y"):
                rename_map[c] = "lat"
            elif cl in ("longitude", "lon", "lng", "long", "x"):
                rename_map[c] = "lon"
            elif cl in ("nome", "name", "local", "praia", "localidade"):
                rename_map[c] = "local"
            elif cl in ("tipo", "type", "categoria", "classe"):
                rename_map[c] = "tipo"
            elif cl in ("data_hora", "data", "timestamp", "datetime", "hora"):
                rename_map[c] = "data_hora"
            elif cl in ("observacao", "obs", "descricao", "nota"):
                rename_map[c] = "observacao"
        df_raw = df_raw.rename(columns=rename_map)
        return _normalize_obs_df(df_raw)

    gj = json.loads(raw_bytes.decode("utf-8"))
    feats = gj.get("features", []) if gj.get("type") == "FeatureCollection" else [gj]
    rows: List[Dict[str, Any]] = []
    for idx, feat in enumerate(feats, start=1):
        geom = feat.get("geometry") or {}
        props = feat.get("properties") or {}
        gtype = geom.get("type")
        coords_list = []
        if gtype == "Point":
            coords_list = [geom.get("coordinates", [])]
        elif gtype == "MultiPoint":
            coords_list = geom.get("coordinates", [])
        raw_tipo = str(props.get("tipo") or props.get("type") or "").strip()
        tipo = OBS_SAR if ("sentinel" in raw_tipo.lower() or "sar" in raw_tipo.lower()) else OBS_TOUCH
        local = str(props.get("local") or props.get("nome") or props.get("name") or f"Ponto {idx}")
        dt_str = str(props.get("data_hora") or props.get("data") or props.get("timestamp") or "")
        obs_str = str(props.get("observacao") or props.get("descricao") or "")
        for c in coords_list:
            if len(c) >= 2:
                rows.append(
                    {
                        "tipo": tipo,
                        "local": local,
                        "lat": round(float(c[1]), 6),
                        "lon": round(float(c[0]), 6),
                        "data_hora": dt_str,
                        "observacao": obs_str,
                    }
                )
    return _normalize_obs_df(pd.DataFrame(rows))


PAPOSS_LABELS = {
    "AnexoVII": ("Poligonal Marítima (Anexo VII)", "poligonal"),
    "AnexoVIII": ("Bacia de Evolução (Anexo VIII)", "bacia"),
    "AnexoII": ("Área de Fundeio 2 — Barra Sul (Anexo II)", "fundeio"),
    "AnexoIII": ("Área de Fundeio 3 — Barra Sul (Anexo III)", "fundeio"),
    "AnexoIV": ("Área de Fundeio 4 — Barra Sul (Anexo IV)", "fundeio"),
    "AnexoV": ("Área de Fundeio 5 — Barra Sul (Anexo V)", "fundeio"),
    "AnexoI": ("Prático — Entrada Norte (Anexo I)", "pratico"),
    "AnexoVI": ("Prático — Entrada Sul (Anexo VI)", "pratico"),
    "AnexoIX": ("Área 1 — Porto de São Sebastião (Anexo IX)", "terra"),
    "AnexoX": ("Área 2 — Embarque das Balsas (Anexo X)", "terra"),
    "AnexoXI": ("Área 3 — OGMO e ANVISA (Anexo XI)", "terra"),
    "AnexoXII": ("Área 4 — Galpão de Manutenção (Anexo XII)", "terra"),
    "AnexoXIII": ("Área 5 — Administração do Porto (Anexo XIII)", "terra"),
}


def _classify_paposs_feature(camada_origem: str):
    for prefix in sorted(PAPOSS_LABELS.keys(), key=len, reverse=True):
        if camada_origem.startswith(prefix):
            return PAPOSS_LABELS[prefix]
    return (camada_origem, "poligonal")


def _add_poligonal_layers(m: folium.Map, poligonal_geojson: Dict[str, Any], plan: Dict[str, Any]):
    if plan.get("poligonal_style") != "paposs_anexos":
        folium.GeoJson(
            poligonal_geojson,
            name=f"{plan['short_name']} — Poligonal do Plano",
            style_function=lambda _: {
                "color": "#DC2626",
                "weight": 2.5,
                "dashArray": "8, 4",
                "fillColor": "#DC2626",
                "fillOpacity": 0.05,
            },
        ).add_to(m)
        return

    groups = {
        "poligonal": folium.FeatureGroup(name="PAPOSS — Poligonal Marítima", show=True),
        "bacia": folium.FeatureGroup(name="PAPOSS — Bacia de Evolução", show=True),
        "fundeio": folium.FeatureGroup(name="PAPOSS — Fundeadouros Barra Sul (2 a 5)", show=True),
        "pratico": folium.FeatureGroup(name="PAPOSS — Pontos de Prático", show=True),
        "terra": folium.FeatureGroup(name="PAPOSS — Áreas Terrestres (1 a 5)", show=False),
    }
    styles = {
        "poligonal": {"color": "#DC2626", "weight": 2.5, "dashArray": "8, 4", "fillColor": "#DC2626", "fillOpacity": 0.03},
        "bacia": {"color": "#7C3AED", "weight": 2.0, "fillColor": "#8B5CF6", "fillOpacity": 0.14},
        "fundeio": {"color": "#0284C7", "weight": 2.0, "fillColor": "#38BDF8", "fillOpacity": 0.18},
        "pratico": {"color": "#D97706", "weight": 2.0, "fillColor": "#F59E0B", "fillOpacity": 0.25},
        "terra": {"color": "#15803D", "weight": 1.8, "fillColor": "#22C55E", "fillOpacity": 0.20},
    }

    for feat in poligonal_geojson.get("features", []):
        props = feat.get("properties") or {}
        geom = feat.get("geometry")
        if not geom:
            continue

        camada = str(props.get("camada_origem", ""))
        rotulo, cat = _classify_paposs_feature(camada)
        st_cfg = styles[cat]
        gtype = geom.get("type")

        if gtype == "Point":
            lon, lat = geom["coordinates"][:2]
            folium.CircleMarker(
                location=[lat, lon], radius=6, color=st_cfg["color"],
                fill=True, fill_color=st_cfg["fillColor"], fill_opacity=0.85, tooltip=rotulo,
            ).add_to(groups[cat])
        elif gtype == "MultiPoint":
            for coord in geom.get("coordinates", []):
                lon, lat = coord[:2]
                folium.CircleMarker(
                    location=[lat, lon], radius=6, color=st_cfg["color"],
                    fill=True, fill_color=st_cfg["fillColor"], fill_opacity=0.85, tooltip=rotulo,
                ).add_to(groups[cat])
        else:
            folium.GeoJson(
                {"type": "Feature", "properties": {"rotulo": rotulo}, "geometry": geom},
                style_function=lambda _, s=st_cfg: s,
                tooltip=rotulo,
            ).add_to(groups[cat])

    for fg in groups.values():
        fg.add_to(m)


def _add_observation_layers(m: folium.Map, obs_df: pd.DataFrame):
    if obs_df is None or obs_df.empty:
        return
    valid = obs_df.dropna(subset=["lat", "lon"])
    if valid.empty:
        return

    fg_touch = folium.FeatureGroup(name="Toques Confirmados (IBAMA)", show=True)
    fg_sar = folium.FeatureGroup(name="Feições Suspeitas (Sentinel-1)", show=True)
    n_touch, n_sar = 0, 0

    for _, row in valid.iterrows():
        lat, lon = float(row["lat"]), float(row["lon"])
        tipo = str(row.get("tipo") or OBS_TOUCH)
        local = str(row.get("local") or "Ponto observado")
        dt_str = str(row.get("data_hora") or "")
        obs_str = str(row.get("observacao") or "")
        tip = f"{tipo} | {local}" + (f" ({dt_str})" if dt_str else "") + (f" — {obs_str}" if obs_str else "")

        if "Sentinel" in tipo or "SAR" in tipo:
            folium.Marker(
                location=[lat, lon],
                tooltip=tip,
                icon=folium.DivIcon(html=STAR_SVG, icon_size=(20, 20), icon_anchor=(10, 10)),
            ).add_to(fg_sar)
            n_sar += 1
        else:
            folium.Marker(
                location=[lat, lon],
                tooltip=tip,
                icon=folium.DivIcon(html=DIAMOND_SVG, icon_size=(18, 18), icon_anchor=(9, 9)),
            ).add_to(fg_touch)
            n_touch += 1

    if n_touch > 0:
        fg_touch.add_to(m)
    if n_sar > 0:
        fg_sar.add_to(m)


def _add_ais_suspect_layers(m: folium.Map, ais_match: Optional[Dict[str, Any]], top_n: int = 5):
    if not ais_match or ais_match.get("summary_df") is None or ais_match["summary_df"].empty:
        return
    tracks = ais_match.get("suspect_tracks", {})
    fg_ais = folium.FeatureGroup(name=f"Trilhas AIS Suspeitas (Top {top_n})", show=True)

    for _, row in ais_match["summary_df"].head(top_n).iterrows():
        info = tracks.get(row["vessel_key"])
        if not info:
            continue
        tip_base = (
            f"{info['vessel_name']} (MMSI {info['mmsi'] or '-'}) | "
            f"{info['priority']} | Dist. nuvem: {info['dist_min_km']:.1f} km | {info['cpa_dt_utc']}"
        )
        if len(info["track_coords"]) >= 2:
            folium.PolyLine(
                info["track_coords"],
                color="#E879F9",
                weight=2.6,
                opacity=0.9,
                tooltip=f"Trilha AIS: {tip_base}",
            ).add_to(fg_ais)
        folium.Marker(
            location=[info["cpa_lat"], info["cpa_lon"]],
            tooltip=f"CPA (Menor Aproximação): {tip_base}",
            icon=folium.DivIcon(html=CPA_TRIANGLE_SVG, icon_size=(18, 18), icon_anchor=(9, 12)),
        ).add_to(fg_ais)

    fg_ais.add_to(m)


def _add_sentinel1_footprints(m: folium.Map, s1_passes: List[Dict[str, Any]]):
    if not s1_passes:
        return
    fg_s1 = folium.FeatureGroup(name=f"Passagens Sentinel-1 IW_GRD ({len(s1_passes)})", show=True)
    for sp in s1_passes[:12]:
        fp = sp.get("footprint_geojson")
        if not fp:
            continue
        highlight = sp.get("cobre_origem") or sp.get("cobre_corredor")
        color = "#F97316" if highlight else "#94A3B8"
        tip = f"{sp['satelite']} ({sp['polarizacao']}) | {sp['dt_label']} | {'Cobre corredor/origem' if highlight else 'Área adjacente'}"
        folium.GeoJson(
            {"type": "Feature", "properties": {"tip": tip}, "geometry": fp},
            style_function=lambda _, c=color, h=highlight: {
                "color": c,
                "weight": 1.8 if h else 1.0,
                "dashArray": "6, 4",
                "fillColor": c,
                "fillOpacity": 0.06 if h else 0.02,
            },
            tooltip=tip,
        ).add_to(fg_s1)
    fg_s1.add_to(m)


def _extract_obs_records(obs_df: pd.DataFrame, only_sar: bool = False, only_touch: bool = False) -> List[Dict[str, Any]]:
    """Extrai pontos preservando data_hora e local individuais de cada linha."""
    if obs_df is None or obs_df.empty:
        return []
    valid = obs_df.dropna(subset=["lat", "lon"])
    recs: List[Dict[str, Any]] = []
    for _, r in valid.iterrows():
        tipo = str(r.get("tipo") or OBS_TOUCH)
        is_sar = ("Sentinel" in tipo) or ("SAR" in tipo)
        if only_sar and not is_sar:
            continue
        if only_touch and is_sar:
            continue
        recs.append(
            {
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "data_hora": str(r.get("data_hora") or "").strip(),
                "local": str(r.get("local") or "").strip(),
            }
        )
    return recs


def _render_observations_tab():
    st.subheader("Pontos Situacionais — Toques Confirmados e Detecções Sentinel-1 (SAR)")
    st.caption(
        "Cadastre ocorrências de campo (losango vermelho) e feições suspeitas em radar Sentinel-1 (estrela vermelha). "
        "No Modo Regional, a coluna **Data/Hora** é respeitada individualmente por ponto (ex.: `15/12/2026 12:00 UTC` "
        "em Pitimbu e `16/12/2026 12:00 UTC` em Natal)."
    )

    oc1, oc2 = st.columns([2, 1])
    obs_upload = oc1.file_uploader(
        "Importar pontos de campo / SAR (.csv ou .geojson)",
        type=["csv", "geojson", "json"],
        key="upl_obs",
    )
    if obs_upload is not None and oc1.button("Adicionar pontos importados à tabela", use_container_width=True):
        try:
            df_imp = _parse_uploaded_observations(obs_upload.name, obs_upload.read())
            merged = pd.concat([st.session_state.obs_df, df_imp], ignore_index=True)
            _set_obs_base(merged)
            st.success(f"{len(df_imp)} ponto(s) importado(s).")
            st.rerun()
        except Exception as e:
            st.error(f"Erro ao importar observações: {e}")

    if oc2.button("Limpar todos os pontos", use_container_width=True):
        _set_obs_base(_empty_obs_df())
        st.rerun()

    edited_obs = st.data_editor(
        st.session_state.obs_base_df,
        key=f"obs_editor_{st.session_state.obs_editor_ver}",
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "tipo": st.column_config.SelectboxColumn("Tipo", options=[OBS_TOUCH, OBS_SAR], required=True),
            "local": st.column_config.TextColumn("Local / Identificação"),
            "lat": st.column_config.NumberColumn("Latitude", format="%.5f"),
            "lon": st.column_config.NumberColumn("Longitude", format="%.5f"),
            "data_hora": st.column_config.TextColumn("Data/Hora UTC (ex.: 15/12/2026 12:00)"),
            "observacao": st.column_config.TextColumn("Observação"),
        },
    )
    st.session_state.obs_df = _normalize_obs_df(edited_obs)


def _current_scenario_dict() -> Dict[str, Any]:
    t0_dt = _get_t0_datetime()
    valid_obs = st.session_state.obs_df.dropna(subset=["lat", "lon"])
    return {
        "scenario_name": st.session_state.scenario_name,
        "plan_id": st.session_state.plan_id,
        "use_t0": bool(st.session_state.use_t0),
        "t0_iso": t0_dt.isoformat() if t0_dt else None,
        "is_exercise": bool(st.session_state.is_exercise),
        "lat": float(st.session_state.lat),
        "lon": float(st.session_state.lon),
        "oil_name": st.session_state.oil_name,
        "discharge_mode": st.session_state.discharge_mode,
        "volume_m3": float(st.session_state.volume_m3),
        "leak_rate_m3_h": float(st.session_state.leak_rate_m3_h),
        "discharge_duration_h": float(st.session_state.discharge_duration_h),
        "sim_hours": int(st.session_state.sim_hours),
        "n_particles": int(st.session_state.n_particles),
        "seed": int(st.session_state.seed),
        "wind_factor_pct": float(st.session_state.wind_factor_pct),
        "deflection_deg": float(st.session_state.deflection_deg),
        "diffusivity": float(st.session_state.diffusivity),
        "profile": st.session_state.profile_df.to_dict(orient="records"),
        "observations": valid_obs.to_dict(orient="records"),
    }


def _apply_scenario_dict(data: Dict[str, Any], available_plan_ids: List[str]):
    scalar_keys = [
        "scenario_name",
        "use_t0",
        "is_exercise",
        "lat",
        "lon",
        "oil_name",
        "discharge_mode",
        "volume_m3",
        "leak_rate_m3_h",
        "discharge_duration_h",
        "sim_hours",
        "n_particles",
        "seed",
        "wind_factor_pct",
        "deflection_deg",
        "diffusivity",
    ]
    for k in scalar_keys:
        if k in data:
            st.session_state[k] = data[k]

    if data.get("plan_id") in available_plan_ids:
        st.session_state.plan_id = data["plan_id"]
        st.session_state.prev_plan_id = data["plan_id"]

    if data.get("t0_iso"):
        try:
            dt = datetime.fromisoformat(str(data["t0_iso"]))
            st.session_state.use_t0 = True
            st.session_state.t0_date = dt.date()
            st.session_state.t0_time = dt.time().replace(second=0, microsecond=0)
        except ValueError:
            pass

    if "profile" in data and isinstance(data["profile"], list):
        _set_profile_base(pd.DataFrame(data["profile"]))
    if "observations" in data and isinstance(data["observations"], list):
        _set_obs_base(pd.DataFrame(data["observations"]))

    st.session_state.last_click_key = None
    st.session_state.sim_result = None
    st.session_state.export_cache = {}


def _enrich_summary_df(summary_df: pd.DataFrame, t0_dt: Optional[datetime]) -> pd.DataFrame:
    df = summary_df.copy()
    if t0_dt is not None:
        df.insert(
            1,
            "Data/Hora Real",
            df["Hora (T+h)"].apply(lambda h: (t0_dt + timedelta(hours=int(h))).strftime("%d/%m/%Y %H:%M")),
        )
    return df


def _enrich_etas_df(etas: list, t0_dt: Optional[datetime]) -> pd.DataFrame:
    df = pd.DataFrame(etas)
    if df.empty or t0_dt is None:
        return df

    def _fmt_eta(v):
        if v is None or (isinstance(v, str) and "Não" in v):
            return "Não atingida"
        try:
            dt = t0_dt + timedelta(hours=float(str(v).replace(",", ".")))
            return dt.strftime("%d/%m/%Y %H:%M")
        except ValueError:
            return "-"

    df["Data/Hora Prevista"] = df["ETA (T+h)"].apply(_fmt_eta)
    return df


# =============================================================================
# INICIALIZAÇÃO
# =============================================================================
plans = list_available_plans()
plan_ids = [p["id"] for p in plans]
plan_names_map = {p["id"]: p["name"] for p in plans}
_init_state(plans)

st.title("SimDeriva")
st.caption(
    "Simulador de deriva de óleo no mar para Planos de Área, triagem de manchas órfãs "
    "(regressão multi-ponto, projeção multi-dias, CMEMS, Sentinel-1 e cruzamento offline AIS)."
)

# ======================== SIDEBAR COMUM ========================
with st.sidebar:
    st.header("Modo de Operação")
    op_mode = st.radio(
        "Selecione o fluxo:",
        [MODE_PORT, MODE_REGIONAL],
        index=0 if st.session_state.op_mode == MODE_PORT else 1,
        label_visibility="collapsed",
    )
    if op_mode != st.session_state.prev_op_mode:
        st.session_state.op_mode = op_mode
        st.session_state.prev_op_mode = op_mode
        if op_mode == MODE_REGIONAL and NATIONAL_PLAN_ID in plan_ids:
            nat = get_plan_by_id(plans, NATIONAL_PLAN_ID)
            st.session_state.plan_id = NATIONAL_PLAN_ID
            st.session_state.prev_plan_id = NATIONAL_PLAN_ID
            st.session_state.map_zoom = int(nat["default_zoom"])
            if st.session_state.obs_df.dropna(subset=["lat", "lon"]).empty:
                st.session_state.lat = float(nat["center_lat"])
                st.session_state.lon = float(nat["center_lon"])
        st.rerun()

    st.divider()
    st.header("1. Escopo Geográfico")
    cur_plan_idx = plan_ids.index(st.session_state.plan_id) if st.session_state.plan_id in plan_ids else 0
    selected_plan_id = st.selectbox(
        "Plano de Área / Costa",
        options=plan_ids,
        index=cur_plan_idx,
        format_func=lambda pid: plan_names_map[pid],
    )
    active_plan = get_plan_by_id(plans, selected_plan_id)

    if selected_plan_id != st.session_state.prev_plan_id:
        st.session_state.plan_id = selected_plan_id
        st.session_state.prev_plan_id = selected_plan_id
        st.session_state.lat = float(active_plan["center_lat"])
        st.session_state.lon = float(active_plan["center_lon"])
        st.session_state.map_zoom = int(active_plan["default_zoom"])
        st.session_state.sim_result = None
        st.session_state.export_cache = {}
        st.rerun()

    if active_plan.get("description"):
        st.caption(active_plan["description"])

    plan_layers = load_plan_layers(active_plan)

# =============================================================================
# RAMO A: PLANO DE ÁREA (ESCALA PORTUÁRIA / SIMULADO)
# =============================================================================
if st.session_state.op_mode == MODE_PORT:
    with st.sidebar:
        st.session_state.scenario_name = st.text_input("Nome do cenário", value=st.session_state.scenario_name)

        st.session_state.use_t0 = st.checkbox(
            "Definir data e hora reais de T0",
            value=bool(st.session_state.use_t0),
            help="Converte T+h para data e hora reais em mapas, tabelas, boletins PDF e storyboard.",
        )
        if st.session_state.use_t0:
            tc1, tc2 = st.columns(2)
            st.session_state.t0_date = tc1.date_input("Data T0", value=st.session_state.t0_date, format="DD/MM/YYYY")
            st.session_state.t0_time = tc2.time_input("Hora T0", value=st.session_state.t0_time, step=900)

        st.session_state.is_exercise = st.checkbox(
            "Marcar como Exercício Simulado (tarja no PDF/PNG)",
            value=bool(st.session_state.is_exercise),
        )

        with st.expander("Carregar cenário salvo (.json)"):
            uploaded_scenario = st.file_uploader("Selecionar arquivo .json", type=["json"], key="upl_scen")
            if uploaded_scenario is not None and st.button("Aplicar cenário carregado", use_container_width=True):
                try:
                    _apply_scenario_dict(json.loads(uploaded_scenario.read().decode("utf-8")), plan_ids)
                    st.success("Cenário carregado.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Erro ao ler cenário: {e}")

        st.divider()
        st.header("2. Ponto do Vazamento")
        c1, c2 = st.columns(2)
        st.session_state.lat = c1.number_input("Latitude", value=float(st.session_state.lat), format="%.5f", step=0.005)
        st.session_state.lon = c2.number_input("Longitude", value=float(st.session_state.lon), format="%.5f", step=0.005)

        st.divider()
        st.header("3. Produto e Vazamento")
        oil_names = list(OIL_LIBRARY.keys())
        oil_idx = oil_names.index(st.session_state.oil_name) if st.session_state.oil_name in oil_names else 0
        st.session_state.oil_name = st.selectbox("Tipo de óleo", oil_names, index=oil_idx)
        oil_spec = OIL_LIBRARY[st.session_state.oil_name]
        st.caption(oil_spec.description)

        st.session_state.discharge_mode = st.radio(
            "Regime de descarga",
            ["Contínuo", "Instantâneo (Único)"],
            index=0 if st.session_state.discharge_mode == "Contínuo" else 1,
            horizontal=True,
        )

        if st.session_state.discharge_mode == "Contínuo":
            st.session_state.leak_rate_m3_h = st.number_input(
                "Taxa de vazamento (m³/h)", min_value=0.1, value=float(st.session_state.leak_rate_m3_h), step=5.0
            )
            st.session_state.discharge_duration_h = st.number_input(
                "Duração do vazamento (horas)", min_value=0.5, value=float(st.session_state.discharge_duration_h), step=1.0
            )
        else:
            st.session_state.volume_m3 = st.number_input(
                "Volume total derramado (m³)", min_value=0.5, value=float(st.session_state.volume_m3), step=10.0
            )

        st.session_state.sim_hours = st.slider(
            "Horizonte da simulação (horas)", min_value=2, max_value=72, value=int(st.session_state.sim_hours)
        )

        with st.expander("Parâmetros físicos avançados"):
            st.session_state.n_particles = st.slider("Nº de partículas", 200, 2000, int(st.session_state.n_particles), 100)
            st.session_state.wind_factor_pct = st.slider("Arraste pelo vento (%)", 0.0, 5.0, float(st.session_state.wind_factor_pct), 0.1)
            st.session_state.deflection_deg = st.slider("Deflexão Coriolis/Ekman (°)", 0.0, 25.0, float(st.session_state.deflection_deg), 1.0)
            st.session_state.diffusivity = st.slider("Difusividade turbulenta (m²/s)", 1.0, 25.0, float(st.session_state.diffusivity), 1.0)
            st.session_state.seed = st.number_input("Seed (reprodutibilidade)", min_value=1, value=int(st.session_state.seed), step=1)

        st.divider()
        st.header("4. Camadas do Plano (Opcional)")
        with st.expander("Sobrescrever camadas manualmente (.geojson)"):
            land_upload = st.file_uploader("Linha de costa (.geojson)", type=["geojson", "json"], key="upl_land")
            sens_upload = st.file_uploader("Áreas sensíveis / SAO (.geojson)", type=["geojson", "json"], key="upl_sens")
            pol_upload = st.file_uploader("Poligonal do Plano (.geojson)", type=["geojson", "json"], key="upl_pol")

        land_geojson = json.loads(land_upload.read().decode("utf-8")) if land_upload is not None else plan_layers["land_geojson"]
        sens_geojson = json.loads(sens_upload.read().decode("utf-8")) if sens_upload is not None else plan_layers["sens_geojson"]
        poligonal_geojson = json.loads(pol_upload.read().decode("utf-8")) if pol_upload is not None else plan_layers["poligonal_geojson"]

        status_parts = ["Costa ativa" if land_geojson else "Águas abertas"]
        if sens_geojson:
            status_parts.append("Áreas SAO ativas")
        if poligonal_geojson:
            status_parts.append(f"Poligonal {active_plan['short_name']} ativa")
        st.caption(" | ".join(status_parts))

        run_clicked = st.button("Executar Simulação", type="primary", use_container_width=True)

    t0_dt = _get_t0_datetime()

    tab_map, tab_obs, tab_profile, tab_charts, tab_export = st.tabs(
        [
            "Mapa e Evolução",
            "Observações (Campo / SAR)",
            "Forçantes e Recolhimento",
            "Balanço de Massa e ETAs",
            "Exportar / Boletins PDF",
        ]
    )

    with tab_obs:
        _render_observations_tab()

    with tab_profile:
        st.subheader("Perfil Horário de Vento, Corrente e Taxa de Recolhimento")
        st.caption(
            "Convenções: Vento = direção DE ONDE sopra (0°=N, 90°=E, 180°=S, 225°=SW). "
            "Corrente = direção PARA ONDE flui (45°=NE, 225°=SW). "
            "Cada linha vale a partir daquela hora até a linha seguinte."
        )

        col_api, col_reset = st.columns([2, 1])
        if col_api.button("Puxar previsão em tempo real (Open-Meteo) para o ponto atual", use_container_width=True):
            try:
                with st.spinner("Consultando Open-Meteo..."):
                    df_api, warn_msg = fetch_open_meteo_profile(
                        st.session_state.lat, st.session_state.lon, int(st.session_state.sim_hours)
                    )
                _set_profile_base(df_api)
                st.session_state.metocean_msg = warn_msg
                st.success("Perfil horário preenchido com a previsão atual.")
                st.rerun()
            except Exception as e:
                st.error(f"Falha ao consultar Open-Meteo: {e}")

        if col_reset.button("Restaurar tabela padrão", use_container_width=True):
            _set_profile_base(default_profile_df())
            st.session_state.metocean_msg = ""
            st.rerun()

        if st.session_state.metocean_msg:
            st.warning(st.session_state.metocean_msg)

        edited_df = st.data_editor(
            st.session_state.profile_base_df,
            key=f"profile_editor_{st.session_state.profile_editor_ver}",
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "hora": st.column_config.NumberColumn("A partir de (T+h)", min_value=0, step=1),
                "vento_nos": st.column_config.NumberColumn("Vento (nós)", min_value=0.0, step=1.0),
                "vento_dir_origem": st.column_config.NumberColumn("Vento de (°)", min_value=0.0, max_value=360.0, step=5.0),
                "corrente_nos": st.column_config.NumberColumn("Corrente (nós)", min_value=0.0, step=0.1),
                "corrente_dir_destino": st.column_config.NumberColumn("Corrente para (°)", min_value=0.0, max_value=360.0, step=5.0),
                "onda_m": st.column_config.NumberColumn("Onda (m)", min_value=0.0, step=0.2),
                "recolhimento_m3_h": st.column_config.NumberColumn("Recolhimento (m³/h)", min_value=0.0, step=5.0),
            },
        )
        st.session_state.profile_df = edited_df

    if run_clicked:
        cfg = SimulationConfig(
            lat=float(st.session_state.lat),
            lon=float(st.session_state.lon),
            oil=oil_spec,
            discharge_mode=st.session_state.discharge_mode,
            volume_m3=float(st.session_state.volume_m3),
            leak_rate_m3_h=float(st.session_state.leak_rate_m3_h),
            discharge_duration_h=float(st.session_state.discharge_duration_h),
            sim_hours=int(st.session_state.sim_hours),
            n_particles=int(st.session_state.n_particles),
            wind_drift_factor=float(st.session_state.wind_factor_pct) / 100.0,
            wind_deflection_deg=float(st.session_state.deflection_deg),
            diffusivity_m2_s=float(st.session_state.diffusivity),
            seed=int(st.session_state.seed),
        )
        with st.spinner("Calculando trajetória, espalhamento e balanço de massa..."):
            st.session_state.sim_result = run_simulation(
                cfg=cfg,
                profile_df=st.session_state.profile_df,
                land_geojson=land_geojson,
                sensitive_geojson=sens_geojson,
            )
            st.session_state.export_cache = {}

    with tab_map:
        result = st.session_state.sim_result
        selected_hour = 0
        if result:
            max_h = max(result["snapshots"].keys())
            default_h = min(int(st.session_state.selected_hour), max_h) if st.session_state.selected_hour else min(5, max_h)
            selected_hour = st.slider("Inspecionar instante da simulação (T+h)", 0, max_h, default_h)
            st.session_state.selected_hour = selected_hour
            snap = result["snapshots"][selected_hour]

            if t0_dt is not None:
                st.caption(f"Instante exibido: **{format_hour_label(t0_dt, selected_hour)}**")

            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Área da Mancha", f"{snap['area_km2']:.3f} km²", f"{snap['area_ha']:.1f} ha")
            m2.metric("Óleo no Mar", f"{snap['vol_mar_m3']:.1f} m³")
            m3.metric("Vol. Emulsionado", f"{snap['vol_emulsionado_m3']:.1f} m³")
            m4.metric("Encalhado", f"{snap['vol_encalhado_m3']:.1f} m³")
            m5.metric("Evaporado", f"{snap['vol_evaporado_m3']:.1f} m³")
            m6.metric("Dist. Centróide", f"{snap['dist_km']:.2f} km")
        else:
            st.info("Clique no mapa para definir a origem (ou adicionar observações), ajuste os parâmetros e clique em **Executar Simulação**.")

        click_options = ["Definir Origem", "Marcar Toque Confirmado (IBAMA)", "Marcar Feição Sentinel-1 (SAR)"]
        st.session_state.map_click_mode = st.radio(
            "Ação ao clicar no mapa:",
            click_options,
            index=click_options.index(st.session_state.map_click_mode),
            horizontal=True,
        )

        m = folium.Map(location=[st.session_state.lat, st.session_state.lon], zoom_start=int(st.session_state.map_zoom), tiles=None)
        folium.TileLayer("OpenStreetMap", name="Mapa Base (OSM)").add_to(m)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery",
            name="Satélite (Esri)",
        ).add_to(m)

        if land_geojson:
            folium.GeoJson(land_geojson, name="Linha de Costa (Máscara)", style_function=lambda _: {"color": "#2563EB", "weight": 1.2, "fillOpacity": 0.05}).add_to(m)
        if sens_geojson:
            folium.GeoJson(sens_geojson, name="Áreas Sensíveis (SAO)", style_function=lambda _: {"color": "#DC2626", "weight": 2.0, "fillColor": "#EF4444", "fillOpacity": 0.25}).add_to(m)
        if poligonal_geojson:
            _add_poligonal_layers(m, poligonal_geojson, active_plan)

        _add_observation_layers(m, st.session_state.obs_df)

        folium.Marker(
            [st.session_state.lat, st.session_state.lon],
            tooltip=f"Origem: {st.session_state.lat:.5f}, {st.session_state.lon:.5f}",
            icon=folium.Icon(color="red", icon="tint", prefix="fa"),
        ).add_to(m)

        if result:
            snap = result["snapshots"][selected_hour]
            if len(result["centroid_track"]) > 1:
                folium.PolyLine(result["centroid_track"][: selected_hour + 1], color="#F59E0B", weight=3, dash_array="6,6", tooltip="Trajetória do centróide").add_to(m)
            if snap["slick_geojson"]:
                folium.GeoJson(
                    snap["slick_geojson"],
                    name=f"Mancha T+{selected_hour}h",
                    style_function=lambda _: {"color": "#111827", "weight": 1.5, "fillColor": oil_spec.color_hex, "fillOpacity": 0.60},
                    tooltip=f"{format_hour_label(t0_dt, selected_hour)} | Área: {snap['area_km2']:.3f} km² | No mar: {snap['vol_mar_m3']:.1f} m³",
                ).add_to(m)
            for pt in snap["beached_points"]:
                folium.CircleMarker(location=pt, radius=3, color="#B91C1C", fill=True, fill_opacity=0.9, tooltip="Óleo encalhado na costa (simulado)").add_to(m)

        folium.LayerControl().add_to(m)
        map_state = st_folium(m, width=None, height=560, returned_objects=["last_clicked"], key="port_map")

        if map_state and map_state.get("last_clicked"):
            click_lat = round(float(map_state["last_clicked"]["lat"]), 5)
            click_lon = round(float(map_state["last_clicked"]["lng"]), 5)
            click_key = f"{st.session_state.map_click_mode}:{click_lat},{click_lon}"
            if click_key != st.session_state.last_click_key:
                st.session_state.last_click_key = click_key
                if st.session_state.map_click_mode == "Definir Origem":
                    st.session_state.lat = click_lat
                    st.session_state.lon = click_lon
                else:
                    is_sar = "Sentinel-1" in st.session_state.map_click_mode
                    new_row = pd.DataFrame([{
                        "tipo": OBS_SAR if is_sar else OBS_TOUCH,
                        "local": f"{'Feição SAR' if is_sar else 'Toque'} #{len(st.session_state.obs_df) + 1}",
                        "lat": click_lat, "lon": click_lon,
                        "data_hora": t0_dt.strftime("%d/%m/%Y %H:%M") if t0_dt else "",
                        "observacao": "",
                    }])
                    _set_obs_base(pd.concat([st.session_state.obs_df, new_row], ignore_index=True))
                st.rerun()

    with tab_charts:
        result = st.session_state.sim_result
        if not result:
            st.info("Execute a simulação para visualizar o balanço de massa e a tabela de marcos.")
        else:
            df_sum = _enrich_summary_df(result["summary_df"], t0_dt)
            x_vals = df_sum["Data/Hora Real"] if t0_dt is not None else df_sum["Hora (T+h)"]

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x_vals, y=df_sum["No Mar (m³)"], stackgroup="one", name="Óleo no Mar (m³)"))
            fig.add_trace(go.Scatter(x=x_vals, y=df_sum["Encalhado (m³)"], stackgroup="one", name="Encalhado (m³)"))
            fig.add_trace(go.Scatter(x=x_vals, y=df_sum["Evaporado (m³)"], stackgroup="one", name="Evaporado (m³)"))
            fig.add_trace(go.Scatter(x=x_vals, y=df_sum["Recolhido (m³)"], stackgroup="one", name="Recolhido (m³)"))
            fig.add_trace(go.Scatter(x=x_vals, y=df_sum["Emulsionado Total (m³)"], mode="lines+markers", line=dict(color="#111827", width=2.5, dash="dot"), name="Volume Emulsionado a Bombear (m³)"))
            fig.update_layout(title="Balanço de Massa Horário e Volume Emulsionado", xaxis_title="Data/Hora Real" if t0_dt is not None else "Tempo (T+h)", yaxis_title="Volume (m³)", hovermode="x unified", height=420)
            st.plotly_chart(fig, use_container_width=True)

            if result["etas"]:
                st.subheader("Tempo Estimado de Chegada (ETA) em Áreas Sensíveis")
                st.dataframe(_enrich_etas_df(result["etas"], t0_dt), use_container_width=True, hide_index=True)

            st.subheader("Tabela de Marcos Horários")
            st.dataframe(df_sum, use_container_width=True, hide_index=True)

    with tab_export:
        st.subheader("1. Salvar Cenário e Dados Geográficos")
        scen_json = json.dumps(_current_scenario_dict(), ensure_ascii=False, indent=2).encode("utf-8")
        st.download_button("Salvar Configuração do Cenário (.json)", data=scen_json, file_name="simderiva_cenario.json", mime="application/json", use_container_width=True)

        result = st.session_state.sim_result
        if not result:
            st.caption("Execute uma simulação para liberar boletins PDF, imagens de storyboard e exportações geográficas.")
        else:
            df_export = _enrich_summary_df(result["summary_df"], t0_dt)
            e1, e2, e3 = st.columns(3)
            e1.download_button("Baixar Manchas (.geojson — QGIS)", data=to_geojson_bytes(result, st.session_state.lat, st.session_state.lon), file_name="simderiva_manchas.geojson", mime="application/geo+json", use_container_width=True)
            e2.download_button("Baixar Manchas (.kml — Google Earth)", data=to_kml_bytes(result, st.session_state.lat, st.session_state.lon, st.session_state.oil_name), file_name="simderiva_manchas.kml", mime="application/vnd.google-earth.kml+xml", use_container_width=True)
            e3.download_button("Baixar Tabela de Marcos (.csv)", data=to_csv_bytes(df_export), file_name="simderiva_marcos.csv", mime="text/csv", use_container_width=True)

            st.download_button("Exportar Pacote Verdade de Campo (.json — p/ futuro portal SimCell/ICS-201)", data=to_field_truth_package_bytes(_current_scenario_dict(), result, st.session_state.lat, st.session_state.lon), file_name="simderiva_verdade_campo.json", mime="application/json", use_container_width=True)

            st.divider()
            st.subheader("2. Boletins PDF e Imagens de Storyboard")
            rc1, rc2 = st.columns(2)
            framing_mode = rc1.selectbox("Modo de enquadramento do mapa", ["Visão Geral Fixa", "Zoom Tático", "Mapa Duplo"], index=0)
            basemap_choice = rc2.selectbox("Mapa base das imagens", ["Satélite (Esri)", "Mapa Base (OSM)", "Sem Mapa Base (Vetor)"], index=0)
            header_subtitle = st.text_input("Subtítulo do cabeçalho dos boletins", value="Boletim de Monitoramento / Sobrevoo — SimDeriva")

            all_hours = sorted(result["snapshots"].keys())
            default_sel = [h for h in all_hours if h <= min(max(all_hours), 11)]
            selected_hours = st.multiselect("Marcos horários a incluir nos pacotes", options=all_hours, default=default_sel, format_func=lambda h: format_hour_label(t0_dt, h))

            opts = ReportOptions(
                scenario_name=st.session_state.scenario_name,
                oil_name=st.session_state.oil_name,
                t0_dt=t0_dt,
                is_exercise=bool(st.session_state.is_exercise),
                header_subtitle=header_subtitle,
                framing_mode=framing_mode,
                basemap=basemap_choice,
                dpi=180,
                plan_label=f"Poligonal {active_plan['short_name']}",
                poligonal_style=active_plan.get("poligonal_style", "generic"),
            )

            cur_h = int(st.session_state.selected_hour)
            b1, b2, b3, b4 = st.columns(4)
            if b1.button(f"Gerar Boletim T+{cur_h}h (PDF)", use_container_width=True):
                with st.spinner("Renderizando mapa e montando PDF..."):
                    st.session_state.export_cache["single_pdf"] = (
                        f"Boletim_{format_file_stamp(t0_dt, cur_h)}.pdf",
                        build_single_hour_pdf_bytes(result, cur_h, st.session_state.lat, st.session_state.lon, oil_spec.color_hex, opts, land_geojson, sens_geojson, poligonal_geojson, observations_df=st.session_state.obs_df),
                    )
            if b2.button("Gerar Kit de Injects (ZIP de PDFs)", use_container_width=True, disabled=not selected_hours):
                with st.spinner(f"Gerando {len(selected_hours)} boletins PDF individuais..."):
                    st.session_state.export_cache["injects_zip"] = (
                        "simderiva_kit_injects_pdfs.zip",
                        build_injects_zip_bytes(result, selected_hours, st.session_state.lat, st.session_state.lon, oil_spec.color_hex, opts, land_geojson, sens_geojson, poligonal_geojson, observations_df=st.session_state.obs_df),
                    )
            if b3.button("Gerar Caderno Completo (PDF)", use_container_width=True, disabled=not selected_hours):
                with st.spinner(f"Montando caderno completo ({len(selected_hours) + 1} páginas)..."):
                    st.session_state.export_cache["booklet_pdf"] = (
                        "simderiva_caderno_completo.pdf",
                        build_complete_booklet_pdf_bytes(result, selected_hours, st.session_state.lat, st.session_state.lon, oil_spec.color_hex, opts, land_geojson, sens_geojson, poligonal_geojson, observations_df=st.session_state.obs_df),
                    )
            if b4.button("Gerar Storyboard (ZIP PNGs)", type="primary", use_container_width=True, disabled=not selected_hours):
                with st.spinner(f"Exportando {len(selected_hours)} PNGs + manifest.json..."):
                    st.session_state.export_cache["storyboard_zip"] = (
                        "simderiva_storyboard_pngs.zip",
                        build_storyboard_png_zip_bytes(result, selected_hours, st.session_state.lat, st.session_state.lon, oil_spec.color_hex, opts, land_geojson, sens_geojson, poligonal_geojson, observations_df=st.session_state.obs_df),
                    )

            cache = st.session_state.export_cache
            if cache:
                st.success("Arquivos prontos para download:")
                dcols = st.columns(4)
                if "single_pdf" in cache:
                    fn, data = cache["single_pdf"]
                    dcols[0].download_button("Baixar Boletim PDF", data=data, file_name=fn, mime="application/pdf", use_container_width=True)
                if "injects_zip" in cache:
                    fn, data = cache["injects_zip"]
                    dcols[1].download_button("Baixar Kit Injects (.zip)", data=data, file_name=fn, mime="application/zip", use_container_width=True)
                if "booklet_pdf" in cache:
                    fn, data = cache["booklet_pdf"]
                    dcols[2].download_button("Baixar Caderno (.pdf)", data=data, file_name=fn, mime="application/pdf", use_container_width=True)
                if "storyboard_zip" in cache:
                    fn, data = cache["storyboard_zip"]
                    dcols[3].download_button("Baixar Storyboard (.zip)", data=data, file_name=fn, mime="application/zip", use_container_width=True)

# =============================================================================
# RAMO B: REGIONAL / MANCHAS ÓRFÃS — GRADE 2D + CMEMS + SENTINEL-1 + AIS OFFLINE
# =============================================================================
else:
    land_geojson = plan_layers["land_geojson"]

    with st.sidebar:
        st.divider()
        st.header("2. Modelagem Regional (Grade 2D)")
        reg_modes = [
            "Encadeado (Regressivo → Progressivo)",
            "Somente Regressivo (Hindcast)",
            "Somente Progressivo (Multi-Dias)",
        ]
        st.session_state.reg_mode = st.selectbox(
            "Fluxo de modelagem",
            options=reg_modes,
            index=reg_modes.index(st.session_state.reg_mode),
        )

        st.caption("Data/hora de referência geral (UTC). Pontos com Data/Hora própria na aba Observações usam o horário individual.")
        rc1, rc2 = st.columns(2)
        st.session_state.reg_date = rc1.date_input("Data ref. (UTC)", value=st.session_state.reg_date, format="DD/MM/YYYY")
        st.session_state.reg_time = rc2.time_input("Hora ref. (UTC)", value=st.session_state.reg_time, step=900)

        if "Regressivo" in st.session_state.reg_mode:
            st.session_state.reg_back_days = st.slider(
                "Regressão no passado (dias)", min_value=1, max_value=30, value=int(st.session_state.reg_back_days)
            )
            st.session_state.reg_beaching_window_h = st.slider(
                "Janela de incerteza de encalhe (h antes da avistagem)",
                min_value=0,
                max_value=48,
                value=int(st.session_state.reg_beaching_window_h),
                step=6,
                help="Distribui a partida retroativa nas 24–48h anteriores à avistagem na praia, cobrindo ciclos de maré anteriores.",
            )
        if "Progressivo" in st.session_state.reg_mode:
            st.session_state.reg_fwd_days = st.slider(
                "Projeção futura a partir da ref. (dias)", min_value=1, max_value=7, value=int(st.session_state.reg_fwd_days)
            )

        preset_labels = list(WIND_PRESETS.keys())
        cur_p_idx = preset_labels.index(st.session_state.reg_wind_preset) if st.session_state.reg_wind_preset in preset_labels else 0
        chosen_wind_preset = st.selectbox("Perfil de arraste pelo vento", options=preset_labels, index=cur_p_idx)
        st.session_state.reg_wind_preset = chosen_wind_preset
        if WIND_PRESETS[chosen_wind_preset] is not None:
            st.session_state.reg_wind_pct = float(WIND_PRESETS[chosen_wind_preset])

        st.divider()
        st.header("3. Fonte de Correntes")
        curr_options = [CURR_SRC_OPENMETEO, CURR_SRC_CMEMS]
        st.session_state.reg_curr_source = st.radio(
            "Correntes superficiais:",
            options=curr_options,
            index=curr_options.index(st.session_state.reg_curr_source),
            help="Vento a 10 m vem da Open-Meteo. Correntes podem vir da Open-Meteo Marine ou do Copernicus Marine (~9 km).",
        )

        cmems_user, cmems_pass, cmems_cred_src = resolve_cmems_credentials(
            ui_username=st.session_state.cmems_ui_user,
            ui_password=st.session_state.cmems_ui_pass,
            secrets_obj=st.secrets,
        )
        if st.session_state.reg_curr_source == CURR_SRC_CMEMS:
            if not is_cmems_available():
                st.warning("Pacote `copernicusmarine` não encontrado. Adicione ao `requirements.txt` ou use Open-Meteo.")
            else:
                st.caption(f"Credencial CMEMS: **{cmems_cred_src}**")
                if cmems_cred_src == "Não configurada":
                    st.info("Configure `[copernicus]` nos Secrets do Streamlit ou informe temporariamente abaixo.")
                with st.expander("Credenciais CMEMS da sessão (opcional)"):
                    st.session_state.cmems_ui_user = st.text_input("Usuário Copernicus Marine", value=st.session_state.cmems_ui_user)
                    st.session_state.cmems_ui_pass = st.text_input("Senha Copernicus Marine", value=st.session_state.cmems_ui_pass, type="password")
                    cmems_user, cmems_pass, _ = resolve_cmems_credentials(
                        ui_username=st.session_state.cmems_ui_user,
                        ui_password=st.session_state.cmems_ui_pass,
                        secrets_obj=st.secrets,
                    )

        st.divider()
        st.header("4. Pontos de Entrada")
        seed_sources = [
            "Toques Confirmados (aba Observações)",
            "Feições Sentinel-1 (aba Observações)",
            "Coordenada Manual abaixo",
        ]
        st.session_state.reg_seed_source = st.radio(
            "Partir de:",
            options=seed_sources,
            index=seed_sources.index(st.session_state.reg_seed_source),
        )
        if st.session_state.reg_mode == "Encadeado (Regressivo → Progressivo)":
            st.session_state.reg_include_sar_fwd = st.checkbox(
                "Incluir Feições Sentinel-1 na 2ª etapa (Progressiva)",
                value=bool(st.session_state.reg_include_sar_fwd),
            )

        mc1, mc2 = st.columns(2)
        st.session_state.lat = mc1.number_input("Lat. manual", value=float(st.session_state.lat), format="%.5f", step=0.05)
        st.session_state.lon = mc2.number_input("Lon. manual", value=float(st.session_state.lon), format="%.5f", step=0.05)

        with st.expander("Parâmetros da Grade 2D e Alerta Costeiro"):
            st.session_state.reg_grid_size = st.select_slider("Grade de vento (N×N nós)", options=[4, 5, 6], value=int(st.session_state.reg_grid_size))
            st.session_state.reg_grid_pad = st.slider("Margem da grade (°)", 1.5, 5.0, float(st.session_state.reg_grid_pad), 0.5)
            st.session_state.reg_alert_km = st.slider("Buffer Linha de Costa em Alerta (km)", 5.0, 40.0, float(st.session_state.reg_alert_km), 1.0)
            st.session_state.reg_n_particles = st.slider("Nº de partículas", 200, 1200, int(st.session_state.reg_n_particles), 100)
            st.session_state.reg_wind_pct = st.slider("Arraste pelo vento (%)", 0.0, 5.0, float(st.session_state.reg_wind_pct), 0.1)
            st.session_state.reg_deflection = st.slider("Deflexão Coriolis/Ekman (°)", 0.0, 25.0, float(st.session_state.reg_deflection), 1.0)
            st.session_state.reg_diffusivity = st.slider("Difusividade regional (m²/s)", 5.0, 50.0, float(st.session_state.reg_diffusivity), 1.0)

        st.caption("Costa nacional ativa" if land_geojson else "Sem linha de costa (rode scripts/migrar_estrutura_planos.py)")
        run_reg_clicked = st.button("Baixar Grade 2D e Executar", type="primary", use_container_width=True)

    tab_rmap, tab_robs, tab_rs1, tab_rais, tab_rexport = st.tabs(
        [
            "Mapa Situacional (Regional)",
            "Observações (Campo / SAR)",
            "Passagens Sentinel-1 (SAR)",
            "Cruzamento AIS (Offline)",
            "Resultados e Exportação Situacional",
        ]
    )

    with tab_robs:
        _render_observations_tab()

    if run_reg_clicked:
        obs_df_cur = st.session_state.obs_df
        src = st.session_state.reg_seed_source
        ref_dt_now = datetime.combine(st.session_state.reg_date, st.session_state.reg_time)

        if "Toques Confirmados" in src:
            seeds = _extract_obs_records(obs_df_cur, only_touch=True)
        elif "Sentinel-1" in src:
            seeds = _extract_obs_records(obs_df_cur, only_sar=True)
        else:
            seeds = [{"lat": float(st.session_state.lat), "lon": float(st.session_state.lon), "dt_utc": ref_dt_now, "local": "Manual"}]

        if not seeds:
            st.sidebar.warning("Nenhum ponto cadastrado nessa categoria — usando a coordenada manual informada.")
            seeds = [{"lat": float(st.session_state.lat), "lon": float(st.session_state.lon), "dt_utc": ref_dt_now, "local": "Manual"}]

        extra_fwd = (
            _extract_obs_records(obs_df_cur, only_sar=True)
            if (st.session_state.reg_mode == "Encadeado (Regressivo → Progressivo)" and st.session_state.reg_include_sar_fwd)
            else None
        )

        rcfg = RegionalConfig(
            mode=st.session_state.reg_mode,
            ref_dt_utc=ref_dt_now,
            backward_days=int(st.session_state.reg_back_days),
            forward_days=int(st.session_state.reg_fwd_days),
            beaching_window_h=float(st.session_state.reg_beaching_window_h),
            n_particles=int(st.session_state.reg_n_particles),
            wind_drift_factor=float(st.session_state.reg_wind_pct) / 100.0,
            wind_deflection_deg=float(st.session_state.reg_deflection),
            diffusivity_m2_s=float(st.session_state.reg_diffusivity),
            grid_size=int(st.session_state.reg_grid_size),
            grid_pad_deg=float(st.session_state.reg_grid_pad),
            alert_buffer_km=float(st.session_state.reg_alert_km),
            currents_source=st.session_state.reg_curr_source,
            cmems_username=cmems_user,
            cmems_password=cmems_pass,
        )
        try:
            with st.spinner("Baixando grade 2D (vento + correntes) e integrando trajetórias..."):
                st.session_state.reg_result = run_regional_analysis(
                    cfg=rcfg,
                    seed_points=seeds,
                    land_geojson=land_geojson,
                    extra_forward_points=extra_fwd,
                )
                st.session_state.reg_export_cache = {}
                st.session_state.ais_match_result = None
                st.session_state.s1_passes = []
                st.session_state.s1_msg = ""
        except Exception as e:
            st.error(f"Falha na modelagem regional: {e}")

    # ======================== ABA PASSAGENS SENTINEL-1 (COPERNICUS DATA SPACE) ========================
    with tab_rs1:
        st.subheader("Busca Automática de Passagens Sentinel-1 (Radar SAR IW_GRD)")
        st.caption(
            "Consulta gratuita na API aberta do **Copernicus Data Space** sobre o corredor modelado. "
            "Os *footprints* encontrados são desenhados no mapa e cada linha traz o link direto para abrir a cena em "
            "**VV – Decibel Gamma0** no Copernicus Browser e marcar feições suspeitas."
        )

        reg_res_s1 = st.session_state.reg_result
        if not reg_res_s1:
            st.info("Execute primeiro uma modelagem regional para definir automaticamente a área e a janela de busca do Sentinel-1.")
        else:
            default_s1_start = (
                reg_res_s1["backward"]["end_dt_utc"].date() - timedelta(days=1)
                if reg_res_s1.get("backward")
                else reg_res_s1["ref_dt_utc"].date() - timedelta(days=5)
            )
            default_s1_end = reg_res_s1["ref_dt_utc"].date() + timedelta(days=1)

            sc1, sc2, sc3 = st.columns([1, 1, 1])
            s1_start_d = sc1.date_input("Início busca SAR (UTC)", value=default_s1_start, format="DD/MM/YYYY", key="s1_start_d")
            s1_end_d = sc2.date_input("Fim busca SAR (UTC)", value=default_s1_end, format="DD/MM/YYYY", key="s1_end_d")
            s1_max = sc3.slider("Máx. cenas", 5, 40, 20, 5, key="s1_max")

            if st.button("Buscar Passagens Sentinel-1 sobre o Corredor", type="primary", use_container_width=True):
                search_bbox = reg_res_s1["grid_info"].get("corridor_bbox", reg_res_s1["grid_info"]["bbox"])
                target_gj = (
                    reg_res_s1["backward"]["corridor_geojson"]
                    if reg_res_s1.get("backward")
                    else (reg_res_s1["forward"]["corridor_geojson"] if reg_res_s1.get("forward") else None)
                )
                eo_pt = (reg_res_s1["estimated_origin"]["lat"], reg_res_s1["estimated_origin"]["lon"]) if reg_res_s1.get("estimated_origin") else None

                with st.spinner("Consultando catálogo aberto do Copernicus Data Space (Sentinel-1 IW_GRD)..."):
                    passes, s1_msg = search_sentinel1_passes(
                        bbox=search_bbox,
                        start_dt_utc=datetime.combine(s1_start_d, time(0, 0)),
                        end_dt_utc=datetime.combine(s1_end_d, time(23, 59)),
                        target_geojson=target_gj,
                        origin_point=eo_pt,
                        max_results=int(s1_max),
                    )
                    st.session_state.s1_passes = passes
                    st.session_state.s1_msg = s1_msg

            if st.session_state.s1_msg:
                st.info(st.session_state.s1_msg)

            if st.session_state.s1_passes:
                df_s1 = pd.DataFrame(
                    [
                        {
                            "Satélite": p["satelite"],
                            "Data/Hora (UTC)": p["dt_label"],
                            "Polarização": p["polarizacao"],
                            "Cobre Origem?": "Sim" if p["cobre_origem"] else "Não",
                            "Cobre Corredor?": "Sim" if p["cobre_corredor"] else "Não",
                            "Abrir no Copernicus Browser": p["browser_url"],
                            "Cena": p["nome"],
                        }
                        for p in st.session_state.s1_passes
                    ]
                )
                st.dataframe(
                    df_s1,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Abrir no Copernicus Browser": st.column_config.LinkColumn(
                            "Abrir no Copernicus Browser", display_text="Visualizar VV/VH"
                        )
                    },
                )
                st.caption(
                    "Dica: no Copernicus Browser, ative a camada **VV – Decibel Gamma0** e carregue o arquivo "
                    "`simderiva_situacional_regional.geojson` em **Upload data** para inspecionar manchas escuras sobre o corredor."
                )

    # ======================== ABA CRUZAMENTO AIS OFFLINE ========================
    with tab_rais:
        st.subheader("Cruzamento Offline de Trilhas AIS contra a Nuvem Regressiva")
        st.caption(
            "Faça upload de um arquivo **CSV** ou **GeoJSON** de tráfego marítimo (fornecido por SISTRAM/Marinha, CENSIPAM, "
            "Global Fishing Watch ou exportação AIS). O SimDeriva cruza cada posição no tempo e no espaço contra a trajetória "
            "regressiva e classifica os navios por menor distância (CPA)."
        )

        reg_res_ais = st.session_state.reg_result
        cloud_hist = reg_res_ais["backward"]["cloud_history"] if (reg_res_ais and reg_res_ais.get("backward")) else None

        ac1, ac2 = st.columns([2, 1])
        ais_file = ac1.file_uploader(
            "Enviar arquivo AIS (.csv ou .geojson)",
            type=["csv", "geojson", "json"],
            key="upl_ais_file",
        )
        ac2.download_button(
            "Baixar CSV AIS de Exemplo (Teste)",
            data=generate_sample_ais_csv_bytes(cloud_hist),
            file_name="exemplo_trilhas_ais.csv",
            mime="text/csv",
            use_container_width=True,
        )

        if ais_file is not None:
            if ais_file.name != st.session_state.ais_file_name or st.session_state.ais_raw_df is None:
                try:
                    st.session_state.ais_raw_df = load_ais_file(ais_file.name, ais_file.read())
                    st.session_state.ais_file_name = ais_file.name
                    st.session_state.ais_match_result = None
                    st.success(
                        f"Arquivo '{ais_file.name}' lido: **{len(st.session_state.ais_raw_df)}** posições de "
                        f"**{st.session_state.ais_raw_df['vessel_key'].nunique()}** embarcação(ões)."
                    )
                except Exception as e:
                    st.error(f"Erro ao ler arquivo AIS: {e}")

        p1, p2, p3, p4 = st.columns(4)
        st.session_state.ais_max_dist_km = p1.slider("Raio máx. à nuvem (km)", 5.0, 100.0, float(st.session_state.ais_max_dist_km), 5.0)
        st.session_state.ais_max_time_h = p2.slider("Tolerância temporal Δt (h)", 1.0, 24.0, float(st.session_state.ais_max_time_h), 1.0)
        st.session_state.ais_top_plot = p3.slider("Top navios no mapa/PDF", 1, 15, int(st.session_state.ais_top_plot), 1)
        st.session_state.ais_interpolate = p4.checkbox("Interpolar entre pings AIS", value=bool(st.session_state.ais_interpolate))

        if not cloud_hist:
            st.info("Execute primeiro uma modelagem **Regressiva** ou **Encadeada** para habilitar o cruzamento espaço-temporal.")
        elif st.session_state.ais_raw_df is None:
            st.info("Envie um arquivo AIS (.csv ou .geojson) acima — ou baixe o **CSV AIS de Exemplo** para testar o fluxo.")
        else:
            if st.button("Executar Cruzamento Espaço-Temporal AIS", type="primary", use_container_width=True):
                try:
                    with st.spinner("Cruzando posições AIS contra o histórico da nuvem regressiva..."):
                        st.session_state.ais_match_result = match_ais_against_hindcast(
                            ais_df=st.session_state.ais_raw_df,
                            cloud_history=cloud_hist,
                            max_dist_km=float(st.session_state.ais_max_dist_km),
                            max_time_diff_h=float(st.session_state.ais_max_time_h),
                            interpolate_tracks=bool(st.session_state.ais_interpolate),
                        )
                        st.session_state.reg_export_cache = {}
                except Exception as e:
                    st.error(f"Falha no cruzamento AIS: {e}")

        ais_res = st.session_state.ais_match_result
        if ais_res is not None:
            k1, k2, k3 = st.columns(3)
            k1.metric("Embarcações Analisadas", ais_res["n_vessels_total"])
            k2.metric("Posições AIS Lidas", ais_res["n_fixes_total"])
            k3.metric("Navios dentro do Raio", ais_res["n_suspects"])

            if ais_res["n_suspects"] == 0:
                st.warning("Nenhuma embarcação cruzou a nuvem regressiva dentro do raio e tolerância temporal definidos.")
            else:
                display_df = ais_res["summary_df"].drop(columns=["vessel_key"], errors="ignore")
                st.subheader("Ranking de Embarcações Prioritárias (menor distância à nuvem)")
                st.dataframe(display_df, use_container_width=True, hide_index=True)

                e1, e2 = st.columns(2)
                e1.download_button(
                    "Baixar Ranking AIS (.csv)",
                    data=display_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="simderiva_ranking_ais.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                e2.download_button(
                    "Baixar Trilhas e CPAs Suspeitos (.geojson — QGIS)",
                    data=ais_matches_to_geojson_bytes(ais_res, top_n=int(st.session_state.ais_top_plot)),
                    file_name="simderiva_trilhas_ais_suspeitas.geojson",
                    mime="application/geo+json",
                    use_container_width=True,
                )

    # ======================== ABA MAPA SITUACIONAL REGIONAL ========================
    with tab_rmap:
        reg_res = st.session_state.reg_result
        if reg_res:
            ginfo = reg_res["grid_info"]
            if ginfo.get("warning"):
                st.info(ginfo["warning"])

            eo = reg_res.get("estimated_origin")
            if eo and eo.get("method"):
                if "Sem convergência" in eo["method"]:
                    st.warning(eo["method"])
                elif "Convergência" in eo["method"]:
                    st.success(eo["method"])

            n_beach = len(reg_res["forward"]["beached_records"]) if reg_res.get("forward") else 0

            rm1, rm2, rm3, rm4 = st.columns(4)
            rm1.metric(
                "Origem Estimada (Regressiva)",
                f"{eo['lat']:.4f}, {eo['lon']:.4f}" if eo else "N/A",
                eo["dt_label"] if eo else "Somente progressivo",
            )
            rm2.metric("Linha de Costa em Alerta", f"{reg_res['alert_coast_km']:.1f} km")
            rm3.metric("Toques Projetados (Modelo)", f"{n_beach} pontos")
            rm4.metric(
                "Fonte de Correntes",
                ginfo.get("curr_source", "Open-Meteo")[:26],
                f"{ginfo.get('curr_n_nodes', ginfo['n_nodes'])} nós | Vento {reg_res.get('wind_drift_pct', 0.5):.1f}%",
            )
        else:
            st.info(
                "Marque os **Toques Confirmados** (com a data individual de cada praia na aba Observações), "
                "escolha **Copernicus Marine (~9 km)** e clique em **Baixar Grade 2D e Executar**."
            )

        click_options_reg = ["Definir Origem", "Marcar Toque Confirmado (IBAMA)", "Marcar Feição Sentinel-1 (SAR)"]
        st.session_state.map_click_mode = st.radio(
            "Ação ao clicar no mapa:",
            click_options_reg,
            index=click_options_reg.index(st.session_state.map_click_mode),
            horizontal=True,
            key="reg_click_radio",
        )

        center_lat, center_lon = float(st.session_state.lat), float(st.session_state.lon)
        if reg_res and reg_res.get("seed_points"):
            center_lat = float(sum(p[0] for p in reg_res["seed_points"]) / len(reg_res["seed_points"]))
            center_lon = float(sum(p[1] for p in reg_res["seed_points"]) / len(reg_res["seed_points"]))

        m = folium.Map(location=[center_lat, center_lon], zoom_start=int(st.session_state.map_zoom), tiles=None)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery",
            name="Satélite (Esri)",
        ).add_to(m)
        folium.TileLayer("OpenStreetMap", name="Mapa Base (OSM)").add_to(m)

        if land_geojson:
            folium.GeoJson(
                land_geojson,
                name="Linha de Costa (Máscara)",
                show=False,
                style_function=lambda _: {"color": "#94A3B8", "weight": 1.0, "fillOpacity": 0.03},
            ).add_to(m)

        if reg_res:
            back = reg_res.get("backward")
            if back and back.get("corridor_geojson"):
                folium.GeoJson(
                    back["corridor_geojson"],
                    name="1ª Modelagem Regressiva (Corredor)",
                    style_function=lambda _: {"color": "#166534", "weight": 1.5, "fillColor": "#65FF00", "fillOpacity": 0.62},
                    tooltip=f"1ª Modelagem Regressiva ({back['end_dt_utc'].strftime('%d/%m %H:%M UTC')} → {back['start_dt_utc'].strftime('%d/%m %H:%M UTC')})",
                ).add_to(m)
            if back and back.get("end_envelope_geojson"):
                folium.GeoJson(
                    back["end_envelope_geojson"],
                    name="Envelope Provável de Origem",
                    style_function=lambda _: {"color": "#15803D", "weight": 2.0, "dashArray": "5,5", "fillColor": "#22C55E", "fillOpacity": 0.30},
                    tooltip="Zona provável de origem estimada pela regressão",
                ).add_to(m)

            fwd = reg_res.get("forward")
            if fwd and fwd.get("corridor_geojson"):
                folium.GeoJson(
                    fwd["corridor_geojson"],
                    name="2ª Modelagem Progressiva (Corredor)",
                    style_function=lambda _: {"color": "#0F766E", "weight": 1.5, "fillColor": "#00F0D5", "fillOpacity": 0.58},
                    tooltip=f"2ª Modelagem Progressiva ({fwd['start_dt_utc'].strftime('%d/%m %H:%M UTC')} → {fwd['end_dt_utc'].strftime('%d/%m %H:%M UTC')})",
                ).add_to(m)

            if reg_res.get("alert_coast_geojson"):
                fg_alert = folium.FeatureGroup(name=f"Linha de Costa em Alerta ({reg_res['alert_coast_km']:.0f} km)", show=True)
                folium.GeoJson(
                    reg_res["alert_coast_geojson"],
                    style_function=lambda _: {"color": "#111827", "weight": 6.5, "opacity": 0.95},
                ).add_to(fg_alert)
                folium.GeoJson(
                    reg_res["alert_coast_geojson"],
                    style_function=lambda _: {"color": "#FACC15", "weight": 3.5, "opacity": 1.0},
                    tooltip=f"Linha de Costa em Alerta (~{reg_res['alert_coast_km']:.1f} km)",
                ).add_to(fg_alert)
                fg_alert.add_to(m)

            eo = reg_res.get("estimated_origin")
            if eo:
                folium.Marker(
                    [eo["lat"], eo["lon"]],
                    tooltip=f"Origem Estimada: {eo['lat']:.5f}, {eo['lon']:.5f} ({eo['dt_label']}) | {eo.get('method', '')}",
                    icon=folium.Icon(color="green", icon="crosshairs", prefix="fa"),
                ).add_to(m)

            la0, la1, lo0, lo1 = reg_res["grid_info"]["bbox"]
            folium.Polygon(
                locations=[[la0, lo0], [la0, lo1], [la1, lo1], [la1, lo0]],
                color="#94A3B8",
                weight=1.2,
                dash_array="4,4",
                fill=False,
                tooltip="Domínio da Grade 2D",
            ).add_to(folium.FeatureGroup(name="Domínio Grade 2D", show=False).add_to(m))

        _add_sentinel1_footprints(m, st.session_state.s1_passes)
        _add_ais_suspect_layers(m, st.session_state.ais_match_result, top_n=int(st.session_state.ais_top_plot))
        _add_observation_layers(m, st.session_state.obs_df)

        if st.session_state.reg_seed_source == "Coordenada Manual abaixo":
            folium.Marker(
                [st.session_state.lat, st.session_state.lon],
                tooltip=f"Ponto manual: {st.session_state.lat:.5f}, {st.session_state.lon:.5f}",
                icon=folium.Icon(color="orange", icon="map-pin", prefix="fa"),
            ).add_to(m)

        folium.LayerControl().add_to(m)
        map_state = st_folium(m, width=None, height=580, returned_objects=["last_clicked"], key="reg_map")

        if map_state and map_state.get("last_clicked"):
            click_lat = round(float(map_state["last_clicked"]["lat"]), 5)
            click_lon = round(float(map_state["last_clicked"]["lng"]), 5)
            click_key = f"REG:{st.session_state.map_click_mode}:{click_lat},{click_lon}"
            if click_key != st.session_state.last_click_key:
                st.session_state.last_click_key = click_key
                if st.session_state.map_click_mode == "Definir Origem":
                    st.session_state.lat = click_lat
                    st.session_state.lon = click_lon
                else:
                    is_sar = "Sentinel-1" in st.session_state.map_click_mode
                    ref_dt = datetime.combine(st.session_state.reg_date, st.session_state.reg_time)
                    new_row = pd.DataFrame([{
                        "tipo": OBS_SAR if is_sar else OBS_TOUCH,
                        "local": f"{'Feição SAR' if is_sar else 'Toque'} #{len(st.session_state.obs_df) + 1}",
                        "lat": click_lat, "lon": click_lon,
                        "data_hora": ref_dt.strftime("%d/%m/%Y %H:%M UTC"),
                        "observacao": "",
                    }])
                    _set_obs_base(pd.concat([st.session_state.obs_df, new_row], ignore_index=True))
                st.rerun()

    # ======================== ABA EXPORTAÇÃO SITUACIONAL ========================
    with tab_rexport:
        reg_res = st.session_state.reg_result
        if not reg_res:
            st.info("Execute a modelagem regional para visualizar os marcos diários e exportar o Mapa Situacional.")
        else:
            st.subheader("1. Mapa Situacional (PDF / PNG) e Camadas QGIS (GeoJSON)")
            ec1, ec2 = st.columns([2, 1])
            st.session_state.reg_title = ec1.text_input("Título do Mapa Situacional", value=st.session_state.reg_title)
            reg_basemap = ec2.selectbox("Mapa base", ["Satélite (Esri)", "Mapa Base (OSM)", "Sem Mapa Base (Vetor)"], index=0, key="reg_bm")

            rb1, rb2, rb3 = st.columns(3)
            rb1.download_button(
                "Baixar Camadas Situacionais (.geojson — QGIS)",
                data=regional_to_geojson_bytes(
                    reg_res, st.session_state.obs_df,
                    ais_match=st.session_state.ais_match_result,
                    top_ais=int(st.session_state.ais_top_plot),
                    s1_passes=st.session_state.s1_passes,
                ),
                file_name="simderiva_situacional_regional.geojson",
                mime="application/geo+json",
                use_container_width=True,
            )
            if rb2.button("Gerar Mapa Situacional (PNG)", use_container_width=True):
                with st.spinner("Renderizando Mapa Situacional em alta definição..."):
                    png_b, _ = render_situational_map_png(
                        reg_res, title=st.session_state.reg_title, basemap=reg_basemap,
                        land_geojson=land_geojson, observations_df=st.session_state.obs_df,
                        ais_match=st.session_state.ais_match_result,
                        top_ais=int(st.session_state.ais_top_plot), dpi=180,
                    )
                    st.session_state.reg_export_cache["png"] = png_b

            if rb3.button("Gerar Mapa Situacional (PDF A4)", type="primary", use_container_width=True):
                with st.spinner("Montando Mapa Situacional em PDF..."):
                    pdf_b = build_situational_pdf_bytes(
                        reg_res, title=st.session_state.reg_title, basemap=reg_basemap,
                        land_geojson=land_geojson, observations_df=st.session_state.obs_df,
                        ais_match=st.session_state.ais_match_result,
                        top_ais=int(st.session_state.ais_top_plot),
                    )
                    st.session_state.reg_export_cache["pdf"] = pdf_b

            rcache = st.session_state.reg_export_cache
            if rcache:
                dc1, dc2 = st.columns(2)
                if "png" in rcache:
                    dc1.download_button("Baixar Mapa Situacional (.png)", data=rcache["png"], file_name="simderiva_mapa_situacional.png", mime="image/png", use_container_width=True)
                if "pdf" in rcache:
                    dc2.download_button("Baixar Mapa Situacional (.pdf)", data=rcache["pdf"], file_name="simderiva_mapa_situacional.pdf", mime="application/pdf", use_container_width=True)

            st.divider()
            st.subheader("2. Síntese para Despacho (CISMAR / Capitania / CENSIPAM / Sentinel-1)")
            eo = reg_res.get("estimated_origin")
            if eo and eo.get("copernicus_browser_url"):
                st.link_button(
                    "Abrir Origem Estimada no Copernicus Browser (Buscar Radar Sentinel-1 SAR)",
                    url=eo["copernicus_browser_url"],
                    use_container_width=True,
                )

            eo_txt = (
                f"- Origem provável estimada (regressiva): {eo['dt_label']} | Lat/Lon: ({eo['lat']:.6f}; {eo['lon']:.6f})\n"
                f"  Método: {eo.get('method', '-')}\n"
                if eo
                else "- Origem estimada: não executada (modo somente progressivo).\n"
            )
            ais_m = st.session_state.ais_match_result
            ais_txt = ""
            if ais_m and ais_m.get("summary_df") is not None and not ais_m["summary_df"].empty:
                top_r = ais_m["summary_df"].iloc[0]
                ais_txt = (
                    f"- Cruzamento AIS offline: {ais_m['n_suspects']} embarcação(ões) no raio | "
                    f"Mais próxima: {top_r['Embarcação']} (MMSI {top_r['MMSI']}) a {top_r['Dist. Mín. Nuvem (km)']:.1f} km em {top_r['Encontro (UTC)']} UTC\n"
                )
            s1_txt = (
                f"- Passagens Sentinel-1 IW_GRD mapeadas: {len(st.session_state.s1_passes)} "
                f"({sum(1 for p in st.session_state.s1_passes if p['cobre_corredor'] or p['cobre_origem'])} cobrindo corredor/origem)\n"
                if st.session_state.s1_passes
                else ""
            )
            dispatch_text = (
                f"TRIAGEM EXPEDITA DE DERIVA — SIMDERIVA (IBAMA)\n"
                f"- Referência: {reg_res['ref_dt_utc'].strftime('%d/%m/%Y %H:%M UTC')} | Modo: {reg_res['mode']}\n"
                f"- Parâmetros: Vento {reg_res.get('wind_drift_pct', 0.5):.1f}% | Janela de encalhe: {reg_res.get('beaching_window_h', 0):.0f}h\n"
                f"{eo_txt}"
                f"{ais_txt}"
                f"{s1_txt}"
                f"- Extensão estimada da Linha de Costa em Alerta: {reg_res['alert_coast_km']:.1f} km\n"
                f"- Fonte de correntes: {reg_res['grid_info'].get('curr_source', 'Open-Meteo Marine')}\n"
                f"- Anexo recomendado para cruzamento AIS/SISTRAM/Sentinel-1: simderiva_situacional_regional.geojson"
            )
            st.code(dispatch_text, language="text")

            if reg_res.get("backward") is not None and not reg_res["backward"]["daily_df"].empty:
                st.subheader("Marcos Diários — 1ª Modelagem Regressiva")
                st.dataframe(reg_res["backward"]["daily_df"], use_container_width=True, hide_index=True)

            if reg_res.get("forward") is not None and not reg_res["forward"]["daily_df"].empty:
                st.subheader("Marcos Diários — 2ª Modelagem Progressiva")
                st.dataframe(reg_res["forward"]["daily_df"], use_container_width=True, hide_index=True)
