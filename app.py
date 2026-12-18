import io
import json
from datetime import date, datetime, time, timedelta
from typing import Any, Dict, List, Optional, Tuple

import folium
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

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
    RegionalConfig,
    build_situational_pdf_bytes,
    regional_to_geojson_bytes,
    render_situational_map_png,
    run_regional_analysis,
)

st.set_page_config(
    page_title="SimDeriva — Simulador de Deriva de Óleo",
    page_icon="🛢️",
    layout="wide",
)

OBS_COLUMNS = ["tipo", "local", "lat", "lon", "data_hora", "observacao"]

MODE_PORT = "Plano de Área (Escala Portuária / Simulado)"
MODE_REGIONAL = "Regional / Manchas Órfãs (Regressivo & Multi-Dias)"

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
        # Estado do Modo Regional (Etapa 2)
        "reg_mode": "Encadeado (Regressivo → Progressivo)",
        "reg_date": date.today(),
        "reg_time": time(12, 0),
        "reg_back_days": 10,
        "reg_fwd_days": 4,
        "reg_seed_source": "Toques Confirmados (aba Observações)",
        "reg_include_sar_fwd": True,
        "reg_grid_size": 5,
        "reg_grid_pad": 2.5,
        "reg_alert_km": 18.0,
        "reg_n_particles": 600,
        "reg_wind_pct": 3.0,
        "reg_deflection": 15.0,
        "reg_diffusivity": 18.0,
        "reg_title": f"MAPA SITUACIONAL IBAMA {date.today().strftime('%d/%m/%Y')}",
        "reg_result": None,
        "reg_export_cache": {},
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


def _extract_obs_points(obs_df: pd.DataFrame, only_sar: bool = False, only_touch: bool = False) -> List[Tuple[float, float]]:
    if obs_df is None or obs_df.empty:
        return []
    valid = obs_df.dropna(subset=["lat", "lon"])
    pts: List[Tuple[float, float]] = []
    for _, r in valid.iterrows():
        tipo = str(r.get("tipo") or OBS_TOUCH)
        is_sar = ("Sentinel" in tipo) or ("SAR" in tipo)
        if only_sar and not is_sar:
            continue
        if only_touch and is_sar:
            continue
        pts.append((float(r["lat"]), float(r["lon"])))
    return pts


def _render_observations_tab():
    st.subheader("Pontos Situacionais — Toques Confirmados e Detecções Sentinel-1 (SAR)")
    st.caption(
        "Cadastre ocorrências de campo (losango vermelho) e feições suspeitas em radar Sentinel-1 (estrela vermelha). "
        "No Modo Regional, estes pontos alimentam diretamente a modelagem regressiva (busca de origem) e progressiva."
    )

    oc1, oc2 = st.columns([2, 1])
    obs_upload = oc1.file_uploader(
        "Importar pontos de campo / SAR (.csv ou .geojson)",
        type=["csv", "geojson", "json"],
        key="upl_obs",
    )
    if obs_upload is not None and oc1.button("Adicionar pontos importados à tabela", use_container_width=True):
        try:
            
