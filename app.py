import json
from pathlib import Path
from typing import Any, Dict, Optional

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
from core.physics import SimulationConfig, run_simulation

st.set_page_config(
    page_title="SimDeriva — Simulador de Deriva de Óleo",
    page_icon="🛢️",
    layout="wide",
)


def _init_state():
    base_df = default_profile_df()
    defaults = {
        "lat": -23.88333,
        "lon": -45.46667,
        "last_click_key": None,
        "scenario_name": "Novo Cenário",
        "oil_name": "Óleo Combustível Marítimo (Bunker / MF-380)",
        "discharge_mode": "Contínuo",
        "volume_m3": 350.0,
        "leak_rate_m3_h": 35.0,
        "discharge_duration_h": 10.0,
        "sim_hours": 14,
        "n_particles": 1000,
        "seed": 2027,
        "wind_factor_pct": 3.0,
        "deflection_deg": 5.0,
        "diffusivity": 6.0,
        "profile_base_df": base_df.copy(),
        "profile_df": base_df.copy(),
        "profile_editor_ver": 0,
        "sim_result": None,
        "metocean_msg": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _set_profile_base(df: pd.DataFrame):
    """Atualiza a tabela-base e força remonte limpo do st.data_editor."""
    clean = df.copy().reset_index(drop=True)
    st.session_state.profile_base_df = clean
    st.session_state.profile_df = clean.copy()
    st.session_state.profile_editor_ver += 1


def _load_optional_local_geojson(filename: str) -> Optional[Dict[str, Any]]:
    path = Path("data") / filename
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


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


def _add_paposs_layers(m: folium.Map, paposs_geojson: Dict[str, Any]):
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

    for feat in paposs_geojson.get("features", []):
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
                location=[lat, lon],
                radius=6,
                color=st_cfg["color"],
                fill=True,
                fill_color=st_cfg["fillColor"],
                fill_opacity=0.85,
                tooltip=rotulo,
            ).add_to(groups[cat])
        elif gtype == "MultiPoint":
            for coord in geom.get("coordinates", []):
                lon, lat = coord[:2]
                folium.CircleMarker(
                    location=[lat, lon],
                    radius=6,
                    color=st_cfg["color"],
                    fill=True,
                    fill_color=st_cfg["fillColor"],
                    fill_opacity=0.85,
                    tooltip=rotulo,
                ).add_to(groups[cat])
        else:
            folium.GeoJson(
                {"type": "Feature", "properties": {"rotulo": rotulo}, "geometry": geom},
                style_function=lambda _, s=st_cfg: s,
                tooltip=rotulo,
            ).add_to(groups[cat])

    for fg in groups.values():
        fg.add_to(m)


def _current_scenario_dict() -> Dict[str, Any]:
    return {
        "scenario_name": st.session_state.scenario_name,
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
    }


def _apply_scenario_dict(data: Dict[str, Any]):
    scalar_keys = [
        "scenario_name",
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
    if "profile" in data and isinstance(data["profile"], list):
        _set_profile_base(pd.DataFrame(data["profile"]))
    st.session_state.sim_result = None


_init_state()

st.title("SimDeriva")
st.caption(
    "Simulador de deriva de óleo no mar para triagem rápida, apoio à primeira resposta "
    "e planejamento de simulados (motor lagrangiano 2D determinístico)."
)

# ======================== SIDEBAR ========================
with st.sidebar:
    st.header("1. Cenário")
    st.session_state.scenario_name = st.text_input("Nome do cenário", value=st.session_state.scenario_name)

    uploaded_scenario = st.file_uploader("Carregar cenário salvo (.json)", type=["json"], key="upl_scen")
    if uploaded_scenario is not None and st.button("Aplicar cenário carregado", use_container_width=True):
        try:
            _apply_scenario_dict(json.loads(uploaded_scenario.read().decode("utf-8")))
            st.success("Cenário carregado.")
            st.rerun()
        except Exception as e:
            st.error(f"Erro ao ler cenário: {e}")

    st.divider()
    st.header("2. Ponto do Vazamento")
    st.caption("Clique diretamente no mapa ou informe em graus decimais (WGS84).")
    c1, c2 = st.columns(2)
    lat_in = c1.number_input("Latitude", value=float(st.session_state.lat), format="%.5f", step=0.005)
    lon_in = c2.number_input("Longitude", value=float(st.session_state.lon), format="%.5f", step=0.005)
    st.session_state.lat = lat_in
    st.session_state.lon = lon_in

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
        st.session_state.wind_factor_pct = st.slider("Arraste pelo vento (%)", 1.0, 5.0, float(st.session_state.wind_factor_pct), 0.1)
        st.session_state.deflection_deg = st.slider("Deflexão Coriolis/Ekman (°)", 0.0, 25.0, float(st.session_state.deflection_deg), 1.0)
        st.session_state.diffusivity = st.slider("Difusividade turbulenta (m²/s)", 1.0, 25.0, float(st.session_state.diffusivity), 1.0)
        st.session_state.seed = st.number_input("Seed (reprodutibilidade)", min_value=1, value=int(st.session_state.seed), step=1)

    st.divider()
    st.header("4. Camadas Geográficas (Opcional)")
    land_upload = st.file_uploader("Linha de costa / polígonos de terra (.geojson)", type=["geojson", "json"], key="upl_land")
    sens_upload = st.file_uploader("Áreas sensíveis / Cartas SAO (.geojson)", type=["geojson", "json"], key="upl_sens")

    land_geojson = (
        json.loads(land_upload.read().decode("utf-8"))
        if land_upload is not None
        else _load_optional_local_geojson("costa.geojson")
    )
    sens_geojson = (
        json.loads(sens_upload.read().decode("utf-8"))
        if sens_upload is not None
        else _load_optional_local_geojson("areas_sensiveis.geojson")
    )
    paposs_geojson = _load_optional_local_geojson("poligonal_paposs_oficial.geojson")

    if land_geojson:
        st.caption("Linha de costa ativa: detecção de encalhe habilitada.")
    else:
        st.caption("Sem linha de costa carregada: simulação em águas abertas.")

    if paposs_geojson:
        st.caption("Poligonal oficial do PAPOSS carregada (13 camadas).")

    run_clicked = st.button("Executar Simulação", type="primary", use_container_width=True)

# ======================== ABAS (ordem visual preservada) ========================
tab_map, tab_profile, tab_charts, tab_export = st.tabs(
    ["Mapa e Evolução", "Forçantes e Recolhimento", "Balanço de Massa e ETAs", "Exportar / Verdade de Campo"]
)

# Avalia tab_profile antes da execução para capturar qualquer edição imediatamente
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

# ======================== EXECUÇÃO ========================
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

# ======================== MAPA ========================
with tab_map:
    result = st.session_state.sim_result
    selected_hour = 0
    if result:
        max_h = max(result["snapshots"].keys())
        selected_hour = st.slider("Inspecionar instante da simulação (T+h)", 0, max_h, min(5, max_h))
        snap = result["snapshots"][selected_hour]

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Área da Mancha", f"{snap['area_km2']:.3f} km²", f"{snap['area_ha']:.1f} ha")
        m2.metric("Óleo no Mar", f"{snap['vol_mar_m3']:.1f} m³")
        m3.metric("Vol. Emulsionado", f"{snap['vol_emulsionado_m3']:.1f} m³")
        m4.metric("Encalhado", f"{snap['vol_encalhado_m3']:.1f} m³")
        m5.metric("Evaporado", f"{snap['vol_evaporado_m3']:.1f} m³")
        m6.metric("Dist. Centróide", f"{snap['dist_km']:.2f} km")
    else:
        st.info("Clique no mapa para definir o ponto de origem, ajuste os parâmetros e clique em **Executar Simulação**.")

    m = folium.Map(location=[st.session_state.lat, st.session_state.lon], zoom_start=12, tiles=None)
    folium.TileLayer("OpenStreetMap", name="Mapa Base (OSM)").add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satélite (Esri)",
    ).add_to(m)

    if land_geojson:
        folium.GeoJson(
            land_geojson,
            name="Linha de Costa (Máscara)",
            style_function=lambda _: {"color": "#2563EB", "weight": 1.2, "fillOpacity": 0.05},
        ).add_to(m)

    if sens_geojson:
        folium.GeoJson(
            sens_geojson,
            name="Áreas Sensíveis (SAO)",
            style_function=lambda _: {"color": "#DC2626", "weight": 2.0, "fillColor": "#EF4444", "fillOpacity": 0.25},
        ).add_to(m)

    if paposs_geojson:
        _add_paposs_layers(m, paposs_geojson)

    folium.Marker(
        [st.session_state.lat, st.session_state.lon],
        tooltip=f"Origem: {st.session_state.lat:.5f}, {st.session_state.lon:.5f}",
        icon=folium.Icon(color="red", icon="tint", prefix="fa"),
    ).add_to(m)

    if result:
        snap = result["snapshots"][selected_hour]
        if len(result["centroid_track"]) > 1:
            folium.PolyLine(
                result["centroid_track"][: selected_hour + 1],
                color="#F59E0B",
                weight=3,
                dash_array="6,6",
                tooltip="Trajetória do centróide",
            ).add_to(m)

        if snap["slick_geojson"]:
            folium.GeoJson(
                snap["slick_geojson"],
                name=f"Mancha T+{selected_hour}h",
                style_function=lambda _: {
                    "color": "#111827",
                    "weight": 1.5,
                    "fillColor": oil_spec.color_hex,
                    "fillOpacity": 0.60,
                },
                tooltip=(
                    f"T+{selected_hour}h | Área: {snap['area_km2']:.3f} km² | "
                    f"No mar: {snap['vol_mar_m3']:.1f} m³ | Emulsão: {snap['vol_emulsionado_m3']:.1f} m³"
                ),
            ).add_to(m)

        for pt in snap["beached_points"]:
            folium.CircleMarker(
                location=pt,
                radius=3,
                color="#B91C1C",
                fill=True,
                fill_opacity=0.9,
                tooltip="Óleo encalhado na costa",
            ).add_to(m)

    folium.LayerControl().add_to(m)
    map_state = st_folium(m, width=None, height=560, returned_objects=["last_clicked"])

    if map_state and map_state.get("last_clicked"):
        click_lat = round(float(map_state["last_clicked"]["lat"]), 5)
        click_lon = round(float(map_state["last_clicked"]["lng"]), 5)
        click_key = f"{click_lat},{click_lon}"
        if click_key != st.session_state.last_click_key:
            st.session_state.last_click_key = click_key
            st.session_state.lat = click_lat
            st.session_state.lon = click_lon
            st.rerun()

# ======================== GRÁFICOS E ETAs ========================
with tab_charts:
    result = st.session_state.sim_result
    if not result:
        st.info("Execute a simulação para visualizar o balanço de massa e a tabela de marcos.")
    else:
        df_sum = result["summary_df"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_sum["Hora (T+h)"], y=df_sum["No Mar (m³)"], stackgroup="one", name="Óleo no Mar (m³)"))
        fig.add_trace(go.Scatter(x=df_sum["Hora (T+h)"], y=df_sum["Encalhado (m³)"], stackgroup="one", name="Encalhado (m³)"))
        fig.add_trace(go.Scatter(x=df_sum["Hora (T+h)"], y=df_sum["Evaporado (m³)"], stackgroup="one", name="Evaporado (m³)"))
        fig.add_trace(go.Scatter(x=df_sum["Hora (T+h)"], y=df_sum["Recolhido (m³)"], stackgroup="one", name="Recolhido (m³)"))
        fig.add_trace(
            go.Scatter(
                x=df_sum["Hora (T+h)"],
                y=df_sum["Emulsionado Total (m³)"],
                mode="lines+markers",
                line=dict(color="#111827", width=2.5, dash="dot"),
                name="Volume Emulsionado a Bombear (m³)",
            )
        )
        fig.update_layout(
            title="Balanço de Massa Horário e Volume Emulsionado",
            xaxis_title="Tempo (T+h)",
            yaxis_title="Volume (m³)",
            hovermode="x unified",
            height=420,
        )
        st.plotly_chart(fig, use_container_width=True)

        if result["etas"]:
            st.subheader("Tempo Estimado de Chegada (ETA) em Áreas Sensíveis")
            st.dataframe(pd.DataFrame(result["etas"]), use_container_width=True, hide_index=True)

        st.subheader("Tabela de Marcos Horários")
        st.dataframe(df_sum, use_container_width=True, hide_index=True)

# ======================== EXPORTAÇÃO ========================
with tab_export:
    st.subheader("Salvar Cenário e Exportar Resultados")
    scen_json = json.dumps(_current_scenario_dict(), ensure_ascii=False, indent=2).encode("utf-8")
    st.download_button(
        "Salvar Configuração do Cenário (.json)",
        data=scen_json,
        file_name="simderiva_cenario.json",
        mime="application/json",
        use_container_width=True,
    )

    result = st.session_state.sim_result
    if result:
        e1, e2, e3 = st.columns(3)
        e1.download_button(
            "Baixar Manchas (.geojson — QGIS)",
            data=to_geojson_bytes(result, st.session_state.lat, st.session_state.lon),
            file_name="simderiva_manchas.geojson",
            mime="application/geo+json",
            use_container_width=True,
        )
        e2.download_button(
            "Baixar Manchas (.kml — Google Earth)",
            data=to_kml_bytes(result, st.session_state.lat, st.session_state.lon, st.session_state.oil_name),
            file_name="simderiva_manchas.kml",
            mime="application/vnd.google-earth.kml+xml",
            use_container_width=True,
        )
        e3.download_button(
            "Baixar Tabela de Marcos (.csv)",
            data=to_csv_bytes(result["summary_df"]),
            file_name="simderiva_marcos.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.divider()
        st.download_button(
            "Exportar Pacote Verdade de Campo (.json — p/ futuro portal SimCell/ICS-201)",
            data=to_field_truth_package_bytes(
                _current_scenario_dict(), result, st.session_state.lat, st.session_state.lon
            ),
            file_name="simderiva_verdade_campo.json",
            mime="application/json",
            type="primary",
            use_container_width=True,
        )
    else:
        st.caption("Execute uma simulação para liberar as exportações geográficas e o pacote de verdade de campo.")
