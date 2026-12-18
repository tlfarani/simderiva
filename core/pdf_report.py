import io
import json
import math
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from fpdf import FPDF
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon as MplPolygon, Rectangle
from PIL import Image
from shapely.geometry import shape

ORIGIN_SHIFT = 20037508.342789244
TILE_SIZE = 256
MAP_ASPECT = 2.0        # Quadro do mapa 2:1 (ex.: 270 mm x 135 mm em A4 paisagem)
PAPER_MAP_W_M = 0.270   # Largura física do mapa no PDF A4 paisagem (metros)

OBS_TOUCH = "Toque Confirmado (IBAMA)"
OBS_SAR = "Feição Suspeita (Sentinel-1)"

TILE_URLS = {
    "Satélite (Esri)": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    "Mapa Base (OSM)": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
}

HEADERS = {"User-Agent": "SimDeriva-IBAMA/1.0 (https://github.com/tlfarani/simderiva)"}

_TILE_CACHE: Dict[Tuple[str, int, int, int], Optional[Image.Image]] = {}


@dataclass
class ReportOptions:
    scenario_name: str = "Simulação de Deriva"
    oil_name: str = "Óleo Combustível Marítimo"
    t0_dt: Optional[datetime] = None
    is_exercise: bool = True
    header_subtitle: str = "Boletim de Monitoramento / Projeção de Deriva — SimDeriva"
    framing_mode: str = "Visão Geral Fixa"  # "Visão Geral Fixa" | "Zoom Tático" | "Mapa Duplo"
    basemap: str = "Satélite (Esri)"        # "Satélite (Esri)" | "Mapa Base (OSM)" | "Sem Mapa Base (Vetor)"
    dpi: int = 180
    plan_label: str = "Poligonal do Plano"
    poligonal_style: str = "paposs_anexos"  # "paposs_anexos" | "generic"


def _lon_to_mx(lon: float) -> float:
    return float(lon) * ORIGIN_SHIFT / 180.0


def _lat_to_my(lat: float) -> float:
    lat_c = max(-85.0511, min(85.0511, float(lat)))
    rad = math.radians(lat_c)
    return math.log(math.tan(math.pi / 4.0 + rad / 2.0)) * ORIGIN_SHIFT / math.pi


def _mx_to_lon(mx: float) -> float:
    return float(mx) * 180.0 / ORIGIN_SHIFT


def _my_to_lat(my: float) -> float:
    return math.degrees(2.0 * math.atan(math.exp(float(my) * math.pi / ORIGIN_SHIFT)) - math.pi / 2.0)


def format_hour_label(t0_dt: Optional[datetime], h_val: float) -> str:
    h_str = f"T+{int(h_val)}h" if float(h_val).is_integer() else f"T+{h_val:g}h"
    if t0_dt is None:
        return h_str
    dt = t0_dt + timedelta(hours=float(h_val))
    return f"{dt.strftime('%d/%m/%Y %H:%M')} ({h_str})"


def format_file_stamp(t0_dt: Optional[datetime], h_int: int) -> str:
    if t0_dt is None:
        return f"T+{h_int:02d}h"
    dt = t0_dt + timedelta(hours=int(h_int))
    return f"T+{h_int:02d}h_{dt.strftime('%Y%m%d_%Hh%M')}"


def _clean_observations(observations_df: Optional[pd.DataFrame]) -> List[Dict[str, Any]]:
    if observations_df is None or len(observations_df) == 0:
        return []
    rows: List[Dict[str, Any]] = []
    for _, r in observations_df.iterrows():
        try:
            lat = float(r.get("lat"))
            lon = float(r.get("lon"))
            if math.isnan(lat) or math.isnan(lon):
                continue
        except (TypeError, ValueError):
            continue
        rows.append(
            {
                "tipo": str(r.get("tipo") or OBS_TOUCH).strip(),
                "local": str(r.get("local") or "").strip(),
                "lat": lat,
                "lon": lon,
                "data_hora": str(r.get("data_hora") or "").strip(),
                "observacao": str(r.get("observacao") or "").strip(),
            }
        )
    return rows


def _reached_areas_up_to(etas: List[Dict[str, Any]], h_int: int, t0_dt: Optional[datetime]) -> List[Dict[str, Any]]:
    reached = []
    for item in etas or []:
        raw_eta = item.get("ETA (T+h)")
        if raw_eta is None or (isinstance(raw_eta, str) and "Não" in raw_eta):
            continue
        try:
            eta_f = float(str(raw_eta).replace(",", "."))
        except ValueError:
            continue
        if eta_f <= float(h_int) + 1e-6:
            reached.append(
                {
                    "area": str(item.get("Área Sensível", "-")),
                    "isl": str(item.get("ISL", "-")),
                    "eta_h": eta_f,
                    "eta_label": format_hour_label(t0_dt, eta_f),
                }
            )
    reached.sort(key=lambda r: r["eta_h"])
    return reached


def _coords_from_geojson_geom(geom: Optional[Dict[str, Any]]) -> List[Tuple[float, float]]:
    if not geom:
        return []
    pts: List[Tuple[float, float]] = []

    def _walk(obj):
        if not isinstance(obj, list) or not obj:
            return
        if isinstance(obj[0], (int, float)) and len(obj) >= 2:
            pts.append((float(obj[0]), float(obj[1])))
        else:
            for item in obj:
                _walk(item)

    if geom.get("type") == "GeometryCollection":
        for g in geom.get("geometries", []):
            pts.extend(_coords_from_geojson_geom(g))
    else:
        _walk(geom.get("coordinates", []))
    return pts


def _fit_bounds_to_aspect(
    mx_min: float,
    mx_max: float,
    my_min: float,
    my_max: float,
    aspect: float = MAP_ASPECT,
    min_ground_w_m: float = 4000.0,
    pad_frac: float = 0.18,
) -> Tuple[float, float, float, float]:
    cx = 0.5 * (mx_min + mx_max)
    cy = 0.5 * (my_min + my_max)
    lat_c = _my_to_lat(cy)
    cos_lat = max(math.cos(math.radians(lat_c)), 0.15)

    w = max((mx_max - mx_min) * (1.0 + 2.0 * pad_frac), min_ground_w_m / cos_lat)
    h = max((my_max - my_min) * (1.0 + 2.0 * pad_frac), (min_ground_w_m / aspect) / cos_lat)

    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect

    return (cx - 0.5 * w, cx + 0.5 * w, cy - 0.5 * h, cy + 0.5 * h)


def compute_overview_bounds(
    result: Dict[str, Any],
    origin_lat: float,
    origin_lon: float,
    observations_df: Optional[pd.DataFrame] = None,
) -> Tuple[float, float, float, float]:
    mxs = [_lon_to_mx(origin_lon)]
    mys = [_lat_to_my(origin_lat)]

    for pt in result.get("centroid_track", []):
        if len(pt) >= 2:
            mys.append(_lat_to_my(pt[0]))
            mxs.append(_lon_to_mx(pt[1]))

    for snap in result.get("snapshots", {}).values():
        for lon, lat in _coords_from_geojson_geom(snap.get("slick_geojson")):
            mxs.append(_lon_to_mx(lon))
            mys.append(_lat_to_my(lat))
        for lat, lon in snap.get("beached_points", []):
            mxs.append(_lon_to_mx(lon))
            mys.append(_lat_to_my(lat))

    for obs in _clean_observations(observations_df):
        mxs.append(_lon_to_mx(obs["lon"]))
        mys.append(_lat_to_my(obs["lat"]))

    return _fit_bounds_to_aspect(
        min(mxs), max(mxs), min(mys), max(mys),
        aspect=MAP_ASPECT, min_ground_w_m=6000.0, pad_frac=0.16,
    )


def compute_tactical_bounds(
    snap: Dict[str, Any],
    origin_lat: float,
    origin_lon: float,
    overview_bounds: Tuple[float, float, float, float],
) -> Tuple[float, float, float, float]:
    mxs: List[float] = []
    mys: List[float] = []

    for lon, lat in _coords_from_geojson_geom(snap.get("slick_geojson")):
        mxs.append(_lon_to_mx(lon))
        mys.append(_lat_to_my(lat))
    for lat, lon in snap.get("beached_points", []):
        mxs.append(_lon_to_mx(lon))
        mys.append(_lat_to_my(lat))

    if len(mxs) < 2:
        ox, oy = _lon_to_mx(origin_lon), _lat_to_my(origin_lat)
        return _fit_bounds_to_aspect(ox, ox, oy, oy, aspect=MAP_ASPECT, min_ground_w_m=3800.0, pad_frac=0.22)

    bounds = _fit_bounds_to_aspect(
        min(mxs), max(mxs), min(mys), max(mys),
        aspect=MAP_ASPECT, min_ground_w_m=3800.0, pad_frac=0.22,
    )
    if (bounds[1] - bounds[0]) >= (overview_bounds[1] - overview_bounds[0]) * 0.98:
        return overview_bounds
    return bounds


def _deg2num(lat_deg: float, lon_deg: float, zoom: int) -> Tuple[int, int]:
    lat_rad = math.radians(max(-85.0511, min(85.0511, lat_deg)))
    n = 2.0 ** zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def _tile_bounds_mercator(x: int, y: int, z: int) -> Tuple[float, float, float, float]:
    n = 2.0 ** z
    tile_span = (2.0 * ORIGIN_SHIFT) / n
    mx_min = -ORIGIN_SHIFT + x * tile_span
    mx_max = mx_min + tile_span
    my_max = ORIGIN_SHIFT - y * tile_span
    my_min = my_max - tile_span
    return mx_min, mx_max, my_min, my_max


def _choose_zoom(mx_min: float, mx_max: float, target_tiles_x: float = 5.0) -> int:
    span_m = max(100.0, mx_max - mx_min)
    z = int(round(math.log2((2.0 * ORIGIN_SHIFT * target_tiles_x) / span_m)))
    return max(4, min(15, z))


def _fetch_single_tile(provider: str, z: int, x: int, y: int) -> Optional[Image.Image]:
    key = (provider, z, x, y)
    if key in _TILE_CACHE:
        return _TILE_CACHE[key]

    url_tpl = TILE_URLS.get(provider)
    if not url_tpl:
        return None
    url = url_tpl.format(z=z, x=x, y=y)
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        _TILE_CACHE[key] = img
        return img
    except Exception:
        _TILE_CACHE[key] = None
        return None


def _get_basemap_image(
    bounds: Tuple[float, float, float, float],
    provider: str,
    target_tiles_x: float = 5.0,
) -> Optional[Tuple[np.ndarray, List[float]]]:
    if provider not in TILE_URLS:
        return None

    mx_min, mx_max, my_min, my_max = bounds
    lon_min, lon_max = _mx_to_lon(mx_min), _mx_to_lon(mx_max)
    lat_min, lat_max = _my_to_lat(my_min), _my_to_lat(my_max)

    z = _choose_zoom(mx_min, mx_max, target_tiles_x=target_tiles_x)
    x0, y0 = _deg2num(lat_max, lon_min, z)
    x1, y1 = _deg2num(lat_min, lon_max, z)

    while (x1 - x0 + 1) * (y1 - y0 + 1) > 36 and z > 4:
        z -= 1
        x0, y0 = _deg2num(lat_max, lon_min, z)
        x1, y1 = _deg2num(lat_min, lon_max, z)

    max_idx = (1 << z) - 1
    x0, x1 = max(0, x0), min(max_idx, x1)
    y0, y1 = max(0, y0), min(max_idx, y1)

    coords = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
    with ThreadPoolExecutor(max_workers=6) as ex:
        imgs = list(ex.map(lambda xy: _fetch_single_tile(provider, z, xy[0], xy[1]), coords))

    if not any(im is not None for im in imgs):
        return None

    nx = x1 - x0 + 1
    ny = y1 - y0 + 1
    canvas = Image.new("RGB", (nx * TILE_SIZE, ny * TILE_SIZE), (18, 52, 78))
    for (x, y), im in zip(coords, imgs):
        if im is not None:
            canvas.paste(im, ((x - x0) * TILE_SIZE, (y - y0) * TILE_SIZE))

    tl_mx_min, _, _, tl_my_max = _tile_bounds_mercator(x0, y0, z)
    _, br_mx_max, br_my_min, _ = _tile_bounds_mercator(x1, y1, z)
    return np.asarray(canvas), [tl_mx_min, br_mx_max, br_my_min, tl_my_max]


def _plot_shapely_geom(ax, geom, facecolor="none", edgecolor="#111827", linewidth=1.0, alpha=1.0, linestyle="-", zorder=3):
    if geom is None or geom.is_empty:
        return
    gtype = geom.geom_type
    if gtype == "Polygon":
        xs = [_lon_to_mx(c[0]) for c in geom.exterior.coords]
        ys = [_lat_to_my(c[1]) for c in geom.exterior.coords]
        patch = MplPolygon(
            np.column_stack([xs, ys]),
            closed=True,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
            alpha=alpha,
            linestyle=linestyle,
            zorder=zorder,
        )
        ax.add_patch(patch)
    elif gtype in ("MultiPolygon", "GeometryCollection"):
        for sub in geom.geoms:
            _plot_shapely_geom(
                ax, sub, facecolor=facecolor, edgecolor=edgecolor,
                linewidth=linewidth, alpha=alpha, linestyle=linestyle, zorder=zorder,
            )
    elif gtype == "LineString":
        xs = [_lon_to_mx(c[0]) for c in geom.coords]
        ys = [_lat_to_my(c[1]) for c in geom.coords]
        ax.plot(xs, ys, color=edgecolor, linewidth=linewidth, alpha=alpha, linestyle=linestyle, zorder=zorder)
    elif gtype == "MultiLineString":
        for sub in geom.geoms:
            _plot_shapely_geom(ax, sub, edgecolor=edgecolor, linewidth=linewidth, alpha=alpha, linestyle=linestyle, zorder=zorder)
    elif gtype == "Point":
        ax.scatter(
            [_lon_to_mx(geom.x)], [_lat_to_my(geom.y)],
            s=30, facecolor=facecolor if facecolor != "none" else edgecolor,
            edgecolor=edgecolor, linewidth=linewidth, alpha=alpha, zorder=zorder,
        )
    elif gtype == "MultiPoint":
        xs = [_lon_to_mx(p.x) for p in geom.geoms]
        ys = [_lat_to_my(p.y) for p in geom.geoms]
        ax.scatter(
            xs, ys, s=30, facecolor=facecolor if facecolor != "none" else edgecolor,
            edgecolor=edgecolor, linewidth=linewidth, alpha=alpha, zorder=zorder,
        )


def _plot_geojson_fc(ax, fc: Optional[Dict[str, Any]], **kwargs):
    if not fc:
        return
    feats = fc.get("features", []) if fc.get("type") == "FeatureCollection" else [fc]
    for feat in feats:
        raw_g = feat.get("geometry") if isinstance(feat, dict) and "geometry" in feat else feat
        if not raw_g:
            continue
        try:
            _plot_shapely_geom(ax, shape(raw_g), **kwargs)
        except Exception:
            continue


def _plot_poligonal_layers_mpl(
    ax,
    poligonal_geojson: Optional[Dict[str, Any]],
    poligonal_style: str = "paposs_anexos",
    is_inset: bool = False,
):
    if not poligonal_geojson:
        return
    if poligonal_style != "paposs_anexos":
        _plot_geojson_fc(
            ax,
            poligonal_geojson,
            facecolor="none",
            edgecolor="#DC2626",
            linewidth=1.4 if not is_inset else 0.7,
            linestyle="--",
            alpha=0.9,
            zorder=4,
        )
        return

    for feat in poligonal_geojson.get("features", []):
        raw_g = feat.get("geometry")
        if not raw_g:
            continue
        camada = str((feat.get("properties") or {}).get("camada_origem", ""))
        if any(camada.startswith(p) for p in ("AnexoIX", "AnexoX", "AnexoXI", "AnexoXII", "AnexoXIII")):
            continue
        try:
            g = shape(raw_g)
        except Exception:
            continue

        if camada.startswith("AnexoVIII"):
            _plot_shapely_geom(ax, g, facecolor="#8B5CF6", edgecolor="#7C3AED", linewidth=0.9 if not is_inset else 0.5, alpha=0.22, zorder=3)
        elif camada.startswith("AnexoVII"):
            _plot_shapely_geom(ax, g, facecolor="none", edgecolor="#DC2626", linewidth=1.4 if not is_inset else 0.7, linestyle="--", alpha=0.9, zorder=4)
        elif any(camada.startswith(p) for p in ("AnexoII", "AnexoIII", "AnexoIV", "AnexoV")):
            if not is_inset:
                _plot_shapely_geom(ax, g, facecolor="#38BDF8", edgecolor="#0284C7", linewidth=0.9, alpha=0.22, zorder=3)
        elif camada.startswith("AnexoVI") or camada.startswith("AnexoI"):
            if not is_inset:
                _plot_shapely_geom(ax, g, facecolor="#F59E0B", edgecolor="#B45309", linewidth=1.0, alpha=0.55, zorder=4)


def _plot_observations_mpl(ax, obs_rows: List[Dict[str, Any]], is_inset: bool = False):
    """Desenha Toques Confirmados (losango vermelho) e Feições Sentinel-1 (estrela vermelha)."""
    if not obs_rows:
        return
    touches = [r for r in obs_rows if "Sentinel" not in r["tipo"] and "SAR" not in r["tipo"]]
    sars = [r for r in obs_rows if "Sentinel" in r["tipo"] or "SAR" in r["tipo"]]

    if touches:
        tx = [_lon_to_mx(r["lon"]) for r in touches]
        ty = [_lat_to_my(r["lat"]) for r in touches]
        ax.scatter(
            tx, ty,
            marker="d",
            s=85 if not is_inset else 18,
            color="#DC2626",
            edgecolors="#111827",
            linewidths=0.9 if not is_inset else 0.4,
            zorder=10,
        )
    if sars:
        sx = [_lon_to_mx(r["lon"]) for r in sars]
        sy = [_lat_to_my(r["lat"]) for r in sars]
        ax.scatter(
            sx, sy,
            marker="*",
            s=145 if not is_inset else 28,
            color="#EF4444",
            edgecolors="#111827",
            linewidths=0.8 if not is_inset else 0.4,
            zorder=11,
        )


def _draw_scale_bar_and_north(ax, bounds: Tuple[float, float, float, float]) -> Tuple[str, float]:
    mx_min, mx_max, my_min, my_max = bounds
    lat_c = _my_to_lat(0.5 * (my_min + my_max))
    cos_lat = max(math.cos(math.radians(lat_c)), 0.15)

    ground_w_m = (mx_max - mx_min) * cos_lat
    step_round = 5000.0 if ground_w_m > 80000.0 else 500.0
    scale_denom = int(round(ground_w_m / PAPER_MAP_W_M / step_round) * step_round)
    scale_denom = max(1000, scale_denom)
    scale_str = f"1:{scale_denom:,}".replace(",", ".")

    target_m = ground_w_m * 0.18
    candidates = [200, 500, 1000, 2000, 3000, 5000, 10000, 20000, 50000, 100000, 200000]
    bar_m = min(candidates, key=lambda c: abs(c - target_m))
    bar_mx = bar_m / cos_lat
    bar_label = f"{bar_m // 1000} km" if bar_m >= 1000 else f"{bar_m} m"

    dx = mx_max - mx_min
    dy = my_max - my_min
    x0 = mx_min + 0.025 * dx
    y0 = my_min + 0.045 * dy
    bar_h = 0.014 * dy

    bg = Rectangle(
        (x0 - 0.012 * dx, y0 - 0.022 * dy),
        bar_mx + 0.024 * dx,
        0.095 * dy,
        facecolor="white",
        edgecolor="#334155",
        linewidth=0.7,
        alpha=0.86,
        zorder=12,
    )
    ax.add_patch(bg)
    ax.add_patch(Rectangle((x0, y0), bar_mx * 0.5, bar_h, facecolor="#0F172A", edgecolor="#0F172A", linewidth=0.6, zorder=13))
    ax.add_patch(Rectangle((x0 + bar_mx * 0.5, y0), bar_mx * 0.5, bar_h, facecolor="white", edgecolor="#0F172A", linewidth=0.6, zorder=13))
    ax.text(x0, y0 + bar_h * 1.45, "0", fontsize=7.5, color="#0F172A", ha="left", va="bottom", fontweight="bold", zorder=14)
    ax.text(x0 + bar_mx, y0 + bar_h * 1.45, bar_label, fontsize=7.5, color="#0F172A", ha="right", va="bottom", fontweight="bold", zorder=14)
    ax.text(x0, y0 - bar_h * 0.45, f"Escala aprox. (A4): {scale_str}", fontsize=6.8, color="#334155", ha="left", va="top", zorder=14)

    nx = mx_max - 0.04 * dx
    ny = my_max - 0.08 * dy
    ax.add_patch(
        Rectangle(
            (nx - 0.022 * dx, ny - 0.045 * dy),
            0.044 * dx,
            0.105 * dy,
            facecolor="white",
            edgecolor="#334155",
            linewidth=0.7,
            alpha=0.86,
            zorder=12,
        )
    )
    ax.annotate(
        "",
        xy=(nx, ny + 0.038 * dy),
        xytext=(nx, ny - 0.032 * dy),
        arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=1.8),
        zorder=14,
    )
    ax.text(nx, ny + 0.042 * dy, "N", fontsize=8.5, fontweight="bold", color="#0F172A", ha="center", va="bottom", zorder=14)

    return scale_str, round(ground_w_m / 1000.0, 2)


def _draw_scene_on_axes(
    ax,
    bounds: Tuple[float, float, float, float],
    snap: Dict[str, Any],
    result: Dict[str, Any],
    origin_lat: float,
    origin_lon: float,
    oil_color: str,
    options: ReportOptions,
    land_geojson: Optional[Dict[str, Any]],
    sens_geojson: Optional[Dict[str, Any]],
    paposs_geojson: Optional[Dict[str, Any]],
    obs_rows: List[Dict[str, Any]],
    is_inset: bool = False,
):
    ax.set_facecolor("#12344E")
    bm = _get_basemap_image(bounds, options.basemap, target_tiles_x=3.0 if is_inset else 5.5)
    has_basemap = bm is not None
    if has_basemap:
        img_arr, extent = bm
        ax.imshow(img_arr, extent=extent, origin="upper", zorder=1, interpolation="bilinear")

    if land_geojson:
        _plot_geojson_fc(
            ax,
            land_geojson,
            facecolor="#D6D3C4" if not has_basemap else "none",
            edgecolor="#60A5FA" if has_basemap else "#475569",
            linewidth=0.7 if not is_inset else 0.4,
            alpha=0.95 if not has_basemap else 0.65,
            zorder=2,
        )

    if sens_geojson and not is_inset:
        _plot_geojson_fc(
            ax, sens_geojson, facecolor="#EF4444", edgecolor="#DC2626", linewidth=0.9, alpha=0.25, zorder=3
        )

    _plot_poligonal_layers_mpl(ax, paposs_geojson, poligonal_style=options.poligonal_style, is_inset=is_inset)

    h_int = int(snap["hora"])
    track = result.get("centroid_track", [])[: h_int + 1]
    if len(track) > 1:
        tx = [_lon_to_mx(p[1]) for p in track]
        ty = [_lat_to_my(p[0]) for p in track]
        ax.plot(tx, ty, color="#F59E0B", linewidth=1.8 if not is_inset else 1.0, linestyle="--", zorder=6)

    if snap.get("slick_geojson"):
        _plot_shapely_geom(
            ax,
            shape(snap["slick_geojson"]),
            facecolor=oil_color,
            edgecolor="#0F172A",
            linewidth=1.0 if not is_inset else 0.5,
            alpha=0.68,
            zorder=7,
        )

    beached = snap.get("beached_points", [])
    if beached:
        bx = [_lon_to_mx(p[1]) for p in beached]
        by = [_lat_to_my(p[0]) for p in beached]
        ax.scatter(
            bx, by,
            s=14 if not is_inset else 4,
            color="#DC2626",
            edgecolors="#7F1D1D" if not is_inset else "none",
            linewidths=0.35,
            alpha=0.92,
            zorder=8,
        )

    ax.scatter(
        [_lon_to_mx(origin_lon)],
        [_lat_to_my(origin_lat)],
        s=65 if not is_inset else 18,
        color="#EF4444",
        edgecolors="white",
        linewidths=1.2 if not is_inset else 0.6,
        zorder=9,
    )

    _plot_observations_mpl(ax, obs_rows, is_inset=is_inset)

    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])


def render_hour_map_png(
    result: Dict[str, Any],
    h_int: int,
    origin_lat: float,
    origin_lon: float,
    oil_color: str,
    options: ReportOptions,
    land_geojson: Optional[Dict[str, Any]] = None,
    sens_geojson: Optional[Dict[str, Any]] = None,
    paposs_geojson: Optional[Dict[str, Any]] = None,
    overview_bounds: Optional[Tuple[float, float, float, float]] = None,
    add_caption_bar: bool = False,
    observations_df: Optional[pd.DataFrame] = None,
) -> Tuple[bytes, Dict[str, Any]]:
    snap = result["snapshots"][h_int]
    obs_rows = _clean_observations(observations_df)
    ov_bounds = overview_bounds or compute_overview_bounds(result, origin_lat, origin_lon, observations_df)

    if options.framing_mode == "Visão Geral Fixa":
        main_bounds = ov_bounds
    else:
        main_bounds = compute_tactical_bounds(snap, origin_lat, origin_lon, ov_bounds)

    fig_w, fig_h = 11.0, 5.5
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=options.dpi)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])

    _draw_scene_on_axes(
        ax, main_bounds, snap, result, origin_lat, origin_lon, oil_color,
        options, land_geojson, sens_geojson, paposs_geojson, obs_rows, is_inset=False,
    )

    scale_str, ground_w_km = _draw_scale_bar_and_north(ax, main_bounds)

    handles = [
        Line2D([0], [0], marker="o", color="w", label="Origem do vazamento", markerfacecolor="#EF4444", markeredgecolor="white", markersize=7),
        Patch(facecolor=oil_color, edgecolor="#0F172A", alpha=0.72, label="Mancha flutuante"),
        Line2D([0], [0], marker="o", color="w", label="Óleo encalhado (sim.)", markerfacecolor="#DC2626", markersize=6),
    ]
    if sens_geojson:
        handles.append(Patch(facecolor="#EF4444", edgecolor="#DC2626", alpha=0.28, label="Áreas sensíveis (SAO)"))
    if paposs_geojson:
        handles.append(Line2D([0], [0], color="#DC2626", lw=1.5, ls="--", label=options.plan_label))
    if any("Sentinel" not in r["tipo"] and "SAR" not in r["tipo"] for r in obs_rows):
        handles.append(Line2D([0], [0], marker="d", color="w", label=OBS_TOUCH, markerfacecolor="#DC2626", markeredgecolor="#111827", markersize=7))
    if any("Sentinel" in r["tipo"] or "SAR" in r["tipo"] for r in obs_rows):
        handles.append(Line2D([0], [0], marker="*", color="w", label=OBS_SAR, markerfacecolor="#EF4444", markeredgecolor="#111827", markersize=9))

    leg = ax.legend(
        handles=handles,
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#334155",
        framealpha=0.88,
        fontsize=7.3,
        borderpad=0.5,
        handlelength=1.4,
    )
    leg.set_zorder(15)

    if options.framing_mode == "Mapa Duplo":
        ax_in = ax.inset_axes([0.715, 0.03, 0.27, 0.34])
        _draw_scene_on_axes(
            ax_in, ov_bounds, snap, result, origin_lat, origin_lon, oil_color,
            options, land_geojson, None, paposs_geojson, obs_rows, is_inset=True,
        )
        rect = Rectangle(
            (main_bounds[0], main_bounds[2]),
            main_bounds[1] - main_bounds[0],
            main_bounds[3] - main_bounds[2],
            facecolor="none",
            edgecolor="#EF4444",
            linewidth=1.8,
            zorder=12,
        )
        ax_in.add_patch(rect)
        for spine in ax_in.spines.values():
            spine.set_edgecolor("white")
            spine.set_linewidth(1.8)
        ax_in.text(
            0.03, 0.94, "Visão Geral", transform=ax_in.transAxes,
            fontsize=6.5, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85),
            va="top", ha="left", zorder=15,
        )

    if add_caption_bar:
        ts_lbl = format_hour_label(options.t0_dt, h_int)
        tag = "  [EXERCÍCIO SIMULADO]" if options.is_exercise else ""
        caption = (
            f"{options.scenario_name}{tag}  |  {ts_lbl}  |  "
            f"Área: {snap['area_km2']:.3f} km²  |  No mar: {snap['vol_mar_m3']:.1f} m³  |  "
            f"Emulsão: {snap['vol_emulsionado_m3']:.1f} m³  |  Encalhado: {snap['vol_encalhado_m3']:.1f} m³"
        )
        ax.text(
            0.5, 0.985, caption, transform=ax.transAxes,
            fontsize=8.2, fontweight="bold", color="white", ha="center", va="top",
            bbox=dict(boxstyle="square,pad=0.35", facecolor="#0F172A", edgecolor="none", alpha=0.82),
            zorder=16,
        )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=options.dpi)
    plt.close(fig)
    png_bytes = buf.getvalue()

    ts_dt = options.t0_dt + timedelta(hours=h_int) if options.t0_dt else None
    meta = {
        "hora": h_int,
        "rotulo_tempo": format_hour_label(options.t0_dt, h_int),
        "timestamp_iso": ts_dt.isoformat() if ts_dt else None,
        "enquadramento": options.framing_mode,
        "escala_aprox_a4": scale_str,
        "largura_recorte_km": ground_w_km,
        "bbox_wgs84": {
            "west": round(_mx_to_lon(main_bounds[0]), 6),
            "south": round(_my_to_lat(main_bounds[2]), 6),
            "east": round(_mx_to_lon(main_bounds[1]), 6),
            "north": round(_my_to_lat(main_bounds[3]), 6),
        },
        "metricas": {
            "area_km2": snap["area_km2"],
            "area_ha": snap["area_ha"],
            "vol_vazado_m3": snap["vol_vazado_m3"],
            "vol_mar_m3": snap["vol_mar_m3"],
            "vol_emulsionado_m3": snap["vol_emulsionado_m3"],
            "vol_encalhado_m3": snap["vol_encalhado_m3"],
            "vol_evaporado_m3": snap["vol_evaporado_m3"],
            "vol_recolhido_m3": snap["vol_recolhido_m3"],
            "vento_nos": snap["vento_nos"],
            "vento_dir_origem": snap["vento_dir_origem"],
            "corrente_nos": snap["corrente_nos"],
            "corrente_dir_destino": snap["corrente_dir_destino"],
        },
        "areas_atingidas_ate_hora": _reached_areas_up_to(result.get("etas", []), h_int, options.t0_dt),
        "pontos_situacionais": len(obs_rows),
    }
    return png_bytes, meta


def render_mass_balance_chart_png(summary_df: pd.DataFrame, t0_dt: Optional[datetime] = None) -> bytes:
    fig, ax = plt.subplots(figsize=(10.5, 4.0), dpi=180)
    x = summary_df["Hora (T+h)"].values

    ax.stackplot(
        x,
        summary_df["No Mar (m³)"].values,
        summary_df["Encalhado (m³)"].values,
        summary_df["Evaporado (m³)"].values,
        summary_df["Recolhido (m³)"].values,
        labels=["Óleo no Mar (m³)", "Encalhado (m³)", "Evaporado (m³)", "Recolhido (m³)"],
        colors=["#3B82F6", "#1E3A8A", "#D97706", "#16A34A"],
        alpha=0.82,
    )
    ax.plot(
        x,
        summary_df["Emulsionado Total (m³)"].values,
        color="#111827",
        linewidth=2.2,
        linestyle="--",
        marker="o",
        markersize=4,
        label="Volume Emulsionado a Bombear (m³)",
    )

    if t0_dt is not None:
        step = max(1, len(x) // 10)
        ticks = x[::step]
        labels = [f"T+{int(h)}h\n{(t0_dt + timedelta(hours=int(h))).strftime('%H:%M')}" for h in ticks]
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, fontsize=8)
    else:
        ax.set_xlabel("Tempo (T+h)", fontsize=9)

    ax.set_ylabel("Volume (m³)", fontsize=9)
    ax.set_title("Balanço de Massa Horário e Volume Emulsionado", fontsize=11, fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white", framealpha=0.9)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180)
    plt.close(fig)
    return buf.getvalue()


def _init_pdf() -> Tuple[FPDF, str, bool]:
    pdf = FPDF(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=False)

    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    reg = ttf_dir / "DejaVuSans.ttf"
    bold = ttf_dir / "DejaVuSans-Bold.ttf"
    if reg.exists() and bold.exists():
        pdf.add_font("DejaVu", "", str(reg))
        pdf.add_font("DejaVu", "B", str(bold))
        return pdf, "DejaVu", True
    return pdf, "Helvetica", False


def _txt(text: str, is_utf8: bool) -> str:
    if is_utf8:
        return str(text)
    repl = {"—": "-", "–": "-", "≤": "<=", "≥": ">=", "“": '"', "”": '"', "’": "'"}
    s = str(text)
    for k, v in repl.items():
        s = s.replace(k, v)
    return s.encode("latin-1", errors="replace").decode("latin-1")


def _add_bulletin_page(
    pdf: FPDF,
    font_family: str,
    is_utf8: bool,
    png_bytes: bytes,
    meta: Dict[str, Any],
    options: ReportOptions,
    origin_lat: float,
    origin_lon: float,
):
    pdf.add_page()
    t = lambda s: _txt(s, is_utf8)
    m = meta["metricas"]

    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 297, 18, style="F")

    pdf.set_text_color(255, 255, 255)
    pdf.set_font(font_family, "B", 12)
    pdf.set_xy(10, 3.0)
    pdf.cell(195, 6, t(options.scenario_name[:78]))

    pdf.set_font(font_family, "", 8.5)
    pdf.set_text_color(203, 213, 225)
    pdf.set_xy(10, 9.8)
    pdf.cell(195, 5, t(f"{options.header_subtitle}  |  Produto: {options.oil_name}"))

    pdf.set_fill_color(2, 132, 199)
    pdf.rect(210, 2.8, 77, 12.4, style="F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font(font_family, "B", 9.5)
    pdf.set_xy(210, 4.0)
    pdf.cell(77, 5, t(meta["rotulo_tempo"]), align="C")
    pdf.set_font(font_family, "", 7.2)
    pdf.set_xy(210, 9.5)
    pdf.cell(77, 4.5, t(f"{meta['enquadramento']}  |  {meta['escala_aprox_a4']}"), align="C")

    top_map_y = 21.0
    if options.is_exercise:
        pdf.set_fill_color(185, 28, 28)
        pdf.rect(0, 18, 297, 5.2, style="F")
        pdf.set_text_color(255, 255, 255)
        pdf.set_font(font_family, "B", 7.8)
        pdf.set_xy(0, 18.6)
        pdf.cell(297, 4, t("EXERCÍCIO SIMULADO — DOCUMENTO DE TREINAMENTO — NÃO É EMERGÊNCIA REAL"), align="C")
        top_map_y = 25.0

    map_x, map_w, map_h = 13.5, 270.0, 135.0
    if options.is_exercise:
        map_h = 130.0
        map_w = map_h * MAP_ASPECT
        map_x = (297.0 - map_w) / 2.0

    pdf.image(io.BytesIO(png_bytes), x=map_x, y=top_map_y, w=map_w, h=map_h)
    pdf.set_draw_color(100, 116, 139)
    pdf.set_line_width(0.3)
    pdf.rect(map_x, top_map_y, map_w, map_h, style="D")

    cards_y = top_map_y + map_h + 2.5
    cards = [
        ("ÁREA DA MANCHA", f"{m['area_km2']:.3f} km²", f"{m['area_ha']:.1f} ha"),
        ("ÓLEO NO MAR", f"{m['vol_mar_m3']:.1f} m³", f"Vazado acum.: {m['vol_vazado_m3']:.1f} m³"),
        ("VOL. EMULSIONADO", f"{m['vol_emulsionado_m3']:.1f} m³", "Volume estimado a bombear"),
        ("ENCALHADO NA COSTA", f"{m['vol_encalhado_m3']:.1f} m³", f"Evaporado: {m['vol_evaporado_m3']:.1f} m³"),
        ("RECOLHIDO NO MAR", f"{m['vol_recolhido_m3']:.1f} m³", f"Origem: {origin_lat:.4f}, {origin_lon:.4f}"),
        ("CONDIÇÃO LOCAL", f"Vento {m['vento_nos']:.0f} nós ({m['vento_dir_origem']:.0f}°)", f"Corr. {m['corrente_nos']:.1f} nó -> {m['corrente_dir_destino']:.0f}°"),
    ]
    n_c = len(cards)
    gap = 2.4
    total_w = 277.0
    card_w = (total_w - gap * (n_c - 1)) / n_c
    card_h = 16.5

    for i, (lbl, val, sub) in enumerate(cards):
        cx = 10.0 + i * (card_w + gap)
        pdf.set_fill_color(248, 250, 252)
        pdf.set_draw_color(203, 213, 225)
        pdf.rect(cx, cards_y, card_w, card_h, style="DF")

        pdf.set_text_color(100, 116, 139)
        pdf.set_font(font_family, "B", 6.5)
        pdf.set_xy(cx + 2, cards_y + 1.5)
        pdf.cell(card_w - 4, 3.2, t(lbl))

        pdf.set_text_color(15, 23, 42)
        pdf.set_font(font_family, "B", 9.5 if i < 5 else 8.2)
        pdf.set_xy(cx + 2, cards_y + 5.2)
        pdf.cell(card_w - 4, 5.0, t(val))

        pdf.set_text_color(71, 85, 105)
        pdf.set_font(font_family, "", 6.4)
        pdf.set_xy(cx + 2, cards_y + 11.2)
        pdf.cell(card_w - 4, 3.5, t(sub))

    eta_y = cards_y + card_h + 2.2
    reached = meta["areas_atingidas_ate_hora"]
    pdf.set_fill_color(254, 242, 242) if reached else pdf.set_fill_color(240, 253, 244)
    pdf.set_draw_color(252, 165, 165) if reached else pdf.set_draw_color(134, 239, 172)
    pdf.rect(10.0, eta_y, 277.0, 16.5, style="DF")

    pdf.set_font(font_family, "B", 7.4)
    pdf.set_text_color(153, 27, 27) if reached else pdf.set_text_color(22, 101, 52)
    pdf.set_xy(12.5, eta_y + 1.6)
    if reached:
        pdf.cell(272, 4.0, t(f"ÁREAS SENSÍVEIS ATINGIDAS ATÉ ESTE MARCO ({len(reached)}):"))
        parts = [f"{r['area']} [ISL {r['isl']} — {r['eta_label']}]" for r in reached]
        body = "  •  ".join(parts)
    else:
        n_obs = meta.get("pontos_situacionais", 0)
        pdf.cell(272, 4.0, t("ÁREAS SENSÍVEIS E OBSERVAÇÕES SITUACIONAIS:"))
        body = (
            f"Nenhuma área sensível cadastrada atingida até este marco. Pontos situacionais plotados (campo/SAR): {n_obs}."
            if n_obs
            else "Nenhuma área sensível cadastrada atingida até o presente marco temporal."
        )

    pdf.set_font(font_family, "", 7.2)
    pdf.set_text_color(30, 41, 59)
    pdf.set_xy(12.5, eta_y + 6.0)
    pdf.multi_cell(272, 3.8, t(body[:420]))

    pdf.set_text_color(100, 116, 139)
    pdf.set_font(font_family, "", 6.5)
    pdf.set_xy(10, 203.0)
    pdf.cell(
        277, 4,
        t("Gerado pelo SimDeriva (motor lagrangiano 2D de apoio à primeira resposta e planejamento de simulados)."),
        align="R",
    )


def _add_cover_summary_page(
    pdf: FPDF,
    font_family: str,
    is_utf8: bool,
    result: Dict[str, Any],
    options: ReportOptions,
    origin_lat: float,
    origin_lon: float,
    hours_included: List[int],
):
    pdf.add_page()
    t = lambda s: _txt(s, is_utf8)

    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 297, 22, style="F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font(font_family, "B", 14)
    pdf.set_xy(12, 4)
    pdf.cell(273, 7, t(f"CADERNO DE SIMULAÇÃO — {options.scenario_name[:68]}"))
    pdf.set_font(font_family, "", 8.8)
    pdf.set_text_color(203, 213, 225)
    pdf.set_xy(12, 12.5)
    t0_txt = options.t0_dt.strftime("%d/%m/%Y %H:%M") if options.t0_dt else "Relógio relativo (T+0h)"
    pdf.cell(273, 5, t(f"Produto: {options.oil_name}  |  Origem: {origin_lat:.5f}, {origin_lon:.5f}  |  T0: {t0_txt}"))

    y_cur = 25.0
    if options.is_exercise:
        pdf.set_fill_color(185, 28, 28)
        pdf.rect(0, 22, 297, 5.5, style="F")
        pdf.set_text_color(255, 255, 255)
        pdf.set_font(font_family, "B", 8)
        pdf.set_xy(0, 22.8)
        pdf.cell(297, 4, t("USO INTERNO DO GT / SIMCELL / HOT DEBRIEFING — EXERCÍCIO SIMULADO"), align="C")
        y_cur = 30.0

    chart_png = render_mass_balance_chart_png(result["summary_df"], options.t0_dt)
    pdf.image(io.BytesIO(chart_png), x=12, y=y_cur, w=178, h=68)

    rx = 194.0
    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(203, 213, 225)
    pdf.rect(rx, y_cur, 91, 68, style="DF")
    pdf.set_font(font_family, "B", 8.5)
    pdf.set_text_color(15, 23, 42)
    pdf.set_xy(rx + 3, y_cur + 2.5)
    pdf.cell(85, 5, t("Áreas Sensíveis Atingidas (ETAs)"))

    max_h = max(result["snapshots"].keys())
    all_hits = _reached_areas_up_to(result.get("etas", []), max_h, options.t0_dt)
    ey = y_cur + 9.0
    if all_hits:
        for hit in all_hits[:9]:
            pdf.set_font(font_family, "B", 7.2)
            pdf.set_text_color(153, 27, 27)
            pdf.set_xy(rx + 3, ey)
            pdf.cell(85, 3.6, t(hit["area"][:48]))
            pdf.set_font(font_family, "", 6.8)
            pdf.set_text_color(71, 85, 105)
            pdf.set_xy(rx + 3, ey + 3.4)
            pdf.cell(85, 3.2, t(f"ISL {hit['isl']}  |  {hit['eta_label']}"))
            ey += 6.6
    else:
        pdf.set_font(font_family, "", 7.5)
        pdf.set_text_color(71, 85, 105)
        pdf.set_xy(rx + 3, ey)
        pdf.multi_cell(85, 4.2, t("Nenhuma área sensível cadastrada atingida no horizonte simulado."))

    ty = y_cur + 72.0
    pdf.set_font(font_family, "B", 9)
    pdf.set_text_color(15, 23, 42)
    pdf.set_xy(12, ty)
    pdf.cell(273, 5, t("Síntese Horária dos Marcos Selecionados"))
    ty += 6.0

    cols = [
        ("Marco", 34), ("Vazado", 22), ("No Mar", 22), ("Emulsão", 24),
        ("Encalh.", 22), ("Evap.", 20), ("Recolh.", 22), ("Área km²", 24),
        ("Área ha", 24), ("Dist. km", 23), ("Vento / Corr.", 36),
    ]
    pdf.set_fill_color(30, 41, 59)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font(font_family, "B", 7.0)
    cx = 12.0
    for title, w in cols:
        pdf.set_xy(cx, ty)
        pdf.cell(w, 6.0, t(title), border=1, align="C", fill=True)
        cx += w
    ty += 6.0

    pdf.set_font(font_family, "", 6.9)
    for row_idx, h in enumerate(hours_included[:14]):
        snap = result["snapshots"][h]
        fill_bg = row_idx % 2 == 1
        pdf.set_fill_color(241, 245, 249) if fill_bg else pdf.set_fill_color(255, 255, 255)
        pdf.set_text_color(15, 23, 42)
        ts_short = (
            f"T+{h}h ({(options.t0_dt + timedelta(hours=h)).strftime('%H:%M')})"
            if options.t0_dt
            else f"T+{h}h"
        )
        vals = [
            ts_short,
            f"{snap['vol_vazado_m3']:.1f} m³",
            f"{snap['vol_mar_m3']:.1f} m³",
            f"{snap['vol_emulsionado_m3']:.1f} m³",
            f"{snap['vol_encalhado_m3']:.1f} m³",
            f"{snap['vol_evaporado_m3']:.1f} m³",
            f"{snap['vol_recolhido_m3']:.1f} m³",
            f"{snap['area_km2']:.3f}",
            f"{snap['area_ha']:.1f}",
            f"{snap['dist_km']:.2f}",
            f"{snap['vento_nos']:.0f}n ({snap['vento_dir_origem']:.0f}°) / {snap['corrente_nos']:.1f}n",
        ]
        cx = 12.0
        for (val, (_, w)) in zip(vals, cols):
            pdf.set_xy(cx, ty)
            pdf.cell(w, 5.4, t(val), border=1, align="C", fill=True)
            cx += w
        ty += 5.4


def build_single_hour_pdf_bytes(
    result: Dict[str, Any],
    h_int: int,
    origin_lat: float,
    origin_lon: float,
    oil_color: str,
    options: ReportOptions,
    land_geojson: Optional[Dict[str, Any]] = None,
    sens_geojson: Optional[Dict[str, Any]] = None,
    paposs_geojson: Optional[Dict[str, Any]] = None,
    observations_df: Optional[pd.DataFrame] = None,
) -> bytes:
    ov_bounds = compute_overview_bounds(result, origin_lat, origin_lon, observations_df)
    png_bytes, meta = render_hour_map_png(
        result, h_int, origin_lat, origin_lon, oil_color, options,
        land_geojson=land_geojson, sens_geojson=sens_geojson,
        paposs_geojson=paposs_geojson, overview_bounds=ov_bounds,
        add_caption_bar=False, observations_df=observations_df,
    )
    pdf, font_family, is_utf8 = _init_pdf()
    _add_bulletin_page(pdf, font_family, is_utf8, png_bytes, meta, options, origin_lat, origin_lon)
    return bytes(pdf.output())


def build_injects_zip_bytes(
    result: Dict[str, Any],
    hours: List[int],
    origin_lat: float,
    origin_lon: float,
    oil_color: str,
    options: ReportOptions,
    land_geojson: Optional[Dict[str, Any]] = None,
    sens_geojson: Optional[Dict[str, Any]] = None,
    paposs_geojson: Optional[Dict[str, Any]] = None,
    observations_df: Optional[pd.DataFrame] = None,
) -> bytes:
    ov_bounds = compute_overview_bounds(result, origin_lat, origin_lon, observations_df)
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for h_int in sorted(hours):
            png_bytes, meta = render_hour_map_png(
                result, h_int, origin_lat, origin_lon, oil_color, options,
                land_geojson=land_geojson, sens_geojson=sens_geojson,
                paposs_geojson=paposs_geojson, overview_bounds=ov_bounds,
                add_caption_bar=False, observations_df=observations_df,
            )
            pdf, font_family, is_utf8 = _init_pdf()
            _add_bulletin_page(pdf, font_family, is_utf8, png_bytes, meta, options, origin_lat, origin_lon)
            fname = f"Boletim_{format_file_stamp(options.t0_dt, h_int)}.pdf"
            zf.writestr(fname, bytes(pdf.output()))
    return zbuf.getvalue()


def build_complete_booklet_pdf_bytes(
    result: Dict[str, Any],
    hours: List[int],
    origin_lat: float,
    origin_lon: float,
    oil_color: str,
    options: ReportOptions,
    land_geojson: Optional[Dict[str, Any]] = None,
    sens_geojson: Optional[Dict[str, Any]] = None,
    paposs_geojson: Optional[Dict[str, Any]] = None,
    observations_df: Optional[pd.DataFrame] = None,
) -> bytes:
    sorted_hours = sorted(hours)
    ov_bounds = compute_overview_bounds(result, origin_lat, origin_lon, observations_df)
    pdf, font_family, is_utf8 = _init_pdf()

    _add_cover_summary_page(pdf, font_family, is_utf8, result, options, origin_lat, origin_lon, sorted_hours)

    for h_int in sorted_hours:
        png_bytes, meta = render_hour_map_png(
            result, h_int, origin_lat, origin_lon, oil_color, options,
            land_geojson=land_geojson, sens_geojson=sens_geojson,
            paposs_geojson=paposs_geojson, overview_bounds=ov_bounds,
            add_caption_bar=False, observations_df=observations_df,
        )
        _add_bulletin_page(pdf, font_family, is_utf8, png_bytes, meta, options, origin_lat, origin_lon)

    return bytes(pdf.output())


def build_storyboard_png_zip_bytes(
    result: Dict[str, Any],
    hours: List[int],
    origin_lat: float,
    origin_lon: float,
    oil_color: str,
    options: ReportOptions,
    land_geojson: Optional[Dict[str, Any]] = None,
    sens_geojson: Optional[Dict[str, Any]] = None,
    paposs_geojson: Optional[Dict[str, Any]] = None,
    observations_df: Optional[pd.DataFrame] = None,
) -> bytes:
    sorted_hours = sorted(hours)
    obs_rows = _clean_observations(observations_df)
    ov_bounds = compute_overview_bounds(result, origin_lat, origin_lon, observations_df)
    manifest_frames: List[Dict[str, Any]] = []

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for h_int in sorted_hours:
            png_bytes, meta = render_hour_map_png(
                result, h_int, origin_lat, origin_lon, oil_color, options,
                land_geojson=land_geojson, sens_geojson=sens_geojson,
                paposs_geojson=paposs_geojson, overview_bounds=ov_bounds,
                add_caption_bar=True, observations_df=observations_df,
            )
            fname = f"Mapa_{format_file_stamp(options.t0_dt, h_int)}.png"
            zf.writestr(fname, png_bytes)
            meta["arquivo_png"] = fname
            manifest_frames.append(meta)

        zf.writestr(
            "Grafico_Balanco_Massa.png",
            render_mass_balance_chart_png(result["summary_df"], options.t0_dt),
        )

        manifest = {
            "app": "SimDeriva",
            "schema_version": "1.2",
            "cenario": options.scenario_name,
            "produto": options.oil_name,
            "exercicio_simulado": options.is_exercise,
            "t0_iso": options.t0_dt.isoformat() if options.t0_dt else None,
            "origem": {"lat": origin_lat, "lon": origin_lon},
            "enquadramento": options.framing_mode,
            "mapa_base": options.basemap,
            "observacoes_situacionais": obs_rows,
            "frames": manifest_frames,
        }
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))

    return zbuf.getvalue()
