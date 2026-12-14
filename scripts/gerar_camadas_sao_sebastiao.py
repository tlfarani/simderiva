import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from shapely.geometry import LineString, Point, Polygon, box, mapping, shape
from shapely.ops import polygonize, unary_union

# =============================================================================
# CONFIGURAÇÕES DE RECORTE (WGS84 / EPSG:4326)
# =============================================================================
COSTA_BBOX = (-23.99, -45.60, -23.60, -45.16)  # (south, west, north, east)
CANAL_BBOX = (-23.89, -45.47, -23.72, -45.32)  # (south, west, north, east)
ARACA_BBOX = (-23.8185, -45.4130, -23.8080, -45.4000)

# Municípios do Litoral Norte / entorno na API de Malhas v3 do IBGE
IBGE_MUNICIPIOS = {
    "3550704": "São Sebastião",
    "3520400": "Ilhabela",
    "3510500": "Caraguatatuba",
    "3506359": "Bertioga",
}

SIMPLIFY_COAST_DEG = 0.00008   # ~9 metros
SENSITIVE_BUFFER_DEG = 0.0012  # ~130 metros
OUT_DIR = Path("data")

# Instâncias públicas ativas da Overpass API
OVERPASS_ENDPOINTS = [
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.vk.com/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]

HEADERS = {"User-Agent": "SimDeriva-IBAMA/1.0 (https://github.com/tlfarani/simderiva)"}


# =============================================================================
# UTILITÁRIOS
# =============================================================================
def _round_coords(obj: Any, ndigits: int = 6) -> Any:
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, (list, tuple)):
        return [_round_coords(x, ndigits) for x in obj]
    if isinstance(obj, dict):
        return {k: _round_coords(v, ndigits) for k, v in obj.items()}
    return obj


def _overpass_post(query: str) -> Optional[Dict[str, Any]]:
    for url in OVERPASS_ENDPOINTS:
        try:
            print(f"Consultando {url} ...")
            resp = requests.post(url, data={"data": query}, headers=HEADERS, timeout=60)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            print(f"  Falha em {url}: {exc}")
            time.sleep(2)
    return None


def _extract_geoms_from_geojson(geo: Dict[str, Any]) -> List[Any]:
    geoms = []
    gtype = geo.get("type")
    if gtype == "FeatureCollection":
        for feat in geo.get("features", []):
            if feat.get("geometry"):
                g = shape(feat["geometry"])
                geoms.append(g if g.is_valid else g.buffer(0))
    elif gtype == "Feature" and geo.get("geometry"):
        g = shape(geo["geometry"])
        geoms.append(g if g.is_valid else g.buffer(0))
    elif "coordinates" in geo:
        g = shape(geo)
        geoms.append(g if g.is_valid else g.buffer(0))
    return geoms


def _element_to_geom(el: Dict[str, Any]):
    etype = el.get("type")
    if etype == "node" and "lon" in el and "lat" in el:
        return Point(el["lon"], el["lat"])

    if etype == "way" and el.get("geometry"):
        coords = [(pt["lon"], pt["lat"]) for pt in el["geometry"]]
        if len(coords) < 2:
            return None
        if coords[0] == coords[-1] and len(coords) >= 4:
            poly = Polygon(coords)
            return poly if poly.is_valid else poly.buffer(0)
        return LineString(coords)

    if etype == "relation" and el.get("members"):
        lines = []
        for m in el["members"]:
            if m.get("type") == "way" and m.get("geometry"):
                coords = [(pt["lon"], pt["lat"]) for pt in m["geometry"]]
                if len(coords) >= 2:
                    lines.append(LineString(coords))
        if not lines:
            return None
        noded = unary_union(lines)
        polys = list(polygonize(noded))
        if polys:
            merged = unary_union(polys)
            return merged if merged.is_valid else merged.buffer(0)
        return noded

    return None


# =============================================================================
# 1. GERAR data/costa.geojson (API OFICIAL DE MALHAS v3 DO IBGE)
# =============================================================================
def build_costa_ibge() -> Dict[str, Any]:
    s, w, n, e = COSTA_BBOX
    bbox_poly = box(w, s, e, n)
    all_polys = []

    for cod, nome in IBGE_MUNICIPIOS.items():
        url = (
            f"https://servicodados.ibge.gov.br/api/v3/malhas/municipios/{cod}"
            "?formato=application/vnd.geo+json&qualidade=maxima"
        )
        print(f"  Baixando malha IBGE: {nome} ({cod})...")
        resp = requests.get(url, headers=HEADERS, timeout=45)
        resp.raise_for_status()
        geoms = _extract_geoms_from_geojson(resp.json())
        all_polys.extend(geoms)

    if not all_polys:
        raise RuntimeError("A API do IBGE não retornou polígonos válidos.")

    merged = unary_union(all_polys).intersection(bbox_poly)
    merged = merged.simplify(SIMPLIFY_COAST_DEG, preserve_topology=True).buffer(0)
    parts = list(merged.geoms) if merged.geom_type == "MultiPolygon" else [merged]

    features = []
    for idx, poly in enumerate(parts, start=1):
        if poly.area < 1e-8:
            continue
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "id": idx,
                    "tipo": "terra",
                    "fonte": "IBGE API de Malhas v3 (qualidade=maxima)",
                },
                "geometry": _round_coords(mapping(poly), 6),
            }
        )

    return {"type": "FeatureCollection", "features": features}


# =============================================================================
# 2. GERAR data/areas_sensiveis.geojson (OVERPASS ATUALIZADO + FALLBACK LOCAL)
# =============================================================================
def _fallback_areas_sensiveis() -> Dict[str, Any]:
    """Polígonos de referência caso todos os servidores Overpass estejam indisponíveis."""
    araca_poly = Polygon(
        [
            (-45.4112, -23.8165),
            (-45.4018, -23.8165),
            (-45.4018, -23.8095),
            (-45.4112, -23.8095),
            (-45.4112, -23.8165),
        ]
    )
    pontos_ref = [
        ("Santuário Ecológico — Ilha das Cabras (Ilhabela)", "8–9 (Área Protegida)", -23.8308, -45.3937, 0.0022),
        ("Praia do Perequê (Ilhabela)", "3–5 (Validar na Carta SAO)", -23.8051, -45.3657, 0.0030),
        ("Praia de Barequeçaba (São Sebastião)", "3–5 (Validar na Carta SAO)", -23.8278, -45.4356, 0.0035),
        ("Praia do Portinho (Ilhabela)", "3–5 (Validar na Carta SAO)", -23.8432, -45.4042, 0.0022),
        ("Praia Grande (Ilhabela)", "3–5 (Validar na Carta SAO)", -23.8592, -45.4181, 0.0028),
        ("Centro Histórico / Píer da Vila (Ilhabela)", "3–5 (Validar na Carta SAO)", -23.7776, -45.3592, 0.0025),
    ]

    features = [
        {
            "type": "Feature",
            "properties": {
                "nome": "Baía do Araçá (Manguezal / Planície de Maré)",
                "ISL": "10",
                "categoria": "area_prioritaria_paposs",
                "fonte": "Referência local (validar com Carta SAO 1:10.000)",
            },
            "geometry": _round_coords(mapping(araca_poly.buffer(0.0008)), 6),
        }
    ]

    for nome, isl, lat, lon, radius_deg in pontos_ref:
        poly = Point(lon, lat).buffer(radius_deg, resolution=8)
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "nome": nome,
                    "ISL": isl,
                    "categoria": "referencia_canal",
                    "fonte": "Referência local (fallback sem Overpass — refinar no QGIS/SAO)",
                },
                "geometry": _round_coords(mapping(poly), 6),
            }
        )

    return {"type": "FeatureCollection", "features": features}


def build_areas_sensiveis_geojson() -> Dict[str, Any]:
    s, w, n, e = CANAL_BBOX
    query = f"""
    [out:json][timeout:45];
    (
      way["natural"="wetland"]["wetland"~"mangrove|tidalflat|saltmarsh"]({s},{w},{n},{e});
      relation["natural"="wetland"]["wetland"~"mangrove|tidalflat|saltmarsh"]({s},{w},{n},{e});
      way["natural"="mangrove"]({s},{w},{n},{e});
      way["natural"="beach"]["name"]({s},{w},{n},{e});
      nwr["name"~"Araçá|Ilha das Cabras",i]({s},{w},{n},{e});
    );
    out geom;
    """
    data = _overpass_post(query)
    if not data or not data.get("elements"):
        print("  Aviso: Overpass indisponível no momento. Gerando áreas sensíveis a partir do catálogo de referência.")
        return _fallback_areas_sensiveis()

    araca_box = box(ARACA_BBOX[1], ARACA_BBOX[0], ARACA_BBOX[3], ARACA_BBOX[2])
    araca_geoms = []
    grouped: Dict[str, Dict[str, Any]] = {}

    for el in data["elements"]:
        tags = el.get("tags") or {}
        geom = _element_to_geom(el)
        if geom is None or geom.is_empty:
            continue

        name = (tags.get("name") or "").strip()
        wetland = tags.get("wetland", "")
        natural = tags.get("natural", "")

        if (
            "araçá" in name.lower()
            or "araca" in name.lower()
            or (
                geom.intersects(araca_box)
                and (natural == "mangrove" or wetland in ("mangrove", "tidalflat", "saltmarsh"))
            )
        ):
            araca_geoms.append(geom)
            continue

        if "ilha das cabras" in name.lower():
            key = "Santuário Ecológico — Ilha das Cabras (Ilhabela)"
            entry = grouped.setdefault(
                key, {"isl": "8–9 (Costão / Área Protegida)", "categoria": "unidade_conservacao", "geoms": []}
            )
            entry["geoms"].append(geom)
            continue

        if natural == "mangrove" or wetland in ("mangrove", "tidalflat", "saltmarsh"):
            label = f"Manguezal / Planície de Maré — {name}" if name else "Manguezal / Planície de Maré (Canal)"
            entry = grouped.setdefault(label, {"isl": "10", "categoria": "manguezal", "geoms": []})
            entry["geoms"].append(geom)
            continue

        if natural == "beach" and name:
            entry = grouped.setdefault(
                name,
                {"isl": "3–5 (Validar na Carta SAO)", "categoria": "praia", "geoms": []},
            )
            entry["geoms"].append(geom)

    features: List[Dict[str, Any]] = []

    araca_base = Polygon(
        [
            (-45.4112, -23.8165),
            (-45.4018, -23.8165),
            (-45.4018, -23.8095),
            (-45.4112, -23.8095),
            (-45.4112, -23.8165),
        ]
    )
    araca_union = unary_union(araca_geoms + [araca_base]).buffer(0.0008).simplify(0.0001, preserve_topology=True)
    features.append(
        {
            "type": "Feature",
            "properties": {
                "nome": "Baía do Araçá (Manguezal / Planície de Maré)",
                "ISL": "10",
                "categoria": "area_prioritaria_paposs",
                "fonte": "OpenStreetMap + Envoltória de Referência (validar com Carta SAO 1:10.000)",
            },
            "geometry": _round_coords(mapping(araca_union), 6),
        }
    )

    for nome, info in sorted(grouped.items()):
        buf = 0.0018 if all(g.geom_type == "Point" for g in info["geoms"]) else SENSITIVE_BUFFER_DEG
        merged = unary_union(info["geoms"]).buffer(buf).simplify(0.00012, preserve_topology=True)
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "nome": nome,
                    "ISL": info["isl"],
                    "categoria": info["categoria"],
                    "fonte": "OpenStreetMap (buffer operacional ~130 m)",
                },
                "geometry": _round_coords(mapping(merged), 6),
            }
        )

    return {"type": "FeatureCollection", "features": features}


# =============================================================================
# EXECUÇÃO PRINCIPAL
# =============================================================================
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("1/2 Gerando linha de costa via API de Malhas v3 do IBGE...")
    costa = build_costa_ibge()
    costa_path = OUT_DIR / "costa.geojson"
    costa_path.write_text(json.dumps(costa, ensure_ascii=False), encoding="utf-8")
    print(f"  Salvo: {costa_path} ({len(costa['features'])} polígonos, {costa_path.stat().st_size / 1024:.1f} KB)")

    print("2/2 Gerando áreas sensíveis do Canal de São Sebastião e Baía do Araçá...")
    areas = build_areas_sensiveis_geojson()
    areas_path = OUT_DIR / "areas_sensiveis.geojson"
    areas_path.write_text(json.dumps(areas, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  Salvo: {areas_path} ({len(areas['features'])} áreas, {areas_path.stat().st_size / 1024:.1f} KB)")

    print("\nConcluído. Rode `streamlit run app.py` para visualizar as camadas no SimDeriva.")


if __name__ == "__main__":
    main()
