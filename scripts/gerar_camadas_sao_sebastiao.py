import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from shapely.geometry import LineString, Point, Polygon, box, mapping
from shapely.ops import polygonize, unary_union
from shapely.prepared import prep

# =============================================================================
# CONFIGURAÇÕES DE RECORTE (WGS84 / EPSG:4326)
# =============================================================================
# Recorte amplo da linha de costa: Maresias/Barra do Sahy até Caraguatatuba + toda Ilhabela
COSTA_BBOX = (-23.99, -45.60, -23.60, -45.16)  # (south, west, north, east)

# Corredor do Canal de São Sebastião para áreas sensíveis (Barra Sul a Barra Norte)
CANAL_BBOX = (-23.89, -45.47, -23.72, -45.32)  # (south, west, north, east)

# Micro-recorte de referência da Baía do Araçá (ISL 10)
ARACA_BBOX = (-23.8185, -45.4130, -23.8080, -45.4000)

SIMPLIFY_COAST_DEG = 0.00010   # ~11 metros (equilíbrio entre detalhe fino e arquivo leve)
SENSITIVE_BUFFER_DEG = 0.0012  # ~130 metros (garante intersecção com partículas na água/encalhe)
OUT_DIR = Path("data")

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]


# =============================================================================
# UTILITÁRIOS
# =============================================================================
def _overpass_post(query: str) -> Dict[str, Any]:
    headers = {"User-Agent": "SimDeriva-IBAMA/1.0"}
    last_err: Optional[Exception] = None

    for url in OVERPASS_ENDPOINTS:
        try:
            print(f"Consultando {url} ...")
            resp = requests.post(url, data={"data": query}, headers=headers, timeout=90)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            print(f"  Falha em {url}: {exc}")
            last_err = exc
            time.sleep(2)

    raise RuntimeError(f"Não foi possível consultar a Overpass API. Último erro: {last_err}")


def _round_coords(obj: Any, ndigits: int = 6) -> Any:
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, (list, tuple)):
        return [_round_coords(x, ndigits) for x in obj]
    if isinstance(obj, dict):
        return {k: _round_coords(v, ndigits) for k, v in obj.items()}
    return obj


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
# 1. GERAR data/costa.geojson (POLÍGONOS DE TERRA)
# =============================================================================
def build_costa_geojson() -> Dict[str, Any]:
    s, w, n, e = COSTA_BBOX
    query = f"""
    [out:json][timeout:60];
    way["natural"="coastline"]({s},{w},{n},{e});
    out geom;
    """
    data = _overpass_post(query)
    elements = data.get("elements", [])
    if not elements:
        raise RuntimeError("Nenhuma linha de costa retornada pela Overpass API.")

    bbox_poly = box(w, s, e, n)
    raw_lines: List[LineString] = []
    vote_points: List[Tuple[float, float, int]] = []  # (lon, lat, +1 terra / -1 água)
    eps = 1.5e-5  # ~1,6 m perpendicular ao segmento

    for el in elements:
        geom = el.get("geometry") or []
        coords = [(pt["lon"], pt["lat"]) for pt in geom]
        if len(coords) < 2:
            continue
        raw_lines.append(LineString(coords))

        # Amostra segmentos de cada way para classificar Terra (+1, esquerda) vs Água (-1, direita)
        n_segs = len(coords) - 1
        step = max(1, n_segs // 25)
        for i in range(0, n_segs, step):
            x1, y1 = coords[i]
            x2, y2 = coords[i + 1]
            dx, dy = x2 - x1, y2 - y1
            length = math.hypot(dx, dy)
            if length < 1e-7:
                continue
            mx, my = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            # Vetor unitário normal à ESQUERDA (Terra no padrão OSM natural=coastline)
            nx, ny = -dy / length, dx / length
            lx, ly = mx + eps * nx, my + eps * ny
            wx, wy = mx - eps * nx, my - eps * ny
            if w < lx < e and s < ly < n:
                vote_points.append((lx, ly, 1))
            if w < wx < e and s < wy < n:
                vote_points.append((wx, wy, -1))

    # Recorta linhas pelo bounding box e gera polígonos fechados
    clipped = unary_union(raw_lines).intersection(bbox_poly)
    noded = unary_union([bbox_poly.boundary, clipped])
    candidates = [p for p in polygonize(noded) if p.is_valid and p.area > 1e-9]

    # Ordena do menor para o maior: garante que ilhas internas recebam seus votos antes do oceano
    candidates.sort(key=lambda p: p.area)
    prepared = [(p, p.bounds, prep(p)) for p in candidates]
    scores = [0] * len(candidates)

    for px, py, weight in vote_points:
        pt = Point(px, py)
        for idx, (_, (minx, miny, maxx, maxy), pgeom) in enumerate(prepared):
            if minx <= px <= maxx and miny <= py <= maxy and pgeom.contains(pt):
                scores[idx] += weight
                break  # Atribui exclusivamente ao menor polígono que contém o ponto

    land_polys = [
        p.simplify(SIMPLIFY_COAST_DEG, preserve_topology=True).buffer(0)
        for p, sc in zip(candidates, scores)
        if sc > 0
    ]

    if not land_polys:
        raise RuntimeError("Falha ao classificar polígonos de terra a partir da linha de costa.")

    merged_land = unary_union(land_polys)
    geoms = list(merged_land.geoms) if merged_land.geom_type == "MultiPolygon" else [merged_land]

    features = []
    for idx, poly in enumerate(geoms, start=1):
        if poly.area < 1e-8:  # Ignora micro-artefatos < ~100 m²
            continue
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "id": idx,
                    "tipo": "terra",
                    "fonte": "OpenStreetMap (natural=coastline)",
                },
                "geometry": _round_coords(mapping(poly), 6),
            }
        )

    return {"type": "FeatureCollection", "features": features}


# =============================================================================
# 2. GERAR data/areas_sensiveis.geojson (BAÍA DO ARAÇÁ, MANGUES E PRAIAS)
# =============================================================================
def build_areas_sensiveis_geojson() -> Dict[str, Any]:
    s, w, n, e = CANAL_BBOX
    query = f"""
    [out:json][timeout:60];
    (
      way["natural"="wetland"]["wetland"~"mangrove|tidalflat|saltmarsh"]({s},{w},{n},{e});
      relation["natural"="wetland"]["wetland"~"mangrove|tidalflat|saltmarsh"]({s},{w},{n},{e});
      way["natural"="mangrove"]({s},{w},{n},{e});
      way["natural"="beach"]["name"]({s},{w},{n},{e});
      relation["natural"="beach"]["name"]({s},{w},{n},{e});
      nwr["name"~"Araçá|Ilha das Cabras",i]({s},{w},{n},{e});
    );
    out geom;
    """
    data = _overpass_post(query)
    elements = data.get("elements", [])

    araca_box = box(ARACA_BBOX[1], ARACA_BBOX[0], ARACA_BBOX[3], ARACA_BBOX[2])
    araca_geoms = []
    grouped: Dict[str, Dict[str, Any]] = {}

    for el in elements:
        tags = el.get("tags") or {}
        geom = _element_to_geom(el)
        if geom is None or geom.is_empty:
            continue

        name = (tags.get("name") or "").strip()
        wetland = tags.get("wetland", "")
        natural = tags.get("natural", "")

        # Agrupa feições ambientais dentro da Baía do Araçá em um polígono prioritário único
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

        # Santuário Ecológico da Ilha das Cabras
        if "ilha das cabras" in name.lower():
            key = "Santuário Ecológico — Ilha das Cabras (Ilhabela)"
            entry = grouped.setdefault(
                key, {"isl": "8–9 (Costão / Área Protegida)", "categoria": "unidade_conservacao", "geoms": []}
            )
            entry["geoms"].append(geom)
            continue

        # Demais manguezais e planícies de maré fora do Araçá (ISL 10)
        if natural == "mangrove" or wetland in ("mangrove", "tidalflat", "saltmarsh"):
            label = f"Manguezal / Planície de Maré — {name}" if name else "Manguezal / Planície de Maré (Canal)"
            entry = grouped.setdefault(label, {"isl": "10", "categoria": "manguezal", "geoms": []})
            entry["geoms"].append(geom)
            continue

        # Praias nomeadas ao longo do Canal de São Sebastião
        if natural == "beach" and name:
            entry = grouped.setdefault(
                name,
                {
                    "isl": "3–5 (Referência — validar na Carta SAO)",
                    "categoria": "praia",
                    "geoms": [],
                },
            )
            entry["geoms"].append(geom)

    features: List[Dict[str, Any]] = []

    # 1) Polígono garantido da Baía do Araçá (ISL 10)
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

    # 2) Demais áreas sensíveis com buffer costeiro para detecção de ETA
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

    print("1/2 Gerando linha de costa (polígonos de terra)...")
    costa = build_costa_geojson()
    costa_path = OUT_DIR / "costa.geojson"
    costa_path.write_text(json.dumps(costa, ensure_ascii=False), encoding="utf-8")
    print(f"  Salvo: {costa_path} ({len(costa['features'])} polígonos, {costa_path.stat().st_size / 1024:.1f} KB)")

    # Pausa curta para respeitar o limite de requisições da Overpass API
    time.sleep(3)

    print("2/2 Gerando áreas sensíveis do Canal de São Sebastião e Baía do Araçá...")
    areas = build_areas_sensiveis_geojson()
    areas_path = OUT_DIR / "areas_sensiveis.geojson"
    areas_path.write_text(json.dumps(areas, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  Salvo: {areas_path} ({len(areas['features'])} áreas, {areas_path.stat().st_size / 1024:.1f} KB)")

    print("\nConcluído. Rode `streamlit run app.py` para visualizar as camadas no SimDeriva.")


if __name__ == "__main__":
    main()
