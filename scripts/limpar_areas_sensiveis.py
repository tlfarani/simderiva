import json
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from shapely.geometry import LineString, Point, Polygon, box, mapping, shape
from shapely.ops import polygonize, unary_union

# =============================================================================
# CONFIGURAÇÕES
# =============================================================================
COSTA_PATH = Path("data/costa.geojson")
AREAS_PATH = Path("data/areas_sensiveis.geojson")

# Corredor ampliado a oeste (-45.48) para cobrir Guaecá, Barequeçaba e todo o Canal
CANAL_BBOX = (-23.89, -45.48, -23.72, -45.32)  # (south, west, north, east)
ARACA_BBOX = (-23.8195, -45.4125, -23.8090, -45.3990)

WATER_BUFFER_DEG = 0.0022     # ~240 m na água (garante detecção de ETA nas partículas flutuantes/encalhadas)
SHORE_STRIP_DEG = 0.0005      # ~55 m para dentro da costa (remove caixas sobre área urbana/morros)
SIMPLIFY_DEG = 0.00010

OVERPASS_ENDPOINTS = [
    "https://maps.vk.com/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
HEADERS = {"User-Agent": "SimDeriva-IBAMA/1.0 (https://github.com/tlfarani/simderiva)"}

NAME_FIXES = {
    "praia do oscar": "Praia do Oscar",
    "praia do engenho d'agua": "Praia do Engenho D'Água",
    "praia do engenho dagua": "Praia do Engenho D'Água",
    "praia grande": "Praia Grande (Canal)",
    "barequecaba": "Praia de Barequeçaba",
    "praia de barequecaba": "Praia de Barequeçaba",
    "praia do porto grande": "Praia do Porto Grande",
    "porto grande": "Praia do Porto Grande",
    "praia do guaeca": "Praia do Guaecá",
    "guaeca": "Praia do Guaecá",
}

# Alvos continentais/canal garantidos mesmo se o OSM estiver incompleto ou offline
GUARANTEED_TARGETS = [
    ("Praia de Barequeçaba", "3–5 (Validar na Carta SAO)", "praia", -23.8290, -45.4375, 0.0055),
    ("Praia do Porto Grande", "3–5 (Validar na Carta SAO)", "praia", -23.8195, -45.4095, 0.0032),
    ("Praia Grande / CEBIMar (São Sebastião)", "4–8 (Validar na Carta SAO)", "praia_costao", -23.8260, -45.4220, 0.0038),
    ("Praia do Guaecá", "3–5 (Validar na Carta SAO)", "praia", -23.8235, -45.4620, 0.0055),
    ("Santuário Ecológico — Ilha das Cabras (Ilhabela)", "8–9 (Costão / Área Protegida)", "unidade_conservacao", -23.8308, -45.3937, 0.0025),
]


def _norm(text: str) -> str:
    s = unicodedata.normalize("NFKD", (text or "").strip())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return " ".join(s.lower().split())


def _round_coords(obj: Any, ndigits: int = 6) -> Any:
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, (list, tuple)):
        return [_round_coords(x, ndigits) for x in obj]
    if isinstance(obj, dict):
        return {k: _round_coords(v, ndigits) for k, v in obj.items()}
    return obj


def _load_inland_mask() -> Optional[Any]:
    """Cria máscara de terra interior (recuada ~55 m da linha d'água) para limpar excessos em terra."""
    if not COSTA_PATH.exists():
        return None
    fc = json.loads(COSTA_PATH.read_text(encoding="utf-8"))
    geoms = []
    for feat in fc.get("features", []):
        if feat.get("geometry"):
            g = shape(feat["geometry"])
            geoms.append(g if g.is_valid else g.buffer(0))
    if not geoms:
        return None
    land = unary_union(geoms)
    inland = land.buffer(-SHORE_STRIP_DEG)
    return inland if not inland.is_empty else None


def _clip_to_coastal_band(geom, inland_mask):
    """Remove sobreposição em área urbana/morros mantendo toda a faixa litorânea e a água."""
    if inland_mask is not None:
        clipped = geom.difference(inland_mask)
        if not clipped.is_empty:
            geom = clipped
    if not geom.is_valid:
        geom = geom.buffer(0)
    if geom.geom_type == "GeometryCollection":
        polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
        if polys:
            geom = unary_union(polys)
    return geom.simplify(SIMPLIFY_DEG, preserve_topology=True)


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


def _element_to_geom(el: Dict[str, Any]):
    etype = el.get("type")
    if etype == "node" and "lon" in el and "lat" in el:
        return Point(el["lon"], el["lat"])
    if etype == "way" and el.get("geometry"):
        coords = [(pt["lon"], pt["lat"]) for pt in el["geometry"]]
        if len(coords) < 2:
            return None
        if coords[0] == coords[-1] and len(coords) >= 4:
            p = Polygon(coords)
            return p if p.is_valid else p.buffer(0)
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
        return unary_union(polys).buffer(0) if polys else noded
    return None


def _clean_name(raw_name: str) -> str:
    key = _norm(raw_name)
    return NAME_FIXES.get(key, raw_name.strip())


def main():
    inland_mask = _load_inland_mask()
    if inland_mask is not None:
        print("Máscara de terra carregada (data/costa.geojson): recortando excessos sobre área urbana.")

    s, w, n, e = CANAL_BBOX
    query = f"""
    [out:json][timeout:45];
    (
      nwr["natural"="wetland"]["wetland"~"mangrove|tidalflat|saltmarsh"]({s},{w},{n},{e});
      nwr["natural"="mangrove"]({s},{w},{n},{e});
      nwr["natural"="beach"]["name"]({s},{w},{n},{e});
      nwr["name"~"Araçá|Araca|Ilha das Cabras|Barequeçaba|Barequecaba|Porto Grande|Guaecá|Guaeca|CEBIMar",i]({s},{w},{n},{e});
    );
    out geom;
    """
    data = _overpass_post(query)
    araca_box = box(ARACA_BBOX[1], ARACA_BBOX[0], ARACA_BBOX[3], ARACA_BBOX[2])

    araca_geoms: List[Any] = []
    grouped: Dict[str, Dict[str, Any]] = {}

    if data and data.get("elements"):
        for el in data["elements"]:
            tags = el.get("tags") or {}
            geom = _element_to_geom(el)
            if geom is None or geom.is_empty:
                continue

            # Ignora vias/prédios/comércios que compartilhem o nome do bairro/praia
            if tags.get("highway") or tags.get("building") or tags.get("shop") or tags.get("amenity"):
                continue

            raw_name = (tags.get("name") or "").strip()
            norm_name = _norm(raw_name)
            natural = tags.get("natural", "")
            wetland = tags.get("wetland", "")

            # 1) Unifica toda feição da Baía do Araçá (com ou sem acento) na entrada ISL 10
            if "araca" in norm_name or (
                geom.intersects(araca_box)
                and (natural == "mangrove" or wetland in ("mangrove", "tidalflat", "saltmarsh"))
            ):
                if geom.intersects(araca_box.buffer(0.005)):
                    araca_geoms.append(geom)
                continue

            # 2) Ilha das Cabras
            if "ilha das cabras" in norm_name:
                key = "santuario ecologico ilha das cabras"
                entry = grouped.setdefault(
                    key,
                    {
                        "nome": "Santuário Ecológico — Ilha das Cabras (Ilhabela)",
                        "isl": "8–9 (Costão / Área Protegida)",
                        "categoria": "unidade_conservacao",
                        "geoms": [],
                    },
                )
                entry["geoms"].append(geom)
                continue

            # 3) Demais manguezais / planícies de maré (ISL 10)
            if natural == "mangrove" or wetland in ("mangrove", "tidalflat", "saltmarsh"):
                nome = f"Manguezal / Planície de Maré — {_clean_name(raw_name)}" if raw_name else "Manguezal / Planície de Maré (Canal)"
                key = _norm(nome)
                entry = grouped.setdefault(key, {"nome": nome, "isl": "10", "categoria": "manguezal", "geoms": []})
                entry["geoms"].append(geom)
                continue

            # 4) Praias nomeadas (nodes, ways e relations)
            if natural == "beach" and raw_name:
                nome = _clean_name(raw_name)
                key = _norm(nome)
                entry = grouped.setdefault(
                    key,
                    {
                        "nome": nome,
                        "isl": "3–5 (Validar na Carta SAO)",
                        "categoria": "praia",
                        "geoms": [],
                    },
                )
                entry["geoms"].append(geom)
    elif AREAS_PATH.exists():
        print("Overpass indisponível: reaproveitando e limpando o arquivo local existente.")
        old_fc = json.loads(AREAS_PATH.read_text(encoding="utf-8"))
        for feat in old_fc.get("features", []):
            props = feat.get("properties") or {}
            geom = shape(feat["geometry"])
            raw_name = str(props.get("nome", "")).strip()
            norm_name = _norm(raw_name)
            if "araca" in norm_name:
                araca_geoms.append(geom)
                continue
            nome = _clean_name(raw_name)
            key = _norm(nome)
            entry = grouped.setdefault(
                key,
                {
                    "nome": nome,
                    "isl": props.get("ISL", "3–5 (Validar na Carta SAO)"),
                    "categoria": props.get("categoria", "praia"),
                    "geoms": [],
                },
            )
            entry["geoms"].append(geom)

    # Garante presença dos alvos prioritários do continente/canal
    for nome, isl, cat, lat, lon, radius in GUARANTEED_TARGETS:
        key = _norm(nome)
        already = False
        if "barequecaba" in key:
            already = any("barequecaba" in k for k in grouped.keys())
        elif "porto grande" in key:
            already = any("porto grande" in k for k in grouped.keys())
        elif "guaeca" in key:
            already = any("guaeca" in k for k in grouped.keys())
        elif "cebimar" in key:
            already = any("cebimar" in k or "segredo" in k or "praia grande" in k for k in grouped.keys())
        elif "ilha das cabras" in key:
            already = any("ilha das cabras" in k for k in grouped.keys())

        if not already:
            grouped[key] = {
                "nome": nome,
                "isl": isl,
                "categoria": cat,
                "geoms": [Point(lon, lat).buffer(radius, resolution=10)],
                "pre_buffered": True,
            }

    features: List[Dict[str, Any]] = []

    # 1) Baía do Araçá (ISL 10) recortada exclusivamente à baía e faixa costeira
    araca_base = Polygon(
        [
            (-45.4105, -23.8178),
            (-45.4005, -23.8178),
            (-45.4005, -23.8105),
            (-45.4105, -23.8105),
            (-45.4105, -23.8178),
        ]
    )
    araca_raw = unary_union(araca_geoms + [araca_base]).buffer(0.0012)
    araca_clean = _clip_to_coastal_band(araca_raw, inland_mask)
    features.append(
        {
            "type": "Feature",
            "properties": {
                "nome": "Baía do Araçá (Manguezal / Planície de Maré)",
                "ISL": "10",
                "categoria": "area_prioritaria_paposs",
                "fonte": "OSM + Envoltória recortada à faixa costeira (validar na Carta SAO 1:10.000)",
            },
            "geometry": _round_coords(mapping(araca_clean), 6),
        }
    )

    # 2) Demais áreas sensíveis limpas, deduplicadas e projetadas na faixa d'água
    for key in sorted(grouped.keys()):
        info = grouped[key]
        merged = unary_union(info["geoms"])
        if not info.get("pre_buffered"):
            buf = 0.0028 if all(g.geom_type == "Point" for g in info["geoms"]) else WATER_BUFFER_DEG
            merged = merged.buffer(buf)
        clean_geom = _clip_to_coastal_band(merged, inland_mask)
        if clean_geom.is_empty:
            continue
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "nome": info["nome"],
                    "ISL": info["isl"],
                    "categoria": info["categoria"],
                    "fonte": "OSM/Referência (buffer ~240 m recortado à faixa costeira)",
                },
                "geometry": _round_coords(mapping(clean_geom), 6),
            }
        )

    out_fc = {"type": "FeatureCollection", "features": features}
    AREAS_PATH.write_text(json.dumps(out_fc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSalvo: {AREAS_PATH} ({len(features)} áreas limpas, {AREAS_PATH.stat().st_size / 1024:.1f} KB)")
    for f in features:
        print(f"  - {f['properties']['nome']} [ISL: {f['properties']['ISL']}]")


if __name__ == "__main__":
    main()
