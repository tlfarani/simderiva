import json
from datetime import datetime, timezone
from typing import Any, Dict
from xml.sax.saxutils import escape

import pandas as pd


def build_slick_geojson(result: Dict[str, Any], origin_lat: float, origin_lon: float) -> Dict[str, Any]:
    features = [
        {
            "type": "Feature",
            "properties": {"tipo": "origem_vazamento", "nome": "Ponto de Origem"},
            "geometry": {"type": "Point", "coordinates": [origin_lon, origin_lat]},
        }
    ]
    for h, snap in sorted(result["snapshots"].items()):
        if not snap["slick_geojson"]:
            continue
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "tipo": "mancha_oleo",
                    "hora": h,
                    "rotulo": f"T+{h}h",
                    "area_km2": snap["area_km2"],
                    "area_ha": snap["area_ha"],
                    "vol_mar_m3": snap["vol_mar_m3"],
                    "vol_emulsionado_m3": snap["vol_emulsionado_m3"],
                    "vol_encalhado_m3": snap["vol_encalhado_m3"],
                    "vol_evaporado_m3": snap["vol_evaporado_m3"],
                    "distancia_km": snap["dist_km"],
                },
                "geometry": snap["slick_geojson"],
            }
        )
    return {"type": "FeatureCollection", "features": features}


def to_geojson_bytes(result: Dict[str, Any], origin_lat: float, origin_lon: float) -> bytes:
    fc = build_slick_geojson(result, origin_lat, origin_lon)
    return json.dumps(fc, ensure_ascii=False, indent=2).encode("utf-8")


def to_kml_bytes(result: Dict[str, Any], origin_lat: float, origin_lon: float, oil_name: str) -> bytes:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<kml xmlns="http://www.opengis.net/kml/2.2">',
        "  <Document>",
        f"    <name>Simulação de Deriva - {escape(oil_name)}</name>",
        '    <Style id="slickStyle">',
        "      <LineStyle><color>ff111111</color><width>2</width></LineStyle>",
        "      <PolyStyle><color>88222222</color></PolyStyle>",
        "    </Style>",
        "    <Placemark>",
        "      <name>Ponto de Vazamento</name>",
        f"      <Point><coordinates>{origin_lon},{origin_lat},0</coordinates></Point>",
        "    </Placemark>",
    ]

    for h, snap in sorted(result["snapshots"].items()):
        geom = snap["slick_geojson"]
        if not geom:
            continue

        rings = []
        if geom["type"] == "Polygon":
            rings = [geom["coordinates"][0]]
        elif geom["type"] == "MultiPolygon":
            rings = [poly[0] for poly in geom["coordinates"]]

        desc = (
            f"Hora: T+{h}h | Área: {snap['area_km2']} km² ({snap['area_ha']} ha) | "
            f"No mar: {snap['vol_mar_m3']} m³ | Emulsionado: {snap['vol_emulsionado_m3']} m³ | "
            f"Encalhado: {snap['vol_encalhado_m3']} m³"
        )
        lines.append("    <Placemark>")
        lines.append(f"      <name>Mancha T+{h}h</name>")
        lines.append(f"      <description>{escape(desc)}</description>")
        lines.append("      <styleUrl>#slickStyle</styleUrl>")
        lines.append("      <MultiGeometry>")
        for ring in rings:
            coord_str = " ".join(f"{lon},{lat},0" for lon, lat in ring)
            lines.append(
                "        <Polygon><outerBoundaryIs><LinearRing>"
                f"<coordinates>{coord_str}</coordinates>"
                "</LinearRing></outerBoundaryIs></Polygon>"
            )
        lines.append("      </MultiGeometry>")
        lines.append("    </Placemark>")

    lines.extend(["  </Document>", "</kml>"])
    return "\n".join(lines).encode("utf-8")


def to_csv_bytes(summary_df: pd.DataFrame) -> bytes:
    return summary_df.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")


def to_field_truth_package_bytes(
    scenario_payload: Dict[str, Any],
    result: Dict[str, Any],
    origin_lat: float,
    origin_lon: float,
) -> bytes:
    """
    Pacote padronizado (schema v1.0) pronto para importação futura no portal
    de Verdade de Campo / SimCell / ICS-201.
    """
    package = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cenario": scenario_payload,
        "resumo_horario": result["summary_df"].to_dict(orient="records"),
        "etas_areas_sensiveis": result["etas"],
        "manchas_geojson": build_slick_geojson(result, origin_lat, origin_lon),
    }
    return json.dumps(package, ensure_ascii=False, indent=2).encode("utf-8")
