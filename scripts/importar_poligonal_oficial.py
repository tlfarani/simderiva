import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List

import requests

BASE_URL = "https://poligonais.github.io/Sao-Sebastiao/"
OUT_PATH = Path("data/poligonal_paposs_oficial.geojson")
HEADERS = {"User-Agent": "SimDeriva-IBAMA/1.0"}


def _mercator_to_wgs84_pair(x: float, y: float) -> List[float]:
    lon = (x / 20037508.34) * 180.0
    lat = (math.atan(math.exp((y / 20037508.34) * math.pi)) * 360.0 / math.pi) - 90.0
    return [round(lon, 6), round(lat, 6)]


def _reproject_coords_if_needed(coords: Any) -> Any:
    """Converte EPSG:3857 -> EPSG:4326 caso alguma camada venha em metros."""
    if not isinstance(coords, list) or not coords:
        return coords
    if isinstance(coords[0], (int, float)):
        x, y = float(coords[0]), float(coords[1])
        if abs(x) > 180.0 or abs(y) > 90.0:
            return _mercator_to_wgs84_pair(x, y)
        return [round(x, 6), round(y, 6)]
    return [_reproject_coords_if_needed(c) for c in coords]


def _extract_json_from_js(js_text: str) -> Dict[str, Any]:
    start = js_text.find("{")
    end = js_text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Objeto GeoJSON não encontrado no arquivo JS.")
    return json.loads(js_text[start : end + 1])


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"Lendo índice de camadas em {BASE_URL} ...")
    html = requests.get(BASE_URL, headers=HEADERS, timeout=30).text

    # Encontra todos os scripts de camadas gerados pelo qgis2web (exceto layers.js)
    js_files = re.findall(r'src=["\'](layers/[^"\']+\.js)["\']', html)
    layer_files = [f for f in js_files if not f.endswith("layers.js")]

    if not layer_files:
        raise RuntimeError("Nenhum arquivo de camada encontrado em layers/ no index.html.")

    all_features: List[Dict[str, Any]] = []

    for rel_path in layer_files:
        url = BASE_URL + rel_path
        print(f"  Baixando {rel_path} ...")
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()

        fc = _extract_json_from_js(resp.text)
        layer_name = Path(rel_path).stem

        for feat in fc.get("features", []):
            geom = feat.get("geometry")
            if not geom or "coordinates" not in geom:
                continue
            geom["coordinates"] = _reproject_coords_if_needed(geom["coordinates"])

            props = dict(feat.get("properties") or {})
            props["camada_origem"] = layer_name
            # Campo 'nome' padronizado para o tooltip do SimDeriva
            if "nome" not in props:
                props["nome"] = (
                    props.get("Nome")
                    or props.get("name")
                    or props.get("DESCRICAO")
                    or props.get("Tipo")
                    or layer_name
                )
            all_features.append(
                {
                    "type": "Feature",
                    "properties": props,
                    "geometry": geom,
                }
            )

    out_fc = {
        "type": "FeatureCollection",
        "metadata": {
            "fonte": BASE_URL,
            "camadas_importadas": layer_files,
        },
        "features": all_features,
    }

    OUT_PATH.write_text(json.dumps(out_fc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSalvo: {OUT_PATH} ({len(all_features)} feições extraídas de {len(layer_files)} camadas).")
    for f in layer_files:
        print(f"  - {f}")


if __name__ == "__main__":
    main()
