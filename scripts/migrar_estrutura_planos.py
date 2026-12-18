import json
import shutil
from pathlib import Path
from typing import Any

import requests
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

DATA_DIR = Path("data")
PLANS_DIR = DATA_DIR / "planos"
PAPOSS_DIR = PLANS_DIR / "sao_sebastiao"
BR_COAST_PATH = DATA_DIR / "costa_brasil.geojson"

IBGE_URLS = [
    "https://servicodados.ibge.gov.br/api/v3/malhas/paises/BR?formato=application/vnd.geo+json&qualidade=intermediaria",
    "https://servicodados.ibge.gov.br/api/v3/malhas/paises/BR?formato=application/vnd.geo+json&qualidade=minima",
]
HEADERS = {"User-Agent": "SimDeriva-IBAMA/1.0 (https://github.com/tlfarani/simderiva)"}


def _round_coords(obj: Any, ndigits: int = 5) -> Any:
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, (list, tuple)):
        return [_round_coords(x, ndigits) for x in obj]
    if isinstance(obj, dict):
        return {k: _round_coords(v, ndigits) for k, v in obj.items()}
    return obj


def migrate_paposs():
    PAPOSS_DIR.mkdir(parents=True, exist_ok=True)
    file_map = {
        "costa.geojson": "costa.geojson",
        "areas_sensiveis.geojson": "areas_sensiveis.geojson",
        "poligonal_paposs_oficial.geojson": "poligonal.geojson",
    }

    moved = []
    for src_name, dst_name in file_map.items():
        src = DATA_DIR / src_name
        dst = PAPOSS_DIR / dst_name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            moved.append(f"{src} -> {dst}")
        elif dst.exists():
            moved.append(f"{dst} (já existente)")
        else:
            print(f"  [Aviso] {src} não encontrado — pulando.")

    meta = {
        "name": "PAPOSS — Porto de São Sebastião (SP)",
        "short_name": "PAPOSS",
        "description": "Plano de Área do Porto Organizado de São Sebastião (Canal de São Sebastião / Ilhabela).",
        "center_lat": -23.81500,
        "center_lon": -45.39000,
        "default_zoom": 12,
        "poligonal_style": "paposs_anexos",
        "ato_normativo": "Portaria MINFRA nº 584/2019 (poligonais.github.io/Sao-Sebastiao)",
    }
    meta_path = PAPOSS_DIR / "meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Migração do PAPOSS concluída:")
    for item in moved:
        print(f"  - {item}")
    print(f"  - {meta_path}")


def download_brazil_coast(simplify_deg: float = 0.004):
    """Baixa a malha oficial do Brasil (IBGE) simplificada para uso rápido no Modo Nacional."""
    if BR_COAST_PATH.exists():
        print(f"\nLinha de costa nacional já existe: {BR_COAST_PATH} ({BR_COAST_PATH.stat().st_size / 1024:.1f} KB)")
        return

    raw_gj = None
    for url in IBGE_URLS:
        try:
            print(f"\nBaixando malha nacional do IBGE: {url} ...")
            resp = requests.get(url, headers=HEADERS, timeout=60)
            resp.raise_for_status()
            raw_gj = resp.json()
            break
        except Exception as exc:
            print(f"  Falha em {url}: {exc}")

    if not raw_gj:
        print("Não foi possível baixar a malha do IBGE agora. Você pode rodar este script novamente mais tarde.")
        return

    geoms = []
    feats = raw_gj.get("features", []) if raw_gj.get("type") == "FeatureCollection" else [raw_gj]
    for f in feats:
        g_raw = f.get("geometry") if isinstance(f, dict) and "geometry" in f else f
        if not g_raw:
            continue
        g = shape(g_raw)
        if not g.is_valid:
            g = g.buffer(0)
        geoms.append(g)

    merged = unary_union(geoms).simplify(simplify_deg, preserve_topology=True)
    if not merged.is_valid:
        merged = merged.buffer(0)

    out_fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "nome": "Território Brasileiro (IBGE — Simplificado para SimDeriva)",
                    "fonte": "IBGE API Malhas v3",
                },
                "geometry": _round_coords(mapping(merged), 5),
            }
        ],
    }
    BR_COAST_PATH.write_text(json.dumps(out_fc, ensure_ascii=False), encoding="utf-8")
    print(f"Salvo: {BR_COAST_PATH} ({BR_COAST_PATH.stat().st_size / 1024:.1f} KB)")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PLANS_DIR.mkdir(parents=True, exist_ok=True)
    migrate_paposs()
    download_brazil_coast()
    print("\nPronto! Para adicionar novos Planos de Área no futuro (ex.: Santos, Suape, Paranaguá),")
    print("basta criar uma subpasta em data/planos/<nome>/ contendo meta.json, costa.geojson,")
    print("areas_sensiveis.geojson e poligonal.geojson.")


if __name__ == "__main__":
    main()
