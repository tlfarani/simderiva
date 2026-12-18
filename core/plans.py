import json
from pathlib import Path
from typing import Any, Dict, List, Optional

DATA_DIR = Path("data")
PLANS_DIR = DATA_DIR / "planos"
NATIONAL_PLAN_ID = "__nacional__"


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def list_available_plans() -> List[Dict[str, Any]]:
    """
    Lista todos os Planos de Área configurados em data/planos/<id>/meta.json
    e acrescenta a opção Brasil — Modo Nacional.
    Mantém fallback automático para os arquivos legados de São Sebastião na raiz de data/.
    """
    plans: List[Dict[str, Any]] = []

    if PLANS_DIR.exists():
        for folder in sorted(p for p in PLANS_DIR.iterdir() if p.is_dir()):
            meta_path = folder / "meta.json"
            meta = _read_json(meta_path) if meta_path.exists() else {}
            plan_id = folder.name
            plans.append(
                {
                    "id": plan_id,
                    "name": meta.get("name", plan_id.replace("_", " ").title()),
                    "short_name": meta.get("short_name", plan_id.upper()),
                    "description": meta.get("description", ""),
                    "center_lat": float(meta.get("center_lat", -23.815)),
                    "center_lon": float(meta.get("center_lon", -45.390)),
                    "default_zoom": int(meta.get("default_zoom", 12)),
                    "poligonal_style": meta.get("poligonal_style", "generic"),
                    "dir": str(folder),
                    "is_national": False,
                }
            )

    # Retrocompatibilidade caso a migração para data/planos/ ainda não tenha sido executada
    if not plans and (DATA_DIR / "costa.geojson").exists():
        plans.append(
            {
                "id": "sao_sebastiao_legado",
                "name": "PAPOSS — Porto de São Sebastião (SP)",
                "short_name": "PAPOSS",
                "description": "Camadas carregadas da pasta data/ (rode scripts/migrar_estrutura_planos.py para organizar).",
                "center_lat": -23.81500,
                "center_lon": -45.39000,
                "default_zoom": 12,
                "poligonal_style": "paposs_anexos",
                "dir": str(DATA_DIR),
                "is_national": False,
                "legacy": True,
            }
        )

    has_br_coast = (DATA_DIR / "costa_brasil.geojson").exists()
    plans.append(
        {
            "id": NATIONAL_PLAN_ID,
            "name": "Brasil — Modo Nacional (Costa e Águas Jurisdicionais)",
            "short_name": "BRASIL",
            "description": (
                "Linha de costa nacional ativa para atendimento a manchas órfãs e projeções regionais."
                if has_br_coast
                else "Modo aberto (sem data/costa_brasil.geojson; rode scripts/migrar_estrutura_planos.py para baixar)."
            ),
            "center_lat": -14.50000,
            "center_lon": -38.50000,
            "default_zoom": 5,
            "poligonal_style": "generic",
            "dir": str(DATA_DIR),
            "is_national": True,
        }
    )
    return plans


def get_plan_by_id(plans: List[Dict[str, Any]], plan_id: str) -> Dict[str, Any]:
    for p in plans:
        if p["id"] == plan_id:
            return p
    return plans[0]


def load_plan_layers(plan: Dict[str, Any]) -> Dict[str, Optional[Dict[str, Any]]]:
    """Carrega linha de costa, áreas sensíveis e poligonal do plano selecionado."""
    if plan.get("is_national"):
        return {
            "land_geojson": _read_json(DATA_DIR / "costa_brasil.geojson"),
            "sens_geojson": None,
            "poligonal_geojson": None,
        }

    base = Path(plan["dir"])
    if plan.get("legacy"):
        return {
            "land_geojson": _read_json(base / "costa.geojson"),
            "sens_geojson": _read_json(base / "areas_sensiveis.geojson"),
            "poligonal_geojson": _read_json(base / "poligonal_paposs_oficial.geojson"),
        }

    poligonal = _read_json(base / "poligonal.geojson")
    if poligonal is None:
        poligonal = _read_json(base / "poligonal_paposs_oficial.geojson")

    return {
        "land_geojson": _read_json(base / "costa.geojson"),
        "sens_geojson": _read_json(base / "areas_sensiveis.geojson"),
        "poligonal_geojson": poligonal,
    }
