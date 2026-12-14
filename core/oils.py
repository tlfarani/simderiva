from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class OilSpec:
    name: str
    density_kg_m3: float
    evap_max_frac: float       # Fração máxima evaporável (0 a 1)
    evap_rate_h: float         # Constante de decaimento da evaporação (1/h)
    emuls_max_water: float     # Fração máxima de água na emulsão (0 a 0.8)
    emuls_rate_h: float        # Taxa base de emulsificação (1/h)
    spread_factor: float       # Fator relativo de espalhamento superficial
    color_hex: str
    description: str


OIL_LIBRARY: Dict[str, OilSpec] = {
    "Óleo Combustível Marítimo (Bunker / MF-380)": OilSpec(
        name="Óleo Combustível Marítimo (Bunker / MF-380)",
        density_kg_m3=980.0,
        evap_max_frac=0.08,
        evap_rate_h=0.06,
        emuls_max_water=0.72,
        emuls_rate_h=0.14,
        spread_factor=0.75,
        color_hex="#1F2937",
        description="Alta persistência, baixa evaporação e forte formação de emulsão sob agitação marinha.",
    ),
    "Óleo Cru Pesado": OilSpec(
        name="Óleo Cru Pesado",
        density_kg_m3=945.0,
        evap_max_frac=0.18,
        evap_rate_h=0.10,
        emuls_max_water=0.70,
        emuls_rate_h=0.12,
        spread_factor=0.85,
        color_hex="#4B2E1E",
        description="Persistente, moderada perda evaporativa nas primeiras horas e tendência alta a emulsificar.",
    ),
    "Óleo Cru Leve": OilSpec(
        name="Óleo Cru Leve",
        density_kg_m3=845.0,
        evap_max_frac=0.42,
        evap_rate_h=0.22,
        emuls_max_water=0.55,
        emuls_rate_h=0.08,
        spread_factor=1.15,
        color_hex="#7C3F19",
        description="Espalhamento rápido e evaporação acentuada nas primeiras 6 a 12 horas.",
    ),
    "Diesel Marítimo (MGO)": OilSpec(
        name="Diesel Marítimo (MGO)",
        density_kg_m3=840.0,
        evap_max_frac=0.65,
        evap_rate_h=0.28,
        emuls_max_water=0.10,
        emuls_rate_h=0.03,
        spread_factor=1.40,
        color_hex="#B45309",
        description="Baixa viscosidade, espalha rapidamente formando filmes finos e evapora com facilidade.",
    ),
    "Gasolina / Nafta": OilSpec(
        name="Gasolina / Nafta",
        density_kg_m3=740.0,
        evap_max_frac=0.92,
        evap_rate_h=0.65,
        emuls_max_water=0.0,
        emuls_rate_h=0.0,
        spread_factor=1.65,
        color_hex="#D97706",
        description="Volatilidade muito elevada; maior parte evapora nas primeiras horas com risco de inflamabilidade.",
    ),
}
