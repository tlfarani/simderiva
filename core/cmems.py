import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Datasets globais do Copernicus Marine (resolução 1/12° ≈ 9 km)
# Prioridade: análise/previsão horária -> diária -> reanálise histórica (para datas antigas)
CMEMS_DATASETS = [
    ("cmems_mod_glo_phy_anfc_0.083deg_PT1H-m", "CMEMS Global Physics 1/12° (Horário)"),
    ("cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m", "CMEMS Global Physics 1/12° (Diário)"),
    ("cmems_mod_glo_phy_my_0.083deg_P1D-m", "CMEMS Global Reanalysis 1/12° (Diário)"),
]


def is_cmems_available() -> bool:
    """Verifica se o SDK oficial copernicusmarine está instalado no ambiente."""
    try:
        import copernicusmarine  # noqa: F401
        return True
    except ImportError:
        return False


def resolve_cmems_credentials(
    ui_username: Optional[str] = None,
    ui_password: Optional[str] = None,
    secrets_obj: Optional[Any] = None,
) -> Tuple[Optional[str], Optional[str], str]:
    """
    Resolve credenciais do Copernicus Marine na ordem:
    1) Campos temporários informados na interface;
    2) Streamlit Secrets ([copernicus] username / password);
    3) Variáveis de ambiente (COPERNICUSMARINE_SERVICE_USERNAME / PASSWORD).
    """
    if ui_username and ui_password:
        return ui_username.strip(), ui_password.strip(), "Interface (sessão)"

    if secrets_obj is not None:
        try:
            if "copernicus" in secrets_obj:
                sec = secrets_obj["copernicus"]
                u = sec.get("username") or sec.get("user")
                p = sec.get("password") or sec.get("pass")
                if u and p:
                    return str(u).strip(), str(p).strip(), "Streamlit Secrets"
        except Exception:
            pass

    u_env = os.environ.get("COPERNICUSMARINE_SERVICE_USERNAME")
    p_env = os.environ.get("COPERNICUSMARINE_SERVICE_PASSWORD")
    if u_env and p_env:
        return u_env.strip(), p_env.strip(), "Variável de ambiente"

    return None, None, "Não configurada"


def _fill_spatial_nans_3d(arr: np.ndarray, default_val: float = 0.0) -> np.ndarray:
    """Preenche nós terrestres (NaN) na grade 3D (T, NY, NX) propagando o nó oceânico válido mais próximo."""
    out = arr.astype(float).copy()
    if not np.isnan(out).any():
        return out

    nt, ny, nx = out.shape
    for j in range(ny):
        for i in range(nx):
            col = out[:, j, i]
            valid = ~np.isnan(col)
            if valid.any() and not valid.all():
                idx = np.where(valid)[0]
                out[:, j, i] = np.interp(np.arange(nt), idx, col[valid])

    valid_nodes = ~np.isnan(out[0])
    if not valid_nodes.any():
        return np.full_like(out, default_val)

    vj, vi = np.where(valid_nodes)
    nan_j, nan_i = np.where(~valid_nodes)
    for j, i in zip(nan_j, nan_i):
        d2 = (vj - j) ** 2 + (vi - i) ** 2
        nearest = int(np.argmin(d2))
        out[:, j, i] = out[:, vj[nearest], vi[nearest]]

    return np.nan_to_num(out, nan=default_val)


def _extract_cmems_arrays(ds: Any) -> Dict[str, Any]:
    """
    Extrai e normaliza (lats, lons, t0_utc, times_h, u_curr, v_curr) de um xarray.Dataset CMEMS.
    As variáveis uo (leste-oeste) e vo (norte-sul) já vêm em m/s no Copernicus Marine.
    """
    if "depth" in ds.dims:
        ds = ds.isel(depth=0)

    lat_name = "latitude" if "latitude" in ds.coords else "lat"
    lon_name = "longitude" if "longitude" in ds.coords else "lon"

    lats = np.asarray(ds[lat_name].values, dtype=float)
    lons = np.asarray(ds[lon_name].values, dtype=float)
    raw_times = ds["time"].values

    uo = np.asarray(ds["uo"].values, dtype=float)
    vo = np.asarray(ds["vo"].values, dtype=float)

    if uo.ndim == 2:
        uo = uo[np.newaxis, :, :]
        vo = vo[np.newaxis, :, :]

    if len(lats) > 1 and lats[0] > lats[-1]:
        lats = lats[::-1].copy()
        uo = uo[:, ::-1, :].copy()
        vo = vo[:, ::-1, :].copy()
    if len(lons) > 1 and lons[0] > lons[-1]:
        lons = lons[::-1].copy()
        uo = uo[:, :, ::-1].copy()
        vo = vo[:, :, ::-1].copy()

    # Subamostra suavemente apenas se o domínio for muito grande (> 70x70 nós) para preservar RAM no Cloud
    step_y = max(1, len(lats) // 70)
    step_x = max(1, len(lons) // 70)
    if step_y > 1 or step_x > 1:
        lats = lats[::step_y]
        lons = lons[::step_x]
        uo = uo[:, ::step_y, ::step_x]
        vo = vo[:, ::step_y, ::step_x]

    times_dt: List[datetime] = []
    for ts in raw_times:
        if isinstance(ts, datetime):
            times_dt.append(ts.replace(tzinfo=None))
        else:
            ts_ns = np.datetime64(ts, "s").astype("int64")
            times_dt.append(datetime.utcfromtimestamp(int(ts_ns)))

    t0_utc = times_dt[0]
    times_h = np.array([(dt - t0_utc).total_seconds() / 3600.0 for dt in times_dt], dtype=float)

    u_curr = _fill_spatial_nans_3d(uo, default_val=0.0)
    v_curr = _fill_spatial_nans_3d(vo, default_val=0.0)

    return {
        "curr_lats": lats,
        "curr_lons": lons,
        "curr_t0_utc": t0_utc,
        "curr_times_h": times_h,
        "u_curr": u_curr,
        "v_curr": v_curr,
        "curr_n_nodes": int(len(lats) * len(lons)),
        "curr_n_hours": int(len(times_h)),
    }


def fetch_cmems_currents_grid(
    bbox: Tuple[float, float, float, float],
    start_dt_utc: datetime,
    end_dt_utc: datetime,
    username: str,
    password: str,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """
    Consulta correntes superficiais (uo, vo) no Copernicus Marine Service (CMEMS) em resolução nativa 1/12° (~9 km).
    Retorna (dict_correntes, mensagem_status). Em caso de erro, retorna (None, motivo) para fallback limpo.
    """
    if not is_cmems_available():
        return None, "Pacote 'copernicusmarine' não instalado no ambiente (usando fallback Open-Meteo Marine)."

    if not username or not password:
        return None, "Credenciais do Copernicus Marine não informadas (usando fallback Open-Meteo Marine)."

    import copernicusmarine

    lat_min, lat_max, lon_min, lon_max = bbox
    q_start = (start_dt_utc - timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M:%S")
    q_end = (end_dt_utc + timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M:%S")

    errors: List[str] = []
    for dataset_id, label in CMEMS_DATASETS:
        try:
            ds = copernicusmarine.open_dataset(
                dataset_id=dataset_id,
                variables=["uo", "vo"],
                minimum_longitude=float(lon_min),
                maximum_longitude=float(lon_max),
                minimum_latitude=float(lat_min),
                maximum_latitude=float(lat_max),
                start_datetime=q_start,
                end_datetime=q_end,
                minimum_depth=0.0,
                maximum_depth=1.5,
                username=username,
                password=password,
            )
            try:
                if ds.sizes.get("time", 0) < 2:
                    errors.append(f"{dataset_id}: menos de 2 passos temporais retornados.")
                    continue
                arrays = _extract_cmems_arrays(ds)
                arrays["curr_source"] = label
                arrays["curr_dataset_id"] = dataset_id
                return arrays, f"Correntes carregadas via {label} ({arrays['curr_n_nodes']} nós ~9 km)."
            finally:
                try:
                    ds.close()
                except Exception:
                    pass
        except Exception as exc:
            errors.append(f"{dataset_id}: {str(exc)[:140]}")

    return None, "Falha ao consultar Copernicus Marine (fallback Open-Meteo ativo): " + " | ".join(errors)
