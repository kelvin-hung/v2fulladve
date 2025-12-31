from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import math

DEFAULT_PARAMS = dict(
    H=30.0,
    dx=50.0, dy=50.0,
    mu=1.0e-3,
    spread_c=1.0,
    D0=0.0,
    anisD=1.0,
    mob_exp=1.0,
    eps_h=1e-6,
    Sgr_max=0.25,
    C_L=1.5,
    cfl=0.35,
    max_substeps=2000,
    well_sigma_cells=2.0,
    sink_sigma_cells=3.0,
)

@dataclass
class ForwardResult:
    t: np.ndarray
    q_m3_day: np.ndarray
    sg_list: list[np.ndarray]
    h_list: list[np.ndarray]
    p_list: list[np.ndarray] | None
    area: np.ndarray
    r_eq: np.ndarray
    mass_m3: np.ndarray
    meta: dict

def _nan_mask(phi: np.ndarray, k: np.ndarray):
    return np.isfinite(phi) & np.isfinite(k) & (phi > 0) & (k > 0)

def prepare_phi_k(phi: np.ndarray, k: np.ndarray, mask: np.ndarray | None = None):
    phi = np.asarray(phi, dtype=np.float32)
    k = np.asarray(k, dtype=np.float32)
    if phi.ndim != 2 or k.ndim != 2:
        raise ValueError("phi and k must be 2D")
    if phi.shape != k.shape:
        raise ValueError(f"phi shape {phi.shape} != k shape {k.shape}")
    m = _nan_mask(phi, k)
    if mask is not None:
        m = m & np.asarray(mask).astype(bool)

    lk = np.full_like(k, np.nan, dtype=np.float32)
    lk[m] = np.log10(k[m])
    lk_min = float(np.nanmin(lk))
    lk_max = float(np.nanmax(lk))
    denom = (lk_max - lk_min) if np.isfinite(lk_max - lk_min) and lk_max > lk_min else 1.0
    k_norm = np.zeros_like(k, dtype=np.float32)
    k_norm[m] = (lk[m] - lk_min) / denom
    return phi, k_norm, m

def choose_well_ij(k_norm: np.ndarray, mask: np.ndarray, mode: str = "max_k", ij=None):
    nx, ny = k_norm.shape
    if mode == "center":
        wi, wj = nx // 2, ny // 2
        if not mask[wi, wj]:
            ii, jj = np.where(mask)
            d2 = (ii - wi) ** 2 + (jj - wj) ** 2
            idx = int(np.argmin(d2))
            return int(ii[idx]), int(jj[idx])
        return int(wi), int(wj)
    if mode == "manual":
        if ij is None:
            raise ValueError("manual requires ij=(i,j)")
        wi, wj = int(ij[0]), int(ij[1])
        wi = int(np.clip(wi, 0, nx - 1))
        wj = int(np.clip(wj, 0, ny - 1))
        if not mask[wi, wj]:
            raise ValueError("manual well is inactive")
        return wi, wj

    kn = np.where(mask, k_norm, -np.inf)
    flat = int(np.argmax(kn))
    wi, wj = np.unravel_index(flat, kn.shape)
    return int(wi), int(wj)

def _gaussian_kernel(nx, ny, wi, wj, sigma_cells: float, mask: np.ndarray):
    ii = np.arange(nx)[:, None]
    jj = np.arange(ny)[None, :]
    sig2 = float(max(sigma_cells, 1e-6)) ** 2
    w = np.exp(-((ii - wi) ** 2 + (jj - wj) ** 2) / (2.0 * sig2)).astype(np.float32)
    w = np.where(mask, w, 0.0)
    s = float(w.sum())
    if s <= 0:
        w[wi, wj] = 1.0
        s = float(w.sum())
    return w / s

def land_residual_sgr(sgmax: np.ndarray, Sgr_max: float, C_L: float):
    sgmax = np.clip(sgmax, 0.0, 1.0)
    return Sgr_max * (C_L * sgmax) / (1.0 + C_L * sgmax + 1e-12)

def _fv_step_height(h, phi, k, mask, dt_day, params):
    H = float(params["H"])
    dx = float(params["dx"]); dy = float(params["dy"])
    spread_c = float(params["spread_c"])
    mu = float(params["mu"])
    D0 = float(params["D0"])
    anisD = float(params["anisD"])
    mob_exp = float(params["mob_exp"])
    eps_h = float(params["eps_h"])

    hclip = np.clip(h, 0.0, H)
    s = hclip / (H + eps_h)
    mob = np.power(np.maximum(s, 0.0), mob_exp).astype(np.float32)

    A = (spread_c * k * mob / max(mu, 1e-12)).astype(np.float32)
    A = np.where(mask, A, 0.0)

    def harm(a, b):
        return 2.0 * a * b / (a + b + 1e-12)

    Axp = np.zeros_like(h); Axm = np.zeros_like(h)
    Ayp = np.zeros_like(h); Aym = np.zeros_like(h)

    Axp[:-1, :] = harm(A[:-1, :], A[1:, :])
    Axm[1:, :]  = harm(A[1:, :],  A[:-1, :])
    Ayp[:, :-1] = harm(A[:, :-1], A[:, 1:])
    Aym[:, 1:]  = harm(A[:, 1:],  A[:, :-1])

    dhx_p = np.zeros_like(h); dhx_m = np.zeros_like(h)
    dhy_p = np.zeros_like(h); dhy_m = np.zeros_like(h)

    dhx_p[:-1, :] = (h[1:, :] - h[:-1, :]) / dx
    dhx_m[1:, :]  = (h[1:, :] - h[:-1, :]) / dx
    dhy_p[:, :-1] = (h[:, 1:] - h[:, :-1]) / dy
    dhy_m[:, 1:]  = (h[:, 1:] - h[:, :-1]) / dy

    Fx_p = Axp * dhx_p
    Fx_m = Axm * dhx_m
    Fy_p = Ayp * dhy_p
    Fy_m = Aym * dhy_m * anisD

    div = np.zeros_like(h)
    div += Fx_p
    div -= Fx_m
    div += Fy_p
    div -= Fy_m

    if D0 > 0:
        lap = np.zeros_like(h)
        lap[1:-1, :] += (h[2:, :] - 2*h[1:-1, :] + h[:-2, :]) / (dx*dx)
        lap[:, 1:-1] += (h[:, 2:] - 2*h[:, 1:-1] + h[:, :-2]) / (dy*dy)
        div += D0 * lap

    h_new = h + dt_day * div / np.maximum(phi, 1e-8)
    h_new = np.where(mask, h_new, np.nan)
    return h_new

def _stable_dt(phi, k, mask, params, h):
    dx = float(params["dx"]); dy = float(params["dy"])
    cfl = float(params["cfl"])
    spread_c = float(params["spread_c"])
    mu = float(params["mu"])
    anisD = float(params["anisD"])
    mob_exp = float(params["mob_exp"])
    H = float(params["H"])
    eps_h = float(params["eps_h"])

    hclip = np.clip(h, 0.0, H)
    s = hclip / (H + eps_h)
    mob = np.power(np.maximum(s, 0.0), mob_exp).astype(np.float32)
    A = (spread_c * k * mob / max(mu, 1e-12)).astype(np.float32)
    A = np.where(mask, A, 0.0)
    Amax = float(np.nanmax(A)) if np.any(mask) else 0.0
    if not np.isfinite(Amax) or Amax <= 0:
        return 1e9
    dt_x = dx*dx / (4.0 * Amax + 1e-12)
    dt_y = dy*dy / (4.0 * Amax * anisD + 1e-12)
    return cfl * float(min(dt_x, dt_y))

def run_forward_height(
    phi: np.ndarray,
    k: np.ndarray,
    t_days: np.ndarray,
    q_m3_day: np.ndarray,
    params: dict | None = None,
    mask: np.ndarray | None = None,
    well_mode: str = "max_k",
    well_ij: tuple[int,int] | None = None,
    thr_area: float = 0.02,
    return_pressure: bool = False,
):
    if params is None:
        params = dict(DEFAULT_PARAMS)
    else:
        tmp = dict(DEFAULT_PARAMS); tmp.update(params); params = tmp

    phi = np.asarray(phi, dtype=np.float32)
    k = np.asarray(k, dtype=np.float32)
    t = np.asarray(t_days, dtype=np.float64).reshape(-1)
    q = np.asarray(q_m3_day, dtype=np.float64).reshape(-1)

    if t.size != q.size:
        raise ValueError("t_days and q_m3_day must have same length")
    if t.size < 2:
        raise ValueError("Need at least 2 time points")
    if np.any(np.diff(t) <= 0):
        raise ValueError("t_days must be strictly increasing")

    phi2, k_norm, m = prepare_phi_k(phi, k, mask=mask)
    if well_mode == "manual" and well_ij is None:
        raise ValueError("manual well_mode needs well_ij")
    wi, wj = choose_well_ij(k_norm, m, well_mode, ij=well_ij)

    nx, ny = phi.shape
    H = float(params["H"])
    dx = float(params["dx"]); dy = float(params["dy"])

    w_inj = _gaussian_kernel(nx, ny, wi, wj, float(params["well_sigma_cells"]), m)
    w_sink = _gaussian_kernel(nx, ny, wi, wj, float(params["sink_sigma_cells"]), m)

    h = np.zeros_like(phi, dtype=np.float32)
    hmax = np.zeros_like(phi, dtype=np.float32)

    sg_list = []
    h_list = []
    p_list = [] if return_pressure else None

    area = np.zeros_like(t, dtype=np.float64)
    r_eq = np.zeros_like(t, dtype=np.float64)
    mass = np.zeros_like(t, dtype=np.float64)

    def snapshot(idx):
        sg = np.clip(h / H, 0.0, 1.0)
        sg = np.where(m, sg, np.nan)
        plume = (sg > float(thr_area)) & m
        a = float(np.sum(plume))
        area[idx] = a
        r_eq[idx] = math.sqrt(a / math.pi) if a > 0 else 0.0
        mass[idx] = float(np.nansum(phi2 * h * dx * dy))
        sg_list.append(sg.astype(np.float32))
        h_list.append(h.copy())

    snapshot(0)

    max_sub = int(params["max_substeps"])
    for n in range(t.size - 1):
        dt_interval = float(t[n+1] - t[n])
        if dt_interval <= 0:
            continue
        qn = float(q[n])
        dV = qn * dt_interval

        dt_stable = _stable_dt(phi2, k, m, params, h)
        nsub = int(max(1, math.ceil(dt_interval / max(1e-9, dt_stable))))
        nsub = int(min(nsub, max_sub))
        dt = dt_interval / nsub
        dV_sub = dV / nsub

        for _ in range(nsub):
            hmax = np.maximum(hmax, np.clip(h, 0.0, H))
            sgr = land_residual_sgr(np.clip(hmax / H, 0.0, 1.0), float(params["Sgr_max"]), float(params["C_L"]))
            h_trap = (sgr * H).astype(np.float32)
            h = np.maximum(h, h_trap)

            denom = np.maximum(phi2 * dx * dy, 1e-8).astype(np.float32)

            if dV_sub > 0:
                dh = (dV_sub * w_inj / denom).astype(np.float32)
                h = np.minimum(h + dh, H)
            elif dV_sub < 0:
                mobile = np.maximum(h - h_trap, 0.0)
                wmob = w_sink * mobile
                s = float(np.nansum(wmob))
                if s > 0:
                    wtake = (wmob / s).astype(np.float32)
                    dh = ((-dV_sub) * wtake / denom).astype(np.float32)
                    h = h - dh
                h = np.maximum(h, h_trap)
                h = np.maximum(h, 0.0)

            h = _fv_step_height(h, phi2, k, m, dt, params)
            h = np.where(m, h, np.nan)
            h = np.clip(h, 0.0, H).astype(np.float32)
            hmax = np.maximum(hmax, np.clip(h, 0.0, H))

        snapshot(n+1)

    meta = dict(
        well_ij=(int(wi), int(wj)),
        active_cells=int(np.sum(m)),
        params=params,
        model="height_FV_Land_CFL",
    )
    return ForwardResult(
        t=t.astype(np.float64),
        q_m3_day=q.astype(np.float64),
        sg_list=sg_list,
        h_list=h_list,
        p_list=p_list,
        area=area,
        r_eq=r_eq,
        mass_m3=mass,
        meta=meta,
    )
