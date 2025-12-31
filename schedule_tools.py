from __future__ import annotations
import numpy as np
import pandas as pd

def build_cycles_schedule(
    total_days: float = 365.0,
    dt_days: float = 1.0,
    inj_ton_day: float = 2000.0,
    wdr_ton_day: float = 1500.0,
    inj_days: int = 30,
    shut_days: int = 5,
    wdr_days: int = 20,
    rest_days: int = 5,
    start_with_injection: bool = True,
):
    t = np.arange(0.0, total_days + 1e-9, dt_days, dtype=float)
    q = np.zeros_like(t, dtype=float)

    cycle = [inj_days, shut_days, wdr_days, rest_days]
    rates = [inj_ton_day, 0.0, -abs(wdr_ton_day), 0.0]
    if not start_with_injection:
        cycle = cycle[1:] + cycle[:1]
        rates = rates[1:] + rates[:1]

    idx = 0
    while idx < len(t):
        for dur, r in zip(cycle, rates):
            if dur <= 0:
                continue
            j = min(len(t), idx + int(round(dur / dt_days)))
            q[idx:j] = r
            idx = j
            if idx >= len(t):
                break
    return pd.DataFrame({"t_days": t, "q_ton_day": q})

def schedule_from_csv(df: pd.DataFrame):
    cols = {c.lower().strip(): c for c in df.columns}

    tcol = None
    for key in ["t_days", "t", "time", "day", "days"]:
        if key in cols:
            tcol = cols[key]
            break
    if tcol is None:
        raise ValueError("Need time column: t_days (or t)")

    qton = None
    qm3 = None
    for key in ["q_ton_day", "q_ton", "q_ton_per_day"]:
        if key in cols:
            qton = cols[key]; break
    for key in ["q_m3_day", "q_m3", "q_m3_per_day", "q"]:
        if key in cols:
            qm3 = cols[key]; break
    if qton is None and qm3 is None:
        raise ValueError("Need q_ton_day or q_m3_day (or q)")

    out = {"t_days": df[tcol].to_numpy(dtype=float)}
    if qton is not None:
        out["q_ton_day"] = df[qton].to_numpy(dtype=float)
    if qm3 is not None:
        out["q_m3_day"] = df[qm3].to_numpy(dtype=float)
    return out
