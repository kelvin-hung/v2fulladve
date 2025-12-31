import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from ve_core import DEFAULT_PARAMS, prepare_phi_k, choose_well_ij, run_forward_height
from eclipse_io import load_eclipse_from_uploads
from schedule_tools import build_cycles_schedule, schedule_from_csv

st.set_page_config(page_title="VE Height FV + Land + CFL (Universal)", layout="wide")
st.title("VE height-based forward plume predictor (FV + Land trapping + CFL)")
st.caption("Universal loader: NPZ or Eclipse/GRDECL (DATA + INC/GRDECL). Robust INCLUDE parsing with warnings.")

def fig_imshow(arr, title, vmin=None, vmax=None):
    fig = plt.figure(figsize=(7.0, 4.6))
    plt.title(title)
    im = plt.imshow(arr, origin="lower", vmin=vmin, vmax=vmax)
    plt.xlabel("j"); plt.ylabel("i")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.tight_layout()
    return fig

def fig_schedule(t, q, tidx=None, ylab="q"):
    fig = plt.figure(figsize=(7.0, 4.6))
    plt.title("Schedule")
    plt.plot(t, q)
    if tidx is not None and 0 <= tidx < len(t):
        plt.axvline(t[tidx], linestyle="--")
    plt.xlabel("t (days)"); plt.ylabel(ylab)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def fig_timeseries(t, y, ylab, title):
    fig = plt.figure(figsize=(7.0, 4.6))
    plt.title(title)
    plt.plot(t, y)
    plt.xlabel("t (days)"); plt.ylabel(ylab)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def load_npz(uploaded):
    data = np.load(uploaded)
    if "phi" not in data or "k" not in data:
        raise ValueError("NPZ must contain keys: phi, k (optional mask)")
    phi = data["phi"]; k = data["k"]
    mask = data["mask"] if "mask" in data.files else None
    meta = {kk: str(data[kk]) for kk in data.files if kk not in ("phi","k","mask")}
    return phi, k, mask, meta

with st.sidebar:
    st.header("1) Input data")
    data_mode = st.radio("Load mode", ["NPZ (phi/k)", "Eclipse/GRDECL"], index=1)

    up_npz = None
    up_ecl = None
    if data_mode == "NPZ (phi/k)":
        up_npz = st.file_uploader("Upload NPZ", type=["npz"])
    else:
        up_ecl = st.file_uploader(
            "Upload Eclipse files (.DATA/.GRDECL + .INC)",
            accept_multiple_files=True,
            type=["DATA","data","GRDECL","grdecl","INC","inc","TXT","txt","IN","in"],
        )
        st.caption("Upload the deck + all INCLUDE files. Basenames must match INCLUDE names.")

    st.divider()
    st.header("2) Eclipse extract options")
    ecl_kkey = st.selectbox("k keyword", ["PERMX","PERMY","PERMZ"], index=0)
    ecl_mode = st.selectbox("2D reduction", ["layer","mean"], index=0)
    ecl_layer = st.number_input("Layer index", min_value=0, value=0, step=1)

    st.divider()
    st.header("3) Well")
    well_mode = st.selectbox("Well placement", ["max_k","center","manual"], index=0)
    manual_i = st.number_input("manual i", value=0, step=1)
    manual_j = st.number_input("manual j", value=0, step=1)

    st.divider()
    st.header("4) Schedule")
    sched_mode = st.radio("Schedule mode", ["Upload CSV", "Build cycles (ton/day)"], index=0)
    up_csv = None
    if sched_mode == "Upload CSV":
        up_csv = st.file_uploader("Upload schedule CSV", type=["csv"])
        st.caption("Columns: t_days + (q_ton_day or q_m3_day).")
    else:
        total_days = st.number_input("Total days", value=365.0)
        dt_days = st.number_input("dt (days)", value=1.0, min_value=0.1)
        inj_ton_day = st.number_input("Injection ton/day", value=2000.0)
        wdr_ton_day = st.number_input("Withdrawal ton/day", value=1500.0)
        inj_days = st.number_input("Injection days", value=30, step=1)
        shut_days = st.number_input("Shut-in days", value=5, step=1)
        wdr_days = st.number_input("Withdrawal days", value=20, step=1)
        rest_days = st.number_input("Rest days", value=5, step=1)

    st.divider()
    st.header("5) ton/day → m³/day")
    gas_density = st.number_input("Gas density kg/m³", value=40.0)
    st.caption("m³/day = (ton/day*1000)/rho")

    st.divider()
    st.header("6) Model parameters")
    use_defaults = st.checkbox("Use defaults", value=True)
    params = dict(DEFAULT_PARAMS)
    if not use_defaults:
        params["H"] = st.number_input("H (m)", value=float(params["H"]))
        params["dx"] = st.number_input("dx (m)", value=float(params["dx"]))
        params["dy"] = st.number_input("dy (m)", value=float(params["dy"]))
        params["spread_c"] = st.number_input("spread_c", value=float(params["spread_c"]))
        params["anisD"] = st.number_input("anisD", value=float(params["anisD"]))
        params["mob_exp"] = st.number_input("mob_exp", value=float(params["mob_exp"]))
        params["Sgr_max"] = st.number_input("Sgr_max", value=float(params["Sgr_max"]))
        params["C_L"] = st.number_input("C_L", value=float(params["C_L"]))
        params["cfl"] = st.number_input("cfl", value=float(params["cfl"]))
        params["well_sigma_cells"] = st.number_input("well_sigma_cells", value=float(params["well_sigma_cells"]))
        params["sink_sigma_cells"] = st.number_input("sink_sigma_cells", value=float(params["sink_sigma_cells"]))

    st.divider()
    thr_area = st.slider("Area threshold (Sg>thr)", 0.0, 0.5, 0.02, 0.01)
    run_btn = st.button("Run forward model", type="primary")


# -------------------------
# Load phi/k
# -------------------------
try:
    if data_mode == "NPZ (phi/k)":
        if up_npz is None:
            st.info("Upload NPZ to begin.")
            st.stop()
        phi, k, mask, meta = load_npz(up_npz)
        warns = []
    else:
        if not up_ecl:
            st.info("Upload Eclipse files to begin.")
            st.stop()
        out = load_eclipse_from_uploads(
            up_ecl, kkey=ecl_kkey, mode=ecl_mode, layer=int(ecl_layer)
        )
        phi, k, mask, meta, warns = out.phi2, out.k2, out.mask, out.meta, out.warnings
except Exception as e:
    st.error(f"Failed to read inputs: {e}")
    st.stop()

if warns:
    with st.expander("Eclipse INCLUDE warnings (non-fatal)"):
        for w in warns[:200]:
            st.warning(w)
        if len(warns) > 200:
            st.write(f"... {len(warns)-200} more warnings")

phi = np.asarray(phi, dtype=np.float32)
k = np.asarray(k, dtype=np.float32)

# preview
c1, c2 = st.columns(2)
with c1:
    st.subheader("phi")
    st.pyplot(fig_imshow(phi, f"phi | {phi.shape}"))
with c2:
    st.subheader("log10(k)")
    logk = np.log10(np.where(np.isfinite(k) & (k > 0), k, np.nan))
    st.pyplot(fig_imshow(logk, f"log10(k) | {k.shape}"))

# well
try:
    _, k_norm, m = prepare_phi_k(phi, k, mask=mask)
    well_ij = (int(manual_i), int(manual_j)) if well_mode == "manual" else None
    wi, wj = choose_well_ij(k_norm, m, well_mode, ij=well_ij)
    st.caption(f"Selected well (i,j)=({wi},{wj}) | active={int(m.sum())}")
except Exception as e:
    st.error(f"Well selection failed: {e}")
    st.stop()

# -------------------------
# Load schedule
# -------------------------
try:
    if sched_mode == "Upload CSV":
        if up_csv is None:
            st.info("Upload schedule CSV or choose Build cycles.")
            st.stop()
        df = pd.read_csv(up_csv)
        sch = schedule_from_csv(df)
        t_days = sch["t_days"]
        if "q_m3_day" in sch:
            q_m3_day = sch["q_m3_day"]
        else:
            q_ton_day = sch["q_ton_day"]
            q_m3_day = (q_ton_day * 1000.0) / float(gas_density)
    else:
        df = build_cycles_schedule(
            total_days=float(total_days),
            dt_days=float(dt_days),
            inj_ton_day=float(inj_ton_day),
            wdr_ton_day=float(wdr_ton_day),
            inj_days=int(inj_days),
            shut_days=int(shut_days),
            wdr_days=int(wdr_days),
            rest_days=int(rest_days),
        )
        t_days = df["t_days"].to_numpy(dtype=float)
        q_ton_day = df["q_ton_day"].to_numpy(dtype=float)
        q_m3_day = (q_ton_day * 1000.0) / float(gas_density)
except Exception as e:
    st.error(f"Failed to load schedule: {e}")
    st.stop()

st.subheader("Schedule (m³/day)")
st.pyplot(fig_schedule(t_days, q_m3_day, ylab="q (m³/day)"))

with st.expander("Download schedule"):
    out = io.BytesIO()
    pd.DataFrame({"t_days": t_days, "q_m3_day": q_m3_day}).to_csv(out, index=False)
    st.download_button("Download schedule (m³/day)", out.getvalue(), "schedule_m3_day.csv", "text/csv")
    if "q_ton_day" in locals():
        out2 = io.BytesIO()
        pd.DataFrame({"t_days": t_days, "q_ton_day": q_ton_day}).to_csv(out2, index=False)
        st.download_button("Download schedule (ton/day)", out2.getvalue(), "schedule_ton_day.csv", "text/csv")

if not run_btn:
    st.stop()

with st.spinner("Running VE height FV model..."):
    res = run_forward_height(
        phi=phi,
        k=k,
        t_days=t_days,
        q_m3_day=q_m3_day,
        params=params,
        mask=mask,
        well_mode=well_mode,
        well_ij=(int(manual_i), int(manual_j)) if well_mode == "manual" else None,
        thr_area=float(thr_area),
        return_pressure=False,
    )

st.success("Done")

Nt = len(res.sg_list)
tidx = st.slider("Select timestep (tidx)", 0, max(0, Nt - 1), 0)

L, R = st.columns(2)
with L:
    st.subheader(f"Sg | tidx={tidx}")
    st.pyplot(fig_imshow(res.sg_list[tidx], f"Sg | tidx={tidx}", vmin=0.0, vmax=1.0))
with R:
    st.subheader(f"h (m) | tidx={tidx}")
    st.pyplot(fig_imshow(res.h_list[tidx], f"h | tidx={tidx}", vmin=0.0, vmax=float(params["H"])))

c3, c4, c5 = st.columns(3)
with c3:
    st.subheader("q(t)")
    st.pyplot(fig_schedule(res.t, res.q_m3_day, tidx=tidx, ylab="q (m³/day)"))
with c4:
    st.subheader("Plume area")
    st.pyplot(fig_timeseries(res.t, res.area, "cells", "Area"))
with c5:
    st.subheader("Equivalent radius")
    st.pyplot(fig_timeseries(res.t, res.r_eq, "cells", "r_eq"))

c6, c7 = st.columns(2)
with c6:
    st.subheader("In-place gas volume")
    st.pyplot(fig_timeseries(res.t, res.mass_m3, "m³", "Gas volume"))
with c7:
    st.subheader("Meta")
    st.json(res.meta)

st.subheader("Download results")
sg_stack = np.stack([np.nan_to_num(s, nan=0.0) for s in res.sg_list], axis=0).astype(np.float32)
h_stack = np.stack([np.nan_to_num(hh, nan=0.0) for hh in res.h_list], axis=0).astype(np.float32)

buf = io.BytesIO()
np.savez_compressed(
    buf,
    sg=sg_stack,
    h=h_stack,
    t=res.t,
    q_m3_day=res.q_m3_day,
    area=res.area,
    r_eq=res.r_eq,
    mass_m3=res.mass_m3,
    phi=phi,
    k=k,
)
st.download_button("Download NPZ", buf.getvalue(), "ve_height_results.npz")

ts_csv = pd.DataFrame(
    {
        "t_days": res.t,
        "q_m3_day": res.q_m3_day,
        "area_cells": res.area,
        "r_eq_cells": res.r_eq,
        "mass_m3": res.mass_m3,
    }
).to_csv(index=False).encode("utf-8")
st.download_button("Download time series CSV", ts_csv, "ve_height_timeseries.csv", "text/csv")
