# Universal VE Height-FV + Land + CFL (Streamlit)

This repo is a **self-contained Streamlit app** that:
- Loads **NPZ (phi/k)** or **Eclipse/GRDECL decks** (DATA + INC/GRDECL uploads)
- Flattens Eclipse `INCLUDE` in a robust way (single-line, multi-line, quoted/unquoted, double quotes)
- If an INCLUDE path cannot be found, it **skips that INCLUDE block** and shows a warning (instead of crashing)
- Runs a **height-based VE** forward solver:
  - Finite-volume spreading on plume height `h(x,y,t)`
  - Land trapping via invasion-memory `hmax`
  - CFL-like automatic substepping

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Inputs
### NPZ
Keys:
- `phi`: 2D array
- `k`:   2D array
Optional:
- `mask`: 2D (0/1 or bool)

### Eclipse
Upload:
- one `.DATA` (deck) OR `.GRDECL`
- all referenced `.INC` / `.GRDECL` files (names must match basenames referenced by INCLUDE)

The loader extracts `PORO` and `PERMX` (or PERMY/PERMZ).

## Schedule CSV
Columns:
- `t_days` (strictly increasing)
- `q_ton_day` (optional) and/or `q_m3_day`
If only `q_ton_day` is provided, the app converts to `m3/day` using density in sidebar.
