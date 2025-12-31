from __future__ import annotations
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

def _basename_norm(p: str) -> str:
    p = p.replace("\\", "/")
    return os.path.basename(p).strip().lower()

def _strip_comments_keep_quotes(line: str) -> str:
    line = line.split("--", 1)[0]
    line = line.split("#", 1)[0]
    return line.rstrip("\n")

def _tokenize_numeric(s: str) -> List[str]:
    return [tok for tok in re.split(r"[\s,]+", s.strip()) if tok]

def _tok_to_float(tok: str) -> Optional[float]:
    tok = tok.strip()
    if tok == "":
        return None
    if tok.upper() in ("T","F"):
        return None
    tok = tok.replace("D","E").replace("d","E")
    try:
        return float(tok)
    except Exception:
        return None

def _parse_repeat_token(tok: str) -> List[float]:
    tok = tok.strip()
    if tok == "":
        return []
    m = re.match(r"^(\d+)\*(.+)$", tok)
    if m:
        n = int(m.group(1))
        v = _tok_to_float(m.group(2))
        if v is None:
            return []
        return [v] * n
    v = _tok_to_float(tok)
    return [] if v is None else [v]

def parse_numeric_block(lines: List[str], start_idx: int) -> Tuple[np.ndarray, int]:
    vals: List[float] = []
    i = start_idx
    while i < len(lines):
        s = _strip_comments_keep_quotes(lines[i]).strip()
        if s == "":
            i += 1
            continue
        if "/" in s:
            head = s.split("/", 1)[0].strip()
            if head:
                for tok in _tokenize_numeric(head):
                    vals.extend(_parse_repeat_token(tok))
            return np.asarray(vals, dtype=np.float32), i
        for tok in _tokenize_numeric(s):
            vals.extend(_parse_repeat_token(tok))
        i += 1
    raise RuntimeError("Numeric block did not terminate with '/'.")

def _find_keyword(lines: List[str], keyword: str) -> Optional[int]:
    kw = keyword.upper()
    for i, raw in enumerate(lines):
        if _strip_comments_keep_quotes(raw).strip().upper() == kw:
            return i
    return None

def _read_array(lines: List[str], keyword: str) -> Optional[np.ndarray]:
    idx = _find_keyword(lines, keyword)
    if idx is None:
        return None
    arr, _ = parse_numeric_block(lines, idx + 1)
    return arr

def _read_dims(lines: List[str]) -> Tuple[int,int,int]:
    idx = _find_keyword(lines, "SPECGRID")
    if idx is None:
        idx = _find_keyword(lines, "DIMENS")
    if idx is None:
        raise RuntimeError("Could not find SPECGRID or DIMENS.")
    blk, _ = parse_numeric_block(lines, idx + 1)
    if blk.size < 3:
        raise RuntimeError("SPECGRID/DIMENS has <3 values.")
    return int(blk[0]), int(blk[1]), int(blk[2])

def _first_quoted_path_any(s: str) -> Optional[str]:
    m = re.search(r"'([^']+)'", s)
    if m:
        return m.group(1)
    m = re.search(r'"([^"]+)"', s)
    if m:
        return m.group(1)
    return None

def _looks_like_filename(tok: str) -> bool:
    t = tok.strip().strip(",").strip().strip("'").strip('"')
    u = t.upper()
    return (
        u.endswith(".INC") or u.endswith(".GRDECL") or u.endswith(".DATA")
        or u.endswith(".TXT") or u.endswith(".IN")
    )

def _parse_include_statement_robust(lines: List[str], i: int, max_scan: int = 80) -> Tuple[Optional[str], int]:
    raw0 = _strip_comments_keep_quotes(lines[i]).strip()

    # same-line quoted
    inc0 = _first_quoted_path_any(raw0)
    if inc0:
        # consume until '/'
        for j in range(i, min(len(lines), i + max_scan)):
            if "/" in _strip_comments_keep_quotes(lines[j]):
                return inc0, j
        return inc0, min(len(lines)-1, i + max_scan - 1)

    # same-line unquoted after INCLUDE
    m = re.match(r"(?i)^\s*INCLUDE\b(.*)$", raw0)
    rest = m.group(1) if m else ""
    rest = rest.split("/", 1)[0].strip()
    for tok in re.split(r"[\s,]+", rest):
        if not tok or tok == "/":
            continue
        tok2 = tok.strip().strip("'").strip('"')
        if _looks_like_filename(tok2) or "/" in tok2 or "\\" in tok2:
            for j in range(i, min(len(lines), i + max_scan)):
                if "/" in _strip_comments_keep_quotes(lines[j]):
                    return tok2, j
            return tok2, min(len(lines)-1, i + max_scan - 1)

    # scan forward
    endj = i
    for j in range(i + 1, min(len(lines), i + max_scan)):
        sraw = _strip_comments_keep_quotes(lines[j]).strip()
        if sraw:
            inc = _first_quoted_path_any(sraw)
            if inc:
                for k in range(j, min(len(lines), i + max_scan)):
                    if "/" in _strip_comments_keep_quotes(lines[k]):
                        return inc, k
                return inc, min(len(lines)-1, i + max_scan - 1)

            toks = [t for t in re.split(r"[\s,]+", sraw) if t]
            for tok in toks:
                if tok == "/":
                    continue
                tok2 = tok.strip().strip("'").strip('"')
                if _looks_like_filename(tok2) or "/" in tok2 or "\\" in tok2:
                    for k in range(j, min(len(lines), i + max_scan)):
                        if "/" in _strip_comments_keep_quotes(lines[k]):
                            return tok2, k
                    return tok2, min(len(lines)-1, i + max_scan - 1)

        endj = j
        if "/" in sraw:
            return None, j

    return None, endj

def flatten_deck_with_includes_from_uploads(
    entry_name: str,
    upload_text_by_name: Dict[str, str],
    max_depth: int = 60,
) -> Tuple[List[str], List[str]]:
    """Return a flattened deck (list of lines) with INCLUDEs inlined.

    Behavior is intentionally robust for public datasets:
    - INCLUDE path may appear on the next line(s)
    - Missing INCLUDE files are collected and reported together
    - INCLUDE statements without a parsable path are skipped with a warning
    """
    visited = set()
    warnings: List[str] = []
    missing: List[str] = []

    def _get_text(name: str) -> str:
        key = _basename_norm(name)
        if key not in upload_text_by_name:
            if name not in missing:
                missing.append(name)
            return ""
        return upload_text_by_name[key]

    def _flatten_lines(lines: List[str], depth: int) -> List[str]:
        if depth > max_depth:
            raise RuntimeError(f"INCLUDE expansion exceeded max_depth={max_depth}.")
        out: List[str] = []
        i = 0
        while i < len(lines):
            sraw = lines[i]
            s = _strip_comments_keep_quotes(sraw).strip()
            if s.upper().startswith("INCLUDE"):
                inc_target, end_j = _parse_include_statement_robust(lines, i)
                if not inc_target:
                    warnings.append(f"INCLUDE without path near line {i+1} in {entry_name}")
                    i += 1
                    continue

                key = _basename_norm(inc_target)
                if key in visited:
                    warnings.append(f"Skipping repeated INCLUDE '{inc_target}' (near line {i+1})")
                    i = end_j + 1
                    continue
                visited.add(key)

                inc_text = _get_text(inc_target)
                if not inc_text:
                    # Keep going; we'll raise a single aggregated error at the end.
                    i = end_j + 1
                    continue

                out.extend(_flatten_lines(inc_text.splitlines(), depth + 1))
                i = end_j + 1
                continue

            out.append(sraw)
            i += 1
        return out

    entry_key = _basename_norm(entry_name)
    if entry_key not in upload_text_by_name:
        raise RuntimeError(f"Entry deck '{entry_name}' not found in uploaded files.")
    flat = _flatten_lines(upload_text_by_name[entry_key].splitlines(), 0)

    # Report missing INCLUDEs (if any)
    if missing:
        uniq = []
        for x in missing:
            b = os.path.basename(str(x)).strip()
            if b and b not in uniq:
                uniq.append(b)
        raise RuntimeError(
            "Missing INCLUDE files referenced by the DATA deck. "
            "Please upload them too (or upload a single ZIP containing the DATA+INC/GRDECL).\n"
            + "\n".join([f"- {u}" for u in uniq])
        )

    return flat, warnings

def load_phi_k_from_grdecl_text(lines: List[str], kkey: str = "PERMX"):
    nx, ny, nz = _read_dims(lines)
    n = nx * ny * nz
    poro = _read_array(lines, "PORO")
    perm = _read_array(lines, kkey.upper())
    act  = _read_array(lines, "ACTNUM")

    if poro is None or perm is None:
        raise RuntimeError(f"Missing PORO or {kkey} in deck.")
    if poro.size != n:
        raise RuntimeError(f"PORO has {poro.size}, expected {n}")
    if perm.size != n:
        raise RuntimeError(f"{kkey} has {perm.size}, expected {n}")

    poro3 = poro.reshape((nz, ny, nx)).transpose((2, 1, 0))
    perm3 = perm.reshape((nz, ny, nx)).transpose((2, 1, 0))
    act3 = None
    if act is not None and act.size == n:
        act3 = act.reshape((nz, ny, nx)).transpose((2, 1, 0))
    return poro3, perm3, act3, (nx, ny, nz)

def to_2d(arr3: np.ndarray, layer: int = 0, mode: str = "layer") -> np.ndarray:
    if mode == "mean":
        return np.nanmean(arr3, axis=2).astype(np.float32)
    kk = int(np.clip(layer, 0, arr3.shape[2] - 1))
    return arr3[:, :, kk].astype(np.float32)

@dataclass
class EclipseLoadResult:
    phi2: np.ndarray
    k2: np.ndarray
    mask: Optional[np.ndarray]
    meta: dict
    warnings: List[str]

def load_eclipse_from_uploads(uploaded_files, kkey="PERMX", mode="layer", layer=0) -> EclipseLoadResult:
    import tempfile
    if not uploaded_files:
        raise ValueError("No files uploaded")

    # Read all as text into dict by basename
    upload_text: Dict[str, str] = {}
    names: List[str] = []
    for uf in uploaded_files:
        name = os.path.basename(uf.name)
        names.append(name)
        b = uf.getvalue()
        try:
            txt = b.decode("utf-8")
        except Exception:
            txt = b.decode("utf-8", errors="ignore")
        upload_text[_basename_norm(name)] = txt

    # Choose entry priority: .DATA then .GRDECL then first
    entry = None
    for n in names:
        if n.lower().endswith(".data"):
            entry = n; break
    if entry is None:
        for n in names:
            if n.lower().endswith(".grdecl"):
                entry = n; break
    if entry is None:
        entry = names[0]

    if entry.lower().endswith(".data"):
        flat_lines, warns = flatten_deck_with_includes_from_uploads(entry, upload_text)
    else:
        flat_lines = upload_text[_basename_norm(entry)].splitlines()
        warns = []

    poro3, perm3, act3, dims = load_phi_k_from_grdecl_text(flat_lines, kkey=kkey)
    phi2 = to_2d(poro3, layer=int(layer), mode=mode)
    k2   = to_2d(perm3, layer=int(layer), mode=mode)

    mask = None
    if act3 is not None:
        act2 = to_2d(act3, layer=int(layer), mode=mode)
        mask = (act2 > 0) & np.isfinite(phi2) & np.isfinite(k2)
        phi2 = np.where(mask, phi2, np.nan).astype(np.float32)
        k2   = np.where(mask, k2, np.nan).astype(np.float32)

    meta = dict(entry=str(entry), dims=dims, mode=mode, layer=int(layer), kkey=kkey)
    return EclipseLoadResult(phi2=phi2, k2=k2, mask=mask, meta=meta, warnings=warns)
