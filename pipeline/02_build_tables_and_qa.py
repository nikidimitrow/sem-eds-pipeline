#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nikolay Dimitrow
# SPDX-License-Identifier: Apache-2.0
"""
Step 2 of the local JEOL SEM-EDS dataset pipeline:
  1. Reads ONLY sanitized open-format exports from dataset/exports/ (.tif, .csv,
     .msa, metadata.json, tree_*.json) — zero GPL imports.
  2. Computes field-level and point-level BSE metrics, spectral QA flags,
     int32 overflow flags, Duane-Hunt cutoff diagnostics, and independent
     xraydb energy-calibration drift (dE in eV) across all 6 dates.
  3. Performs read-only cross-checks of laboratory .docx mass-% tables against
     .SP3 Quant/<El>/ChemWeight to detect misfiled or mismatched Word reports
     (no free text or operator fields are ever read or exported).
  4. Writes ML- and Hugging Face-ready Parquet + CSV tables:
       - dataset/data/fields.parquet & fields.csv
       - dataset/data/points.parquet & points.csv
       - dataset/data/spectra.parquet       (wide: 255 rows x list<int32>[2048])
       - dataset/data/spectra_long.parquet  (long: 522,240 rows, int32 counts)
       - dataset/qa/calibration_drift.csv
       - dataset/qa/docx_crosscheck.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import tifffile
import xraydb
from scipy.optimize import curve_fit

WORKSPACE = Path(__file__).resolve().parents[1]
RAW_ROOT_DEFAULT = WORKSPACE / "raw_data"
DATASET_DIR_DEFAULT = WORKSPACE / "dataset"

# Valid chemical symbols for parsing JEOL .docx mass-% tables
VALID_ELEMENTS = {
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U",
}

# Candidate isolated lines for independent xraydb calibration drift check
CALIB_CANDIDATES: list[tuple[str, str, tuple[str, ...]]] = [
    ("Mg", "Mg Ka", ("Ka1", "Ka2")),
    ("Al", "Al Ka", ("Ka1", "Ka2")),
    ("Si", "Si Ka", ("Ka1", "Ka2")),
    ("P",  "P Ka",  ("Ka1", "Ka2")),
    ("S",  "S Ka",  ("Ka1", "Ka2")),
    ("Ca", "Ca Ka", ("Ka1", "Ka2")),
    ("Ti", "Ti Ka", ("Ka1", "Ka2")),
    ("Mn", "Mn Ka", ("Ka1", "Ka2")),
    ("Fe", "Fe Ka", ("Ka1", "Ka2")),
    ("Cu", "Cu Ka", ("Ka1", "Ka2")),
    ("Zn", "Zn Ka", ("Ka1", "Ka2")),
    ("As", "As Ka", ("Ka1", "Ka2")),
    ("Ag", "Ag La", ("La1", "La2")),
    ("Sn", "Sn La", ("La1", "La2")),
    ("Ba", "Ba La", ("La1", "La2")),
    ("Au", "Au La", ("La1", "La2")),
    ("Pb", "Pb La", ("La1", "La2")),
]

# Known close peak overlaps to exclude from single-Gaussian energy calibration fits
OVERLAP_EXCLUSIONS: dict[str, set[str]] = {
    "S Ka":  {"Pb", "Mo", "Hg", "Bi"},
    "P Ka":  {"Zr", "Au", "Pt"},
    "Si Ka": {"W", "Ta", "Sr", "Rb"},
    "Ti Ka": {"Ba", "La", "Ce"},
    "Ba La": {"Ti", "Sc"},
    "As Ka": {"Pb"},
    "Pb La": {"As"},
    "Mn Ka": {"Cr"},
    "Fe Ka": {"Mn"},
    "Cu Ka": {"Zn", "W"},
    "Au La": {"Zn", "Hg"},
    "Ag La": {"Ar", "Cd", "In", "K"},
    "Sn La": {"Sb", "Ca", "K"},
    "Ca Ka": {"Sb", "Sn", "Te"},
}


def build_xraydb_centroids() -> dict[str, tuple[str, float]]:
    """Compute intensity-weighted unresolved doublet centroids (keV) directly from xraydb."""
    out: dict[str, tuple[str, float]] = {}
    for el, label, line_names in CALIB_CANDIDATES:
        lines = xraydb.xray_lines(el)
        wsum = 0.0
        esum = 0.0
        for ln in line_names:
            if ln in lines:
                e_ev = float(lines[ln].energy)
                inten = float(lines[ln].intensity)
                wsum += inten
                esum += e_ev * inten
        if wsum > 0:
            out[label] = (el, (esum / wsum) / 1000.0)
    return out


def _gauss_linear(x: np.ndarray, amp: float, mu: float, sigma: float, b0: float, b1: float) -> np.ndarray:
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2) + b0 + b1 * (x - mu)


def fit_peak_centroid(
    energy_keV: np.ndarray,
    counts: np.ndarray,
    ref_keV: float,
    fwhm_mn_eV: float = 129.0,
) -> tuple[float, float, float, float] | None:
    """
    Fit local Gaussian + linear background around ref_keV.
    Returns (mu_keV, fwhm_eV, net_height, r2) or None if weak/poor fit.
    """
    # Expected sigma from detector resolution
    fwhm_exp_ev = math.sqrt(max(3000.0, fwhm_mn_eV ** 2 + 2.5 * (ref_keV - 5.899) * 1000.0))
    sigma_exp_kev = (fwhm_exp_ev / 2.35482) / 1000.0
    half_win = max(0.11, 2.2 * sigma_exp_kev)
    mask = (energy_keV >= ref_keV - half_win) & (energy_keV <= ref_keV + half_win)
    x = energy_keV[mask]
    y = counts[mask].astype(np.float64)
    if x.size < 11:
        return None
    edge_bg = float(np.median(np.concatenate([y[:3], y[-3:]])))
    peak_idx = int(np.argmax(y))
    peak_x = float(x[peak_idx])
    net_h = float(y[peak_idx] - edge_bg)
    if net_h < 400.0 or abs(peak_x - ref_keV) > 0.06:
        return None
    try:
        p0 = [net_h, peak_x, sigma_exp_kev, edge_bg, 0.0]
        bounds = (
            [100.0, ref_keV - 0.06, sigma_exp_kev * 0.55, -1e6, -1e6],
            [y.max() * 2.0, ref_keV + 0.06, sigma_exp_kev * 1.65, y.max(), 1e6],
        )
        sigma_w = np.sqrt(np.maximum(y, 1.0))
        popt, _ = curve_fit(_gauss_linear, x, y, p0=p0, sigma=sigma_w, bounds=bounds, maxfev=4000)
        yhat = _gauss_linear(x, *popt)
        ss_res = float(np.sum((y - yhat) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        if r2 < 0.92:
            return None
        mu_kev = float(popt[1])
        fwhm_ev = float(popt[2] * 2.35482 * 1000.0)
        return mu_kev, fwhm_ev, float(popt[0]), r2
    except Exception:
        return None


def estimate_duane_hunt_keV(energy_keV: np.ndarray, counts: np.ndarray, voltage_kV: float) -> tuple[float, int]:
    """
    Compute counts above E0 (pile-up/noise indicator) and high-energy continuum cutoff
    (last channel > 10 keV where 7-channel moving mean >= 1.5 counts).
    """
    above_e0 = int(counts[energy_keV > voltage_kV].sum())
    kernel = np.ones(7, dtype=np.float64) / 7.0
    smooth = np.convolve(counts.astype(np.float64), kernel, mode="same")
    hi_mask = (energy_keV >= 10.0) & (energy_keV <= voltage_kV + 0.3)
    idxs = np.where(hi_mask & (smooth >= 1.5))[0]
    if idxs.size == 0:
        return float("nan"), above_e0
    return float(energy_keV[idxs[-1]]), above_e0


FORMULA_TOKEN_RE = re.compile(r"^([A-Z][a-z]?\d*)+$")


def is_valid_formula_token(tok: str) -> bool:
    """Return True if tok is a valid chemical element or oxide formula like SiO2, Al2O3, Pr6O11, F, Au."""
    if not tok or not FORMULA_TOKEN_RE.match(tok):
        return False
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", tok)
    if not parts:
        return False
    return all(sym in VALID_ELEMENTS for sym, _ in parts)


def formula_to_element_fractions(formula: str) -> dict[str, float]:
    """Return mass fraction of each element in a chemical formula using xraydb IUPAC atomic masses."""
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    masses: dict[str, float] = {}
    for sym, cnt_s in parts:
        cnt = int(cnt_s) if cnt_s else 1
        masses[sym] = masses.get(sym, 0.0) + cnt * float(xraydb.atomic_mass(sym))
    tot = sum(masses.values())
    if tot <= 0:
        return {}
    return {sym: m / tot for sym, m in masses.items()}


def extract_quant_from_tree(
    tree: dict,
) -> tuple[str, dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    """
    Extract quantification from sanitized tree_*.SP3.json Quant node.
    Handles BOTH JEOL element mode (ChemWeight > 0) and oxide mode (Formula + Weight > 0).
    Returns (quant_mode, elem_wt_pct, formula_wt_pct, at_pct, err_pct).
    """
    chem_wt: dict[str, float] = {}
    oxide_wt: dict[str, float] = {}
    at: dict[str, float] = {}
    err: dict[str, float] = {}
    qnode = next((c for c in tree.get("children", []) if c.get("name") == "Quant"), None)
    if not qnode:
        return "none", {}, {}, {}, {}
    for el_node in qnode.get("children", []):
        children = {c.get("name"): c.get("value") for c in el_node.get("children", []) if isinstance(c, dict)}
        if "ChemWeight" not in children:
            continue
        el = str(el_node.get("name"))
        try:
            cw = float(children.get("ChemWeight") or 0.0)
            ow = float(children.get("Weight") or 0.0)
            form = str(children.get("Formula") or "").strip()
            if cw > 0.0:
                chem_wt[el] = cw
            if form:
                if ow > 0.0 or form == "O":
                    oxide_wt[form] = ow
            if "Mole" in children:
                at[el] = float(children["Mole"])
            if "Error" in children:
                err[el] = float(children["Error"])
        except (TypeError, ValueError):
            pass

    if sum(chem_wt.values()) > 0.0 and sum(oxide_wt.values()) <= 0.0:
        return "element", chem_wt, dict(chem_wt), at, err
    if sum(oxide_wt.values()) > 0.0:
        # Convert stoichiometric oxide wt% to elemental wt% (including stoichiometric oxygen)
        elem_wt: dict[str, float] = {}
        for form, wt_val in oxide_wt.items():
            if wt_val <= 0.0:
                continue
            fracs = formula_to_element_fractions(form)
            for sym, fr in fracs.items():
                elem_wt[sym] = elem_wt.get(sym, 0.0) + wt_val * fr
        # Keep only non-zero oxide formulas in formula_wt_pct (except explicit O=0 if needed for docx check)
        clean_formula = {k: v for k, v in oxide_wt.items() if v > 0.0}
        return "oxide", elem_wt, clean_formula, at, err
    return "none", {}, {}, at, err


def parse_jeol_docx_mass_table(docx_path: Path) -> dict[str, dict[str, float]]:
    """
    Read-only parser for JEOL Analysis Station .docx mass-% summary tables
    (both element-mode and oxide-mode headers, e.g. SiO2, Al2O3, FeO, Pr6O11).
    Returns {point_code (e.g. '001'): {formula_or_element: wt_pct}}.
    Never reads or stores free-text headers or operator names.
    """
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(docx_path) as z:
        xml_bytes = z.read("word/document.xml")
    root = ET.fromstring(xml_bytes)

    lines: list[list[str]] = []
    for p in root.findall(".//w:p", ns):
        buf: list[str] = []
        cells: list[str] = []
        for el in p.iter():
            tag = el.tag.split("}")[-1]
            if tag == "t" and el.text:
                buf.append(el.text)
            elif tag == "tab":
                cells.append("".join(buf).strip())
                buf = []
        cells.append("".join(buf).strip())
        nonempty = [c for c in cells if c != ""]
        if nonempty:
            lines.append(cells)

    headers: list[str] | None = None
    header_col_offset: int = 0
    table: dict[str, dict[str, float]] = {}
    for cells in lines:
        nonempty = [c for c in cells if c != ""]
        if nonempty and all(is_valid_formula_token(tok) for tok in nonempty):
            if headers is not None and table:
                break
            headers = nonempty
            # Record tab column index of first header token to align sparse oxide rows accurately
            header_col_offset = next(i for i, c in enumerate(cells) if c != "")
            continue
        if headers is not None:
            first = nonempty[0] if nonempty else ""
            if re.match(r"^\d{3}$", first):
                idx0 = next(i for i, c in enumerate(cells) if c == first)
                # Map values strictly by tab-column alignment relative to headers!
                row_map: dict[str, float] = {}
                val_cells = cells[idx0 + 1 :]
                # In JEOL docx, header starts after 2 tabs (blank, blank, H0, H1...) while point row has (pt, V0, V1...)
                # Some empty cells are skipped or kept as empty strings between tabs; align when len matches, else extract positional tabs
                if len(val_cells) == len(headers):
                    for col_name, raw_v in zip(headers, val_cells):
                        if raw_v and re.match(r"^-?\d+(\.\d+)?$", raw_v):
                            v = float(raw_v)
                            if v > 0.0:
                                row_map[col_name] = v
                else:
                    # Try aligning offset from header_col_offset - (idx0 + 1)
                    shift = max(0, header_col_offset - (idx0 + 1))
                    aligned = val_cells[shift:] if len(val_cells) >= shift + 1 else val_cells
                    for col_name, raw_v in zip(headers, aligned):
                        if raw_v and re.match(r"^-?\d+(\.\d+)?$", raw_v):
                            v = float(raw_v)
                            if v > 0.0:
                                row_map[col_name] = v
                if row_map and first not in table:
                    table[first] = row_map
            elif first.lower().startswith("average") and table:
                break
    return table


def compare_quant_tables(
    sp3_pts: dict[str, dict[str, float]],
    docx_pts: dict[str, dict[str, float]],
) -> tuple[bool, float, int, int]:
    """Compare {pt_code: {el: wt}} between .SP3 and .docx. Returns (is_match, max_abs_diff, n_common_pts, n_sp3_pts)."""
    if not docx_pts or not sp3_pts:
        return False, float("nan"), 0, len(sp3_pts)
    common = sorted(set(sp3_pts) & set(docx_pts))
    if len(common) != len(sp3_pts) or len(docx_pts) != len(sp3_pts):
        return False, float("nan"), len(common), len(sp3_pts)
    max_diff = 0.0
    for pt in common:
        a = sp3_pts[pt]
        b = docx_pts[pt]
        els = set(a) | set(b)
        for el in els:
            diff = abs(a.get(el, 0.0) - b.get(el, 0.0))
            if diff > max_diff:
                max_diff = diff
    return max_diff <= 0.10, round(max_diff, 4), len(common), len(sp3_pts)


def normalize_pt_code(memo: str) -> str:
    m = re.search(r"(\d+)", str(memo))
    if m:
        return f"{int(m.group(1)):03d}"
    return str(memo).strip()


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Parquet/CSV dataset tables and run independent QA.")
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT_DEFAULT)
    ap.add_argument("--dataset-dir", type=Path, default=DATASET_DIR_DEFAULT)
    args = ap.parse_args()

    raw_root = args.raw_root.resolve()
    dataset_dir = args.dataset_dir.resolve()
    exports_root = dataset_dir / "exports"
    data_dir = dataset_dir / "data"
    qa_dir = dataset_dir / "qa"
    data_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    # Load dedup manifest for raw_dir mapping (for read-only .docx cross-check)
    manifest_df = pd.read_csv(qa_dir / "dedup_manifest.csv")
    included_map = {
        row["field_uid"]: raw_root / row["rel_path"]
        for _, row in manifest_df[manifest_df["status"] == "INCLUDED"].iterrows()
    }
    export_summary = {
        r["field_uid"]: r
        for r in json.loads((qa_dir / "export_validation_summary.json").read_text(encoding="utf-8"))
    }

    print("[1/4] Building xraydb independent X-ray centroid table...")
    xray_centroids = build_xraydb_centroids()
    print(f"      Loaded {len(xray_centroids)} reference line centroids from xraydb {xraydb.__version__}")

    field_rows: list[dict] = []
    point_rows: list[dict] = []
    spectra_wide_rows: list[dict] = []
    spectra_long_chunks: list[dict] = []
    calib_rows: list[dict] = []
    sp3_quant_by_field: dict[str, dict[str, dict[str, float]]] = {}

    export_dirs = sorted(p for p in exports_root.iterdir() if p.is_dir())
    print(f"[2/4] Extracting fields, points, BSE patches, spectra (int32), and calibration drift across {len(export_dirs)} fields...")

    for fdir in export_dirs:
        field_uid = fdir.name
        meta = json.loads((fdir / "metadata.json").read_text(encoding="utf-8"))
        view = meta["view"]
        img_meta = meta["image"]
        img_txt = meta.get("img_txt") or {}
        exp_res = export_summary.get(field_uid, {})

        tif_name = img_meta["export"]
        tif_path = fdir / tif_name
        bse = tifffile.imread(tif_path)
        if bse.ndim != 2 or bse.dtype != np.uint8:
            raise RuntimeError(f"Unexpected BSE image shape/dtype in {tif_path}: {bse.shape} {bse.dtype}")
        h_px, w_px = bse.shape
        n_pix = float(bse.size)
        pct_black = float((bse == 0).sum()) / n_pix * 100.0
        pct_white = float((bse == 255).sum()) / n_pix * 100.0

        if pct_black <= 0.1:
            qa_bse_black = "PASS"
        elif pct_black <= 5.0:
            qa_bse_black = "WARN_BLACK_0.1_5PCT"
        else:
            qa_bse_black = "WARN_HIGH_BLACK_PORES_EPOXY"

        if pct_white <= 0.1:
            qa_bse_white = "PASS"
        elif pct_white <= 1.0:
            qa_bse_white = "WARN_WHITE_0.1_1PCT"
        else:
            qa_bse_white = "WARN_CLIPPED_BRIGHT_PHASE"

        field_flags: list[str] = []
        if qa_bse_black != "PASS":
            field_flags.append(qa_bse_black)
        if qa_bse_white != "PASS":
            field_flags.append(qa_bse_white)
        if exp_res.get("n_fail", 0) > 0:
            field_flags.append(f"EXPORTER_TIGHT_TOL_FAIL_{exp_res['n_fail']}")

        first_sp = next(iter((meta.get("spectra") or {}).values()))
        vac_mode = str(img_txt.get("SM_VAC_MODE", "HV"))
        vac_pa = float(img_txt.get("SM_VACUUM", 0.0) or 0.0)

        field_rows.append({
            "field_uid": field_uid,
            "session_date": meta["dataset_session_date"],
            "sample_series": meta["dataset_sample_series"],
            "material_group_hint": meta["dataset_material_group_hint"],
            "session_name": meta["input_folder"],
            "instrument_model": str(first_sp.get("instrument", "")),
            "detector_model": str(first_sp.get("detector", "")),
            "vacuum_mode": vac_mode,
            "vacuum_pa": vac_pa,
            "signal_type": str(img_meta.get("signal", img_txt.get("CM_SIGNAL", ""))),
            "voltage_kV": float(view["Volt_kV"]),
            "mag": int(view["Mag"]),
            "wd_mm": float(view["WorkD_mm"]),
            "stage_z_mm": float(view["StageZ_mm"]),
            "stage_x_mm": float(view["stage_centre_mm"][0]),
            "stage_y_mm": float(view["stage_centre_mm"][1]),
            "fov_width_um": round(float(view["fov_um"][0]), 4),
            "fov_height_um": round(float(view["fov_um"][1]), 4),
            "um_per_px": round(float(view["um_per_px"]), 8),
            "image_width_px": int(w_px),
            "image_height_px": int(h_px),
            "n_points": len(meta["points"]),
            "bse_tif_relpath": f"exports/{field_uid}/{tif_name}",
            "bse_min": int(bse.min()),
            "bse_max": int(bse.max()),
            "bse_mean": round(float(bse.mean()), 3),
            "bse_std": round(float(bse.std()), 3),
            "bse_p01": float(np.percentile(bse, 1)),
            "bse_p50": float(np.percentile(bse, 50)),
            "bse_p99": float(np.percentile(bse, 99)),
            "bse_pct_black_0": round(pct_black, 4),
            "bse_pct_white_255": round(pct_white, 4),
            "qa_bse_black_flag": qa_bse_black,
            "qa_bse_white_flag": qa_bse_white,
            "exporter_rc": int(exp_res.get("returncode", -1)),
            "exporter_n_pass": int(exp_res.get("n_pass", 0)),
            "exporter_n_warn": int(exp_res.get("n_warn", 0)),
            "exporter_n_fail": int(exp_res.get("n_fail", 0)),
            "source_asw_sha256": str(meta["project"]["sha256"]),
            "source_bmp_sha256": str(img_meta["sha256"]),
            "qa_status": "PASS" if not field_flags else "WARN",
            "qa_flags": ";".join(field_flags),
        })

        sp3_quant_by_field[field_uid] = {}

        for pt in meta["points"]:
            fname = Path(pt["file"]).name
            sp = meta["spectra"][fname]
            pt_code = normalize_pt_code(pt["memo"])
            point_uid = f"{field_uid}__P{pt_code}"

            csv_name = sp["exports"]["csv"]
            msa_name = sp["exports"]["msa"]
            tree_name = sp["exports"]["tree_json"]

            # Load exact int32 spectrum from exported open CSV
            df_sp = pd.read_csv(fdir / csv_name)
            channels = df_sp["channel"].to_numpy(dtype=np.int16)
            energy_kev = df_sp["energy_keV"].to_numpy(dtype=np.float64)
            counts_i32 = df_sp["counts"].to_numpy(dtype=np.int32)

            # Extract full Quant (element & oxide modes: wt%, formula wt%, at%, err%) from sanitized tree_*.SP3.json
            tree = json.loads((fdir / tree_name).read_text(encoding="utf-8"))
            quant_mode, wt_map, formula_wt_map, at_map, err_map = extract_quant_from_tree(tree)
            if not wt_map:
                wt_map = {k: float(v) for k, v in (sp.get("jeol_quant_mass_pct") or {}).items() if float(v) > 0}
                formula_wt_map = dict(wt_map)
            sp3_quant_by_field[field_uid][pt_code] = formula_wt_map

            # BSE grey level & neighborhood patch stats
            x_px = float(pt["position_px"][0])
            y_px = float(pt["position_px"][1])
            xi = int(np.clip(round(x_px), 0, w_px - 1))
            yi = int(np.clip(round(y_px), 0, h_px - 1))
            grey_pt = int(bse[yi, xi])
            p5 = bse[max(0, yi - 2):min(h_px, yi + 3), max(0, xi - 2):min(w_px, xi + 3)]
            p15 = bse[max(0, yi - 7):min(h_px, yi + 8), max(0, xi - 7):min(w_px, xi + 8)]

            # Spectral physics & counts metrics
            lt = float(sp["live_time_s"])
            rt = float(sp["real_time_s"])
            dt_pct = float(sp["dead_time_pct"])
            cr_jeol = float(sp["count_rate_cps"])
            total_counts = int(counts_i32.sum(dtype=np.int64))
            max_ch = int(counts_i32.max())
            u16_ovf = max_ch > 65535
            ocr_cps = total_counts / lt if lt > 0 else float("nan")
            icr_approx = ocr_cps / max(0.01, (1.0 - dt_pct / 100.0)) if lt > 0 else float("nan")
            dpar = sp.get("detector_params") or {}
            fwhm_mn = float(dpar.get("MnKaRES", 129.0))
            takeoff_deg = float(dpar.get("TakeAng", dpar.get("ElevAng", 35.0)))
            volt_kv = float(sp.get("voltage_kV", view["Volt_kV"]))
            coef_a = float(sp["calibration"]["CoefA_keV_per_channel"])
            coef_b = float(sp["calibration"]["CoefB_keV"])

            dh_est, cnt_above_e0 = estimate_duane_hunt_keV(energy_kev, counts_i32, volt_kv)

            # Independent xraydb calibration drift check on strong isolated lines
            reported_set = set(wt_map.keys())
            pt_des: list[float] = []
            for label, (el, ref_kev) in xray_centroids.items():
                if wt_map.get(el, 0.0) < 5.0:
                    continue
                if reported_set & OVERLAP_EXCLUSIONS.get(label, set()):
                    continue
                fit = fit_peak_centroid(energy_kev, counts_i32, ref_kev, fwhm_mn)
                if fit is not None:
                    mu_kev, fwhm_fit, net_h, r2 = fit
                    de_ev = (mu_kev - ref_kev) * 1000.0
                    pt_des.append(de_ev)
                    calib_rows.append({
                        "point_uid": point_uid,
                        "field_uid": field_uid,
                        "session_date": meta["dataset_session_date"],
                        "sample_series": meta["dataset_sample_series"],
                        "line": label,
                        "element": el,
                        "vendor_wt_pct": round(wt_map[el], 3),
                        "xraydb_centroid_keV": round(ref_kev, 6),
                        "measured_keV": round(mu_kev, 6),
                        "delta_e_eV": round(de_ev, 2),
                        "fitted_fwhm_eV": round(fwhm_fit, 1),
                        "net_peak_counts": round(net_h, 1),
                        "fit_r2": round(r2, 4),
                    })

            de_med = round(float(np.median(pt_des)), 2) if pt_des else float("nan")

            # QA flags per point
            if dt_pct > 40.0:
                qa_dt = "FAIL_EXTREME_DT_GT40"
            elif dt_pct > 25.0:
                qa_dt = "WARN_HIGH_DT_25_40"
            else:
                qa_dt = "PASS"

            qa_lt = "WARN_SHORT_LT_LT10S" if lt < 10.0 else "PASS"

            if grey_pt == 255:
                qa_bse_pt = "WARN_SATURATED_WHITE_255"
            elif grey_pt == 0:
                qa_bse_pt = "WARN_SATURATED_BLACK_0"
            elif float(p5.std()) > 25.0:
                qa_bse_pt = "WARN_HIGH_LOCAL_CONTRAST_BOUNDARY"
            else:
                qa_bse_pt = "PASS"

            pt_flags: list[str] = []
            for fl in (qa_dt, qa_lt, qa_bse_pt):
                if fl != "PASS":
                    pt_flags.append(fl)
            if u16_ovf:
                pt_flags.append("INFO_UINT16_OVERFLOW_PRESERVED_INT32")
            if not math.isnan(de_med) and abs(de_med) > 20.0:
                pt_flags.append("WARN_ENERGY_SHIFT_GT20EV")

            if qa_dt.startswith("FAIL"):
                qa_status = "FAIL"
            elif any(f.startswith("WARN") for f in pt_flags):
                qa_status = "WARN"
            else:
                qa_status = "PASS"

            sorted_els = sorted(wt_map.items(), key=lambda kv: -kv[1])
            top1_el, top1_wt = (sorted_els[0][0], round(sorted_els[0][1], 3)) if len(sorted_els) >= 1 else ("", float("nan"))
            top2_el, top2_wt = (sorted_els[1][0], round(sorted_els[1][1], 3)) if len(sorted_els) >= 2 else ("", float("nan"))

            point_rows.append({
                "point_uid": point_uid,
                "field_uid": field_uid,
                "session_date": meta["dataset_session_date"],
                "sample_series": meta["dataset_sample_series"],
                "material_group_hint": meta["dataset_material_group_hint"],
                "point_label": f"P{pt_code}",
                "sp3_filename": fname,
                "item_id": int(pt["item_id"]),
                "x_px": round(x_px, 2),
                "y_px": round(y_px, 2),
                "x_mm": float(pt["position_mm"][0]),
                "y_mm": float(pt["position_mm"][1]),
                "offset_x_um": round(float(pt["offset_from_centre_um"][0]), 3),
                "offset_y_um": round(float(pt["offset_from_centre_um"][1]), 3),
                "bse_grey_at_point": grey_pt,
                "bse_patch5_mean": round(float(p5.mean()), 2),
                "bse_patch5_std": round(float(p5.std()), 2),
                "bse_patch5_min": int(p5.min()),
                "bse_patch5_max": int(p5.max()),
                "bse_patch15_std": round(float(p15.std()), 2),
                "bse_point_saturated_white": bool(grey_pt == 255),
                "bse_point_saturated_black": bool(grey_pt == 0),
                "voltage_kV": volt_kv,
                "wd_mm": float(view["WorkD_mm"]),
                "takeoff_deg": takeoff_deg,
                "process_time": str(sp.get("process_time", "")),
                "fwhm_mn_ka_eV": fwhm_mn,
                "live_time_s": round(lt, 4),
                "real_time_s": round(rt, 4),
                "dead_time_pct": round(dt_pct, 2),
                "count_rate_jeol_cps": round(cr_jeol, 2),
                "ocr_cps": round(ocr_cps, 2),
                "icr_approx_cps": round(icr_approx, 2),
                "n_channels": int(counts_i32.size),
                "coef_a_keV": coef_a,
                "coef_b_keV": coef_b,
                "total_counts": total_counts,
                "max_channel_counts": max_ch,
                "uint16_overflow": bool(u16_ovf),
                "counts_above_e0_20keV": cnt_above_e0,
                "duane_hunt_est_keV": round(dh_est, 3) if not math.isnan(dh_est) else float("nan"),
                "delta_e_median_eV": de_med,
                "delta_e_n_lines": len(pt_des),
                "vendor_quant_mode": quant_mode,
                "vendor_n_elements": len(wt_map),
                "vendor_elements": ",".join(e for e, _ in sorted_els),
                "vendor_top1_el": top1_el,
                "vendor_top1_wt_pct": top1_wt,
                "vendor_top2_el": top2_el,
                "vendor_top2_wt_pct": top2_wt,
                "vendor_quant_sum_wt_pct": round(sum(wt_map.values()), 3),
                "vendor_quant_wt_pct_json": json.dumps({k: round(v, 4) for k, v in sorted_els}, ensure_ascii=False),
                "vendor_quant_formula_wt_pct_json": json.dumps({k: round(v, 4) for k, v in sorted(formula_wt_map.items(), key=lambda kv: -kv[1])}, ensure_ascii=False),
                "vendor_quant_at_pct_json": json.dumps({k: round(at_map[k], 4) for k, _ in sorted_els if k in at_map}, ensure_ascii=False),
                "vendor_quant_err_pct_json": json.dumps({k: round(err_map[k], 4) for k, _ in sorted_els if k in err_map}, ensure_ascii=False),
                "docx_crosscheck_status": "PENDING",
                "docx_max_abs_diff_wt_pct": float("nan"),
                "msa_relpath": f"exports/{field_uid}/{msa_name}",
                "csv_relpath": f"exports/{field_uid}/{csv_name}",
                "tree_json_relpath": f"exports/{field_uid}/{tree_name}",
                "qa_dead_time_flag": qa_dt,
                "qa_live_time_flag": qa_lt,
                "qa_bse_point_flag": qa_bse_pt,
                "qa_status": qa_status,
                "qa_flags": ";".join(pt_flags),
            })

            spectra_wide_rows.append({
                "point_uid": point_uid,
                "field_uid": field_uid,
                "session_date": meta["dataset_session_date"],
                "sample_series": meta["dataset_sample_series"],
                "n_channels": int(counts_i32.size),
                "coef_a_keV": coef_a,
                "coef_b_keV": coef_b,
                "live_time_s": round(lt, 4),
                "dead_time_pct": round(dt_pct, 2),
                "total_counts": total_counts,
                "max_channel_counts": max_ch,
                "counts": counts_i32.tolist(),
                "energy_keV": energy_kev.astype(np.float32).tolist(),
            })

            spectra_long_chunks.append({
                "point_uid": np.full(counts_i32.size, point_uid, dtype=object),
                "channel": channels,
                "energy_keV": energy_kev.astype(np.float32),
                "counts": counts_i32,
            })

    print("[3/4] Cross-checking EVERY raw .docx mass-% table (read-only) against .SP3 Quant (element & oxide modes)...")
    docx_rows: list[dict] = []
    field_docx_status: dict[str, tuple[str, float]] = {}

    for field_uid, raw_dir in sorted(included_map.items()):
        sp3_tbl = sp3_quant_by_field[field_uid]
        docx_files = sorted(raw_dir.glob("*.docx"))
        if not docx_files:
            field_docx_status[field_uid] = ("NO_DOCX", float("nan"))
            docx_rows.append({
                "field_uid": field_uid,
                "docx_filename": "",
                "n_sp3_points": len(sp3_tbl),
                "n_docx_points": 0,
                "status": "NO_DOCX",
                "max_abs_diff_wt_pct": "",
                "matched_sp3_field_uid": "",
            })
            continue

        best_status = "UNPARSED_DOCX"
        best_diff = float("nan")
        for dfp in docx_files:
            try:
                tbl = parse_jeol_docx_mass_table(dfp)
            except Exception:
                tbl = {}
            if not tbl:
                status, max_diff, suspected = "UNPARSED_DOCX", float("nan"), ""
            else:
                ok, max_diff, _, _ = compare_quant_tables(sp3_tbl, tbl)
                if ok:
                    status, suspected = "MATCH", field_uid
                else:
                    matched_owners = []
                    for other_uid, other_sp3 in sp3_quant_by_field.items():
                        ok2, d2, _, _ = compare_quant_tables(other_sp3, tbl)
                        if ok2:
                            matched_owners.append(f"{other_uid} (diff={d2:.3f}%)")
                    if matched_owners:
                        status, suspected = "MISFILED_DOCX", "; ".join(matched_owners)
                    else:
                        status, suspected = "MISMATCH", ""
            docx_rows.append({
                "field_uid": field_uid,
                "docx_filename": dfp.name,
                "n_sp3_points": len(sp3_tbl),
                "n_docx_points": len(tbl),
                "status": status,
                "max_abs_diff_wt_pct": max_diff if not math.isnan(max_diff) else "",
                "matched_sp3_field_uid": suspected,
            })
            if status == "MATCH":
                best_status, best_diff = "MATCH", max_diff
            elif best_status != "MATCH":
                best_status, best_diff = status, max_diff
        field_docx_status[field_uid] = (best_status, best_diff)

    # Attach docx_crosscheck_status back to point_rows
    for pr in point_rows:
        st, md = field_docx_status.get(pr["field_uid"], ("NO_DOCX", float("nan")))
        pr["docx_crosscheck_status"] = st
        pr["docx_max_abs_diff_wt_pct"] = md

    print("[4/4] Writing Parquet & CSV dataset tables and QA reports...")
    fields_df = pd.DataFrame(field_rows)
    points_df = pd.DataFrame(point_rows)
    calib_df = pd.DataFrame(calib_rows)
    docx_df = pd.DataFrame(docx_rows)

    fields_df.to_parquet(data_dir / "fields.parquet", index=False, compression="zstd")
    fields_df.to_csv(data_dir / "fields.csv", index=False)

    points_df.to_parquet(data_dir / "points.parquet", index=False, compression="zstd")
    points_df.to_csv(data_dir / "points.csv", index=False)

    # Explicit Arrow schema for lossless int32 spectra.parquet
    wide_schema = pa.schema([
        ("point_uid", pa.string()),
        ("field_uid", pa.string()),
        ("session_date", pa.string()),
        ("sample_series", pa.string()),
        ("n_channels", pa.int32()),
        ("coef_a_keV", pa.float64()),
        ("coef_b_keV", pa.float64()),
        ("live_time_s", pa.float64()),
        ("dead_time_pct", pa.float64()),
        ("total_counts", pa.int64()),
        ("max_channel_counts", pa.int32()),
        ("counts", pa.list_(pa.int32())),
        ("energy_keV", pa.list_(pa.float32())),
    ])
    wide_table = pa.Table.from_pylist(spectra_wide_rows, schema=wide_schema)
    pq.write_table(wide_table, data_dir / "spectra.parquet", compression="zstd")

    long_table = pa.table({
        "point_uid": pa.array(np.concatenate([c["point_uid"] for c in spectra_long_chunks]), type=pa.string()),
        "channel": pa.array(np.concatenate([c["channel"] for c in spectra_long_chunks]), type=pa.int16()),
        "energy_keV": pa.array(np.concatenate([c["energy_keV"] for c in spectra_long_chunks]), type=pa.float32()),
        "counts": pa.array(np.concatenate([c["counts"] for c in spectra_long_chunks]), type=pa.int32()),
    })
    pq.write_table(long_table, data_dir / "spectra_long.parquet", compression="zstd")

    calib_df.to_csv(qa_dir / "calibration_drift.csv", index=False)
    docx_df.to_csv(qa_dir / "docx_crosscheck.csv", index=False)

    # Print crisp console summary
    print(f"\n=== DATASET TABLES BUILT ===")
    print(f"fields.parquet      : {len(fields_df)} rows ({(data_dir / 'fields.parquet').stat().st_size / 1024:.1f} KiB)")
    print(f"points.parquet      : {len(points_df)} rows ({(data_dir / 'points.parquet').stat().st_size / 1024:.1f} KiB)")
    print(f"spectra.parquet     : {wide_table.num_rows} rows x 2048 int32 ({(data_dir / 'spectra.parquet').stat().st_size / 1024:.1f} KiB)")
    print(f"spectra_long.parquet: {long_table.num_rows} rows ({(data_dir / 'spectra_long.parquet').stat().st_size / 1024:.1f} KiB)")
    print(f"\n=== QA SUMMARY ===")
    print("Point QA status:", points_df["qa_status"].value_counts().to_dict())
    print("uint16 overflow (>65535) preserved in int32:", int(points_df["uint16_overflow"].sum()), f"(max={int(points_df['max_channel_counts'].max())})")
    print("DeadTime >40%:", int((points_df["dead_time_pct"] > 40).sum()), "| 25-40%:", int(((points_df["dead_time_pct"] > 25) & (points_df["dead_time_pct"] <= 40)).sum()))
    print("LiveTime <10s:", int((points_df["live_time_s"] < 10).sum()))
    print("BSE point == 255 (saturated white):", int(points_df["bse_point_saturated_white"].sum()), "| == 0 (black):", int(points_df["bse_point_saturated_black"].sum()))
    print("\n=== XRAYDB CALIBRATION DRIFT BY DATE (eV) ===")
    if not calib_df.empty:
        grp = calib_df.groupby("session_date")["delta_e_eV"].agg(["count", "median", "mean", "std", "min", "max"])
        print(grp.to_string())
    print("\n=== .DOCX CROSS-CHECK SUMMARY ===")
    print(docx_df["status"].value_counts().to_dict())
    bad_docs = docx_df[docx_df["status"] != "MATCH"]
    if not bad_docs.empty:
        print(bad_docs.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
