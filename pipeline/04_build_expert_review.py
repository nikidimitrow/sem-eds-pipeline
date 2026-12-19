#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nikolay Dimitrow
# SPDX-License-Identifier: Apache-2.0
"""
Step 4 of the local JEOL SEM-EDS dataset pipeline:
  Builds an expert mineralogical validation package for the mineralogist / expert under
  dataset/expert_review/:
    - MGU_SEM_EDS_Expert_Review_v0.1.xlsx (4 formatted sheets with embedded BSE
      crops + zoomed EDS spectra for top 25 priority cases, Excel dropdown
      validations, complete 255-point master sheet, and series/DOCX audit tab)
    - UTF-8-BOM CSV mirrors (priority_25_review.csv, all_255_points_review.csv,
      series_provenance_template.csv)
    - review_gallery.html (offline visual gallery referencing thumbnails/*.png)
    - Updates and verifies dataset/SHA256SUMS + Zero-Leak PII check.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
import pandas as pd
import tifffile

WORKSPACE = Path(__file__).resolve().parents[1]
RAW_ROOT_DEFAULT = WORKSPACE / "raw_data"
DATASET_DIR_DEFAULT = WORKSPACE / "dataset"

sys.path.insert(0, str(WORKSPACE / "vendor"))
from eds_scan.physics import ELEMENT_LINES  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_known_scanner_artifact(row: pd.Series) -> bool:
    """Exclude known eds_scan 0.1.0 minor-line/overlap false positives audited during Step 3."""
    el = str(row["candidate_element"])
    rep = set(x.strip() for x in str(row["reported_elements"]).split(",") if x.strip())
    ld = str(row["lines_detected"])
    if el == "Ag" and (re.search(r"Ag La\([^)]*,[0-9]\.[0-9]s\)", ld) or "Pb" in rep or "Ag La" not in ld):
        return True
    if el in ("Te", "Mo") and "Sn" in rep:
        return True
    if el == "W" and ("Si" in rep or "Au" in rep):
        return True
    if el == "Ba" and "Ti" in rep:
        return True
    if el == "Ti" and "Ba" in rep:
        return True
    return False


def format_comp_summary(json_str: str, max_items: int = 8) -> str:
    try:
        d = json.loads(json_str)
    except Exception:
        return ""
    items = sorted(d.items(), key=lambda kv: -float(kv[1]))[:max_items]
    return ", ".join(f"{k} {float(v):.1f}%" for k, v in items)


def select_priority_points(
    findings_df: pd.DataFrame,
    points_df: pd.DataFrame,
    target_n: int = 25,
) -> pd.DataFrame:
    """
    Select up to `target_n` diverse, physics-verified priority points with clean
    unquantified-element drops (chi2_red_after <= 2.2, primary_sigma >= 12,
    known scanner minor-line artifacts removed, <= 2 points per field).
    """
    hi = findings_df[
        (findings_df["confidence"] == "HIGH")
        & (findings_df["chi2_red_after"] <= 2.2)
        & (findings_df["delta_chi2"] >= 200.0)
        & (findings_df["primary_sigma"] >= 12.0)
    ].copy()
    hi = hi[~hi.apply(is_known_scanner_artifact, axis=1)].copy()
    hi = hi.sort_values(by=["n_lines_detected", "delta_chi2"], ascending=[False, False])

    # Group multiple clean findings on the exact same point_uid
    grouped_rows: list[dict] = []
    for puid, grp in hi.groupby("point_uid", sort=False):
        top = grp.iloc[0]
        all_cands = []
        for _, r in grp.iterrows():
            all_cands.append(
                f"{r['candidate_element']} ({r['primary_line']}, {int(r['n_lines_detected'])}L, "
                f"{r['primary_sigma']:.1f}σ, χ² {r['chi2_red_before']:.1f}→{r['chi2_red_after']:.2f})"
            )
        grouped_rows.append({
            "point_uid": puid,
            "field_uid": str(top["field_uid"]),
            "sample_series": str(top["sample_series"]),
            "session_date": str(top["session_date"]),
            "top_candidate": str(top["candidate_element"]),
            "top_primary_line": str(top["primary_line"]),
            "top_primary_keV": float(top["primary_keV"]),
            "top_n_lines": int(top["n_lines_detected"]),
            "top_sigma": float(top["primary_sigma"]),
            "top_chi2_before": float(top["chi2_red_before"]),
            "top_chi2_after": float(top["chi2_red_after"]),
            "top_delta_chi2": float(top["delta_chi2"]),
            "top_lines_detected": str(top["lines_detected"]),
            "all_clean_candidates": " | ".join(all_cands),
            "n_clean_candidates": len(grp),
            # Priority score: multi-line ore/sulfide discoveries first, then strong delta_chi2
            "_is_ore": 1 if "sulfide" in str(top.get("material_group_hint", "")).lower() else 0,
        })

    gdf = pd.DataFrame(grouped_rows)
    # Sort so multi-line hits come first, with strong delta_chi2
    gdf = gdf.sort_values(
        by=["top_n_lines", "_is_ore", "top_delta_chi2"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    selected = []
    field_counts: dict[str, int] = {}
    series_counts: dict[str, int] = {}

    # Pass 1: ensure every series with clean hits gets at least 1 representation (and ores get strong coverage)
    for _, r in gdf.iterrows():
        fuid = r["field_uid"]
        ser = r["sample_series"]
        if series_counts.get(ser, 0) == 0:
            selected.append(r)
            field_counts[fuid] = field_counts.get(fuid, 0) + 1
            series_counts[ser] = series_counts.get(ser, 0) + 1
            if len(selected) >= target_n:
                break

    selected_uids = {r["point_uid"] for r in selected}
    # Pass 2: fill remaining slots up to target_n with max 2 per field and max 5 per series
    for _, r in gdf.iterrows():
        if len(selected) >= target_n:
            break
        puid = r["point_uid"]
        fuid = r["field_uid"]
        ser = r["sample_series"]
        if puid in selected_uids:
            continue
        if field_counts.get(fuid, 0) >= 2:
            continue
        if series_counts.get(ser, 0) >= 5:
            continue
        selected.append(r)
        selected_uids.add(puid)
        field_counts[fuid] = field_counts.get(fuid, 0) + 1
        series_counts[ser] = series_counts.get(ser, 0) + 1

    sel_df = pd.DataFrame(selected)
    # Final sort: primary ore/sulfide series first, then silicate/accessory phases, by top_delta_chi2 desc
    sel_df = sel_df.sort_values(by=["_is_ore", "top_n_lines", "top_delta_chi2"], ascending=[False, False, False]).reset_index(drop=True)
    sel_df.insert(0, "review_id", [f"R{i:02d}" for i in range(1, len(sel_df) + 1)])
    return sel_df.drop(columns=["_is_ore"])


def render_point_thumbnails(
    review_id: str,
    sel_row: pd.Series,
    pt_row: pd.Series,
    field_row: pd.Series,
    dataset_dir: Path,
    thumb_dir: Path,
) -> tuple[Path, Path]:
    """Render clean BSE crop PNG (260x260) and zoomed EDS spectrum PNG (520x260)."""
    puid = str(sel_row["point_uid"])
    cand_el = str(sel_row["top_candidate"])

    bse_out = thumb_dir / f"{review_id}_{puid}_bse.png"
    eds_out = thumb_dir / f"{review_id}_{puid}_eds.png"

    # --- 1. BSE crop ---
    bse = tifffile.imread(dataset_dir / field_row["bse_tif_relpath"])
    h, w = bse.shape
    cx, cy = float(pt_row["x_px"]), float(pt_row["y_px"])
    half = 170
    x0 = int(max(0, min(w - 2 * half, round(cx) - half)))
    y0 = int(max(0, min(h - 2 * half, round(cy) - half)))
    crop = bse[y0:y0 + 2 * half, x0:x0 + 2 * half]
    um_px = float(field_row["um_per_px"])
    crop_um = crop.shape[1] * um_px

    fig, ax = plt.subplots(figsize=(2.6, 2.6), dpi=110)
    ax.imshow(crop, cmap="gray", vmin=0, vmax=255)
    ax.plot(cx - x0, cy - y0, marker="+", color="#e53e3e", markersize=11, markeredgewidth=1.8)
    ax.add_patch(plt.Circle((cx - x0, cy - y0), 13, fill=False, edgecolor="#e53e3e", linewidth=1.2))
    # Draw clean scale bar (20% of crop width rounded to nice µm value)
    raw_bar_um = crop_um * 0.25
    nice_bars = [1, 2, 5, 10, 20, 50, 100, 200, 500]
    bar_um = min(nice_bars, key=lambda b: abs(b - raw_bar_um))
    bar_px = bar_um / um_px
    bx0 = 16
    by0 = crop.shape[0] - 20
    ax.plot([bx0, bx0 + bar_px], [by0, by0], color="#f6e05e", linewidth=3.0)
    ax.text(bx0 + bar_px / 2.0, by0 - 8, f"{bar_um} µm", color="#f6e05e", fontsize=7.5,
            fontweight="bold", ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="black", alpha=0.65, edgecolor="none"))
    ax.set_title(f"{review_id} | Mag {int(field_row['mag'])}× | grey={int(pt_row['bse_grey_at_point'])}", fontsize=7.5, pad=3)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout(pad=0.25)
    fig.savefig(bse_out)
    plt.close(fig)

    # --- 2. Zoomed EDS spectrum around candidate element ---
    df_sp = pd.read_csv(dataset_dir / pt_row["csv_relpath"])
    e = df_sp["energy_keV"].to_numpy(dtype=np.float64)
    c = df_sp["counts"].to_numpy(dtype=np.float64)

    cand_lines = ELEMENT_LINES.get(cand_el, {})
    prim_e = float(sel_row["top_primary_keV"])
    det_es = [float(v[0]) for k, v in cand_lines.items() if float(v[0]) < 15.0 and abs(float(v[0]) - prim_e) <= 2.2]
    e_lo = max(0.15, min(det_es + [prim_e]) - 0.65)
    e_hi = min(14.5, max(det_es + [prim_e]) + 0.85)

    fig, ax = plt.subplots(figsize=(5.0, 2.6), dpi=110)
    mask = (e >= e_lo) & (e <= e_hi)
    ax.fill_between(e[mask], 0, c[mask], color="#cbd5e0", alpha=0.6)
    ax.plot(e[mask], c[mask], color="#1a202c", linewidth=0.95)

    # Scale y-axis nicely around the candidate peak region if a massive reported peak dominates the edge
    cand_win = (e >= max(e_lo, prim_e - 0.3)) & (e <= min(e_hi, max(det_es + [prim_e]) + 0.3))
    local_cand_max = float(c[cand_win].max()) if cand_win.any() else float(c[mask].max())
    full_max = float(c[mask].max())
    ymax = min(full_max * 1.15, max(local_cand_max * 2.2, 100.0)) if full_max > local_cand_max * 3.5 else max(full_max * 1.15, 50.0)

    rep_els = [x.strip() for x in str(pt_row["vendor_elements"]).split(",") if x.strip()]
    for el in rep_els:
        for lname, (le, _) in ELEMENT_LINES.get(el, {}).items():
            if e_lo <= le <= e_hi:
                ax.axvline(le, color="#3182ce", linestyle=":", linewidth=0.85, alpha=0.65)
                ax.text(le, ymax * 0.97, lname, color="#2b6cb0", fontsize=6.5, rotation=90, va="top", ha="right")

    for lname, (le, _) in cand_lines.items():
        if e_lo <= le <= e_hi:
            ax.axvline(le, color="#e53e3e", linestyle="--", linewidth=1.25, alpha=0.92)
            ax.text(le + 0.015, ymax * 0.88, lname, color="#c53030", fontsize=7.5, fontweight="bold", rotation=90, va="top", ha="left")

    ax.set_xlim(e_lo, e_hi)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Energy (keV)", fontsize=7.5)
    ax.set_ylabel("Counts", fontsize=7.5)
    ax.tick_params(labelsize=7)
    ax.set_title(
        f"Candidate: {cand_el} ({sel_row['top_primary_line']}, {sel_row['top_sigma']:.1f}σ) | "
        f"χ²/ndf: {sel_row['top_chi2_before']:.1f} → {sel_row['top_chi2_after']:.2f}",
        fontsize=8.0, fontweight="bold", pad=3,
    )
    ax.grid(alpha=0.25)
    fig.tight_layout(pad=0.3)
    fig.savefig(eds_out)
    plt.close(fig)

    return bse_out, eds_out


def style_sheet_header(ws, row_idx: int, col_count: int, green_start_col: int) -> None:
    hdr_blue = PatternFill("solid", fgColor="1E3A5F")
    hdr_green = PatternFill("solid", fgColor="1F6E43")
    font_white = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    thin = Side(border_style="thin", color="CBD5E0")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    ws.row_dimensions[row_idx].height = 30
    for c in range(1, col_count + 1):
        cell = ws.cell(row=row_idx, column=c)
        cell.fill = hdr_green if c >= green_start_col else hdr_blue
        cell.font = font_white
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border


def add_expert_dropdowns(ws, start_row: int, end_row: int, col_map: dict[str, int]) -> None:
    dv_class = DataValidation(
        type="list",
        formula1='"Sulfide,Sulfosalt,Native / Alloy (Au-Ag),Oxide / Hydroxide,Silicate,Phosphate / Arsenate,Carbonate,REE / Nb Accessory,Alteration / Mixture,Epoxy / Artifact / Unclear"',
        allow_blank=True,
    )
    dv_verdict = DataValidation(
        type="list",
        formula1='"CONFIRMED_REAL,LIKELY_BOUNDARY_MATRIX,OVERLAP_OR_ARTIFACT,NEEDS_REMEASUREMENT,UNCERTAIN,NO_FLAG"',
        allow_blank=True,
    )
    dv_conf = DataValidation(type="list", formula1='"High (3),Medium (2),Low (1)"', allow_blank=True)
    dv_pub = DataValidation(type="list", formula1='"YES_PUBLIC,RESTRICTED_INTERNAL,EXCLUDE"', allow_blank=True)

    ws.add_data_validation(dv_class)
    ws.add_data_validation(dv_verdict)
    ws.add_data_validation(dv_conf)
    ws.add_data_validation(dv_pub)

    for key, dv in [
        ("mineral_class", dv_class),
        ("missed_element_verdict", dv_verdict),
        ("expert_confidence", dv_conf),
        ("public_release_ok", dv_pub),
    ]:
        if key in col_map:
            col_let = get_column_letter(col_map[key])
            dv.add(f"{col_let}{start_row}:{col_let}{end_row}")


def build_excel_workbook(
    out_xlsx: Path,
    sel_df: pd.DataFrame,
    points_df: pd.DataFrame,
    fields_df: pd.DataFrame,
    docx_df: pd.DataFrame,
    clean_findings_by_pt: dict[str, str],
    thumb_paths: dict[str, tuple[Path, Path]],
) -> None:
    wb = openpyxl.Workbook()
    thin = Side(border_style="thin", color="CBD5E0")
    border_all = Border(left=thin, right=thin, top=thin, bottom=thin)
    fill_green_input = PatternFill("solid", fgColor="ECFDF3")
    fill_zebra = PatternFill("solid", fgColor="F7FAFC")
    fill_warn = PatternFill("solid", fgColor="FEF3C7")
    fill_fail = PatternFill("solid", fgColor="FEE2E2")
    fill_ok = PatternFill("solid", fgColor="DEF7EC")

    # =========================================================================
    # TAB 0: Instructions & Co-Creator Metadata
    # =========================================================================
    ws0 = wb.active
    ws0.title = "0_Инструкции"
    ws0.views.sheetView[0].showGridLines = True
    ws0.column_dimensions["A"].width = 32
    ws0.column_dimensions["B"].width = 95

    title_fill = PatternFill("solid", fgColor="1E3A5F")
    sub_fill = PatternFill("solid", fgColor="EBF4FF")

    ws0["A1"] = "Lab × GeoAI — Експертна минераложка валидация на SEM-EDS датасет (v0.1, локална чернова)"
    ws0.merge_cells("A1:B1")
    ws0["A1"].fill = title_fill
    ws0["A1"].font = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
    ws0["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws0.row_dimensions[1].height = 34

    info_rows = [
        ("Дата на генериране", date.today().isoformat()),
        ("Обхват на локалния датасет", f"{len(fields_df)} уникални SEM полета / {len(points_df)} lossless int32 EDS точки (JEOL JSM-6510(LA), 20 kV, HV)"),
        ("Поверителност", "100% локален работен файл. Личните данни за оператора (Operator / $CM_OPERATOR) са премахнати. Нищо не е публикувано."),
        ("Цел на таблицата", "Да събере експертни минерални наименования и потвърждение/отхвърляне на откритите от физичния скенер (eds_scan) пропуснати елементи."),
        ("Приоритетен работен поток (~15–20 мин.)", "Започнете от лист '1_Приоритет_Спорни' (25 най-чисти спорни точки с вградени BSE кропове и EDS спектри). Попълнете само ЗЕЛЕНИТЕ колони."),
        ("Пълен обхват (по желание)", "Лист '2_Всички_255_Точки' съдържа всички 255 точки с филтри по серия и QA статус. Лист '3_Серии_и_DOCX_Одит' е за произход на пробите (V-15) и сверка на .docx протоколите."),
        ("Цветова легенда", "СИНИ колони = автоматично извлечени инструментални/физични данни (само за четене) | ЗЕЛЕНИ колони = Ваши експертни оценки (с падащи менюта)."),
    ]
    row_i = 3
    for k, v in info_rows:
        ws0.cell(row=row_i, column=1, value=k).font = Font(name="Calibri", size=10, bold=True)
        ws0.cell(row=row_i, column=1).fill = sub_fill
        ws0.cell(row=row_i, column=2, value=v).font = Font(name="Calibri", size=10)
        ws0.cell(row=row_i, column=1).alignment = Alignment(vertical="center", wrap_text=True)
        ws0.cell(row=row_i, column=2).alignment = Alignment(vertical="center", wrap_text=True)
        ws0.cell(row=row_i, column=1).border = border_all
        ws0.cell(row=row_i, column=2).border = border_all
        ws0.row_dimensions[row_i].height = 24
        row_i += 1

    # Co-Creator Attribution Box
    row_i += 1
    ws0.cell(row=row_i, column=1, value="Данни за съавторство (Co-Creator — Zenodo / DataCite / CITATION.cff)").font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    ws0.merge_cells(start_row=row_i, start_column=1, end_row=row_i, end_column=2)
    ws0.cell(row=row_i, column=1).fill = PatternFill("solid", fgColor="1F6E43")
    ws0.row_dimensions[row_i].height = 26
    row_i += 1

    cocreator_fields = [
        ("Титла и пълно име (BG / EN)", "[Попълнете тук]"),
        ("ORCID iD (напр. 0000-0002-...)", "[Попълнете тук]"),
        ("Институция и ROR ID", 'Минно-геоложки университет „Св. Иван Рилски“ — https://ror.org/01z014940'),
        ("Роля в датасета / статията", "Co-Creator & Mineralogical Validation Lead"),
        ("Общ статут на пробите (V-15)", "[Публичен CC-BY-4.0 / Частично ограничен / Само вътрешен]"),
    ]
    for k, v in cocreator_fields:
        c1 = ws0.cell(row=row_i, column=1, value=k)
        c2 = ws0.cell(row=row_i, column=2, value=v)
        c1.font = Font(name="Calibri", size=10, bold=True)
        c1.fill = sub_fill
        c2.fill = fill_green_input
        c2.font = Font(name="Calibri", size=10)
        c1.border = border_all
        c2.border = border_all
        ws0.row_dimensions[row_i].height = 22
        row_i += 1

    # =========================================================================
    # TAB 1: Priority 25 Disputed / Unquantified Element Cases WITH EMBEDDED IMAGES
    # =========================================================================
    ws1 = wb.create_sheet("1_Приоритет_Спорни")
    headers_t1 = [
        "Review_ID",
        "BSE_Crop\n(1280×960 локален кроп)",
        "EDS_Spectrum_Zoom\n(синьо=отчетени, червено=кандидат)",
        "point_uid\n(Серия / Дата)",
        "Vendor режим &\nОтчетен състав (wt%)",
        "eds_scan кандидат\n(Пропуснат елемент & χ²/ndf)",
        "Условия & QA\n(BSE сиво, LT, DT, флагове)",
        "Експертно име на минерала\n(напр. bournonite, sphalerite)",
        "Минерален клас\n(падащо меню)",
        "Оценка за пропуснатия елемент\n(падащо меню)",
        "Увереност\n(1–3)",
        "За публичен датасет?\n(V-15)",
        "Бележки на експерта\n(парагенеза, формула, бележка)",
    ]
    green_start_t1 = 8
    ws1.append(headers_t1)
    style_sheet_header(ws1, 1, len(headers_t1), green_start_t1)
    ws1.freeze_panes = "E2"
    ws1.auto_filter.ref = f"A1:{get_column_letter(len(headers_t1))}{len(sel_df) + 1}"

    col_widths_t1 = {
        1: 11, 2: 26, 3: 50, 4: 26, 5: 32, 6: 34, 7: 22,
        8: 26, 9: 22, 10: 24, 11: 13, 12: 20, 13: 32,
    }
    for ci, w in col_widths_t1.items():
        ws1.column_dimensions[get_column_letter(ci)].width = w

    pts_idx = points_df.set_index("point_uid")
    for idx, r in sel_df.iterrows():
        excel_row = idx + 2
        puid = str(r["point_uid"])
        pt = pts_idx.loc[puid]
        qmode = str(pt["vendor_quant_mode"])
        formula_str = format_comp_summary(str(pt["vendor_quant_formula_wt_pct_json"]))
        elem_str = format_comp_summary(str(pt["vendor_quant_wt_pct_json"]))
        comp_txt = f"[{qmode}]\n{formula_str}" if qmode == "element" else f"[oxide]\n{formula_str}\n(elem: {elem_str})"

        cand_txt = (
            f"Топ: {r['top_candidate']} ({r['top_primary_line']}, {r['top_sigma']:.1f}σ)\n"
            f"χ²/ndf: {r['top_chi2_before']:.2f} → {r['top_chi2_after']:.2f} (Δχ²={r['top_delta_chi2']:.0f})\n"
            f"Линии: {r['top_lines_detected']}"
        )
        if int(r["n_clean_candidates"]) > 1:
            cand_txt += f"\nВсички: {r['all_clean_candidates']}"

        qa_txt = (
            f"QA: {pt['qa_status']}\n"
            f"BSE grey: {int(pt['bse_grey_at_point'])} (σ5={pt['bse_patch5_std']:.1f})\n"
            f"LT: {pt['live_time_s']:.1f}s | DT: {pt['dead_time_pct']:.1f}%\n"
            f"Флаг: {pt['qa_flags'] if pd.notna(pt['qa_flags']) and str(pt['qa_flags']) else 'OK'}"
        )

        row_vals = [
            r["review_id"],
            "",  # BSE image anchored here
            "",  # EDS image anchored here
            f"{puid}\nСерия: {r['sample_series']}\nДата: {r['session_date']}",
            comp_txt,
            cand_txt,
            qa_txt,
            "", "", "", "", "", "",
        ]
        for ci, val in enumerate(row_vals, 1):
            cell = ws1.cell(row=excel_row, column=ci, value=val)
            cell.font = Font(name="Calibri", size=9.5, bold=(ci == 1))
            cell.alignment = Alignment(
                horizontal="center" if ci in (1, 11) else "left",
                vertical="center",
                wrap_text=True,
            )
            cell.border = border_all
            if ci >= green_start_t1:
                cell.fill = fill_green_input
            elif ci == 7:
                if pt["qa_status"] == "FAIL":
                    cell.fill = fill_fail
                elif pt["qa_status"] == "WARN":
                    cell.fill = fill_warn
                else:
                    cell.fill = fill_ok
            elif idx % 2 == 1:
                cell.fill = fill_zebra

        ws1.row_dimensions[excel_row].height = 148
        bse_png, eds_png = thumb_paths[r["review_id"]]
        img_bse = XLImage(str(bse_png))
        img_bse.width = 182
        img_bse.height = 182
        ws1.add_image(img_bse, f"B{excel_row}")

        img_eds = XLImage(str(eds_png))
        img_eds.width = 348
        img_eds.height = 182
        ws1.add_image(img_eds, f"C{excel_row}")

    add_expert_dropdowns(
        ws1, 2, len(sel_df) + 1,
        {"mineral_class": 9, "missed_element_verdict": 10, "expert_confidence": 11, "public_release_ok": 12},
    )

    # =========================================================================
    # TAB 2: Complete Master Sheet (All 255 Points)
    # =========================================================================
    ws2 = wb.create_sheet("2_Всички_255_Точки")
    headers_t2 = [
        "point_uid", "field_uid", "sample_series", "session_date", "point_label",
        "bse_grey", "bse_patch5_std", "live_time_s", "dead_time_pct", "qa_status",
        "vendor_quant_mode", "vendor_formula_wt_pct", "vendor_element_wt_pct",
        "eds_scan_clean_flags",
        "Експертно име на минерала", "Минерален клас", "Оценка за пропуснатия елемент",
        "Увереност (1–3)", "За публичен датасет?", "Бележки на експерта",
    ]
    green_start_t2 = 15
    ws2.append(headers_t2)
    style_sheet_header(ws2, 1, len(headers_t2), green_start_t2)
    ws2.freeze_panes = "F2"

    sorted_pts = points_df.sort_values(by=["sample_series", "field_uid", "point_label"]).reset_index(drop=True)
    ws2.auto_filter.ref = f"A1:{get_column_letter(len(headers_t2))}{len(sorted_pts) + 1}"

    col_widths_t2 = {
        1: 28, 2: 24, 3: 13, 4: 12, 5: 10,
        6: 10, 7: 12, 8: 11, 9: 12, 10: 10,
        11: 12, 12: 36, 13: 36, 14: 34,
        15: 24, 16: 22, 17: 24, 18: 13, 19: 18, 20: 30,
    }
    for ci, w in col_widths_t2.items():
        ws2.column_dimensions[get_column_letter(ci)].width = w

    for idx, pt in sorted_pts.iterrows():
        excel_row = idx + 2
        puid = str(pt["point_uid"])
        clean_flag = clean_findings_by_pt.get(puid, "")
        row_vals = [
            puid,
            str(pt["field_uid"]),
            str(pt["sample_series"]),
            str(pt["session_date"]),
            str(pt["point_label"]),
            int(pt["bse_grey_at_point"]),
            round(float(pt["bse_patch5_std"]), 1),
            round(float(pt["live_time_s"]), 2),
            round(float(pt["dead_time_pct"]), 1),
            str(pt["qa_status"]),
            str(pt["vendor_quant_mode"]),
            format_comp_summary(str(pt["vendor_quant_formula_wt_pct_json"])),
            format_comp_summary(str(pt["vendor_quant_wt_pct_json"])),
            clean_flag,
            "", "", "NO_FLAG" if not clean_flag else "", "", "", "",
        ]
        ws2.row_dimensions[excel_row].height = 24
        for ci, val in enumerate(row_vals, 1):
            cell = ws2.cell(row=excel_row, column=ci, value=val)
            cell.font = Font(name="Calibri", size=9.5)
            cell.alignment = Alignment(
                horizontal="center" if ci in (3, 4, 5, 6, 7, 8, 9, 10, 11, 18) else "left",
                vertical="center",
                wrap_text=(ci in (12, 13, 14, 20)),
            )
            cell.border = border_all
            if ci >= green_start_t2:
                cell.fill = fill_green_input
            elif ci == 10:
                if val == "FAIL":
                    cell.fill = fill_fail
                elif val == "WARN":
                    cell.fill = fill_warn
                else:
                    cell.fill = fill_ok
            elif idx % 2 == 1:
                cell.fill = fill_zebra

    add_expert_dropdowns(
        ws2, 2, len(sorted_pts) + 1,
        {"mineral_class": 16, "missed_element_verdict": 17, "expert_confidence": 18, "public_release_ok": 19},
    )

    # =========================================================================
    # TAB 3: Sample Series Provenance (V-15) & .DOCX Lab Report Audit
    # =========================================================================
    ws3 = wb.create_sheet("3_Серии_и_DOCX_Одит")
    ws3["A1"] = "А. Произход на сериите, покритие и статус за публикуване (V-15)"
    ws3["A1"].font = Font(name="Calibri", size=12, bold=True, color="1E3A5F")
    ws3.row_dimensions[1].height = 24

    headers_s = [
        "sample_series", "Дати", "Полета", "Точки (.SP3)", "Quant режим",
        "Автоматична индикация (топ елементи)",
        "Находище / Локация [TODO-LAB]", "Тип проба (аншлиф/шлиф/прах)",
        "Покритие (C / Au / Без)", "Статус V-15 (CC-BY-4.0 / Ограничен)", "Бележки",
    ]
    for ci, h in enumerate(headers_s, 1):
        ws3.cell(row=2, column=ci, value=h)
    style_sheet_header(ws3, 2, len(headers_s), 7)

    s_widths = {1: 14, 2: 14, 3: 9, 4: 12, 5: 14, 6: 34, 7: 26, 8: 22, 9: 18, 10: 24, 11: 28}
    for ci, w in s_widths.items():
        ws3.column_dimensions[get_column_letter(ci)].width = w

    r_cur = 3
    for ser, grp in points_df.groupby("sample_series"):
        dates = ", ".join(sorted(grp["session_date"].unique()))
        modes = ", ".join(sorted(grp["vendor_quant_mode"].unique()))
        hint = str(grp["material_group_hint"].iloc[0])
        vals = [ser, dates, int(grp["field_uid"].nunique()), len(grp), modes, hint, "", "", "", "", ""]
        ws3.row_dimensions[r_cur].height = 24
        for ci, val in enumerate(vals, 1):
            c = ws3.cell(row=r_cur, column=ci, value=val)
            c.font = Font(name="Calibri", size=9.5, bold=(ci == 1))
            c.alignment = Alignment(horizontal="center" if ci in (2, 3, 4, 5) else "left", vertical="center", wrap_text=True)
            c.border = border_all
            if ci >= 7:
                c.fill = fill_green_input
        r_cur += 1

    dv_v15 = DataValidation(type="list", formula1='"PUBLIC_CC_BY_4_0,RESTRICTED_LAB_ONLY,EMBARGO_UNTIL_PAPER,EXCLUDE"', allow_blank=True)
    dv_coat = DataValidation(type="list", formula1='"Carbon (C),Gold (Au),Uncoated,Mixed / Check"', allow_blank=True)
    ws3.add_data_validation(dv_v15)
    ws3.add_data_validation(dv_coat)
    dv_coat.add(f"I3:I{r_cur - 1}")
    dv_v15.add(f"J3:J{r_cur - 1}")

    # Table B: Non-matching .docx reports
    r_cur += 2
    ws3.cell(row=r_cur, column=1, value="Б. Автоматичен одит на .docx протоколите спрямо .SP3 Quant (разминавания за потвърждение)").font = Font(name="Calibri", size=12, bold=True, color="1E3A5F")
    ws3.row_dimensions[r_cur].height = 24
    r_cur += 1
    doc_headers = [
        "field_uid", "docx_filename", "SP3 точки", "DOCX точки", "QA Статус",
        "Съвпадение с друго .SP3 поле", "Бележка от автоматичния одит", "Коментар на лабораторията",
    ]
    for ci, h in enumerate(doc_headers, 1):
        ws3.cell(row=r_cur, column=ci, value=h)
    style_sheet_header(ws3, r_cur, len(doc_headers), 8)
    r_cur += 1

    bad_docs = docx_df[docx_df["status"] != "MATCH"]
    for _, dr in bad_docs.iterrows():
        st = str(dr["status"])
        dfile = "" if pd.isna(dr["docx_filename"]) else str(dr["docx_filename"])
        owner = "" if pd.isna(dr["matched_sp3_field_uid"]) else str(dr["matched_sp3_field_uid"])
        if st == "MISFILED_DOCX":
            note = "Word файлът съдържа таблицата на друга сесия (виж колона F); .SP3 данните в датасета са правилни."
        elif st == "NO_DOCX":
            note = "Липсва .docx отчет в папката на сесията (провери за преместен файл в съседна папка)."
        elif st == "MISMATCH":
            note = "В Doc1.docx са изключени Cu и Zn (1.1–2.3 wt%) и C+O+Fe са ренормализирани (+2.41 wt% разлика спрямо .SP3)."
        else:
            note = "1-точкова сесия (вертикален единичен Word формат без сумарна таблица)."
        vals = [str(dr["field_uid"]), dfile, int(dr["n_sp3_points"]), int(dr["n_docx_points"]), st, owner, note, ""]
        ws3.row_dimensions[r_cur].height = 30
        for ci, val in enumerate(vals, 1):
            c = ws3.cell(row=r_cur, column=ci, value=val)
            c.font = Font(name="Calibri", size=9.5)
            c.alignment = Alignment(horizontal="center" if ci in (3, 4, 5) else "left", vertical="center", wrap_text=True)
            c.border = border_all
            if ci == 5:
                c.fill = fill_fail if st in ("MISFILED_DOCX", "MISMATCH") else fill_warn
            elif ci == 8:
                c.fill = fill_green_input
        r_cur += 1

    wb.save(out_xlsx)


def build_offline_html_gallery(
    out_html: Path,
    sel_df: pd.DataFrame,
    points_df: pd.DataFrame,
    thumb_paths: dict[str, tuple[Path, Path]],
) -> None:
    pts_idx = points_df.set_index("point_uid")
    cards = []
    for _, r in sel_df.iterrows():
        rid = str(r["review_id"])
        puid = str(r["point_uid"])
        pt = pts_idx.loc[puid]
        bse_rel = f"thumbnails/{thumb_paths[rid][0].name}"
        eds_rel = f"thumbnails/{thumb_paths[rid][1].name}"
        qmode = str(pt["vendor_quant_mode"])
        comp = format_comp_summary(str(pt["vendor_quant_formula_wt_pct_json"]))
        badge_cls = "ok" if pt["qa_status"] == "PASS" else ("fail" if pt["qa_status"] == "FAIL" else "warn")

        cards.append(f"""
        <div class="card">
          <div class="card-head">
            <div><span class="rid">{html.escape(rid)}</span> <strong>{html.escape(puid)}</strong>
            <span class="meta">({html.escape(str(r['sample_series']))} · {html.escape(str(r['session_date']))})</span></div>
            <div class="badge {badge_cls}">QA: {html.escape(str(pt['qa_status']))} · LT={pt['live_time_s']:.1f}s · DT={pt['dead_time_pct']:.1f}%</div>
          </div>
          <div class="imgs">
            <img src="{html.escape(bse_rel)}" alt="BSE crop {html.escape(puid)}" class="bse"/>
            <img src="{html.escape(eds_rel)}" alt="EDS zoom {html.escape(puid)}" class="eds"/>
          </div>
          <div class="details">
            <div><strong>Vendor ({html.escape(qmode)}):</strong> {html.escape(comp)}</div>
            <div><strong>eds_scan кандидат:</strong> <span class="cand">{html.escape(str(r['top_candidate']))}</span>
              — {html.escape(str(r['top_lines_detected']))}
              | <strong>χ²/ndf:</strong> {r['top_chi2_before']:.2f} → {r['top_chi2_after']:.2f} (Δχ²={r['top_delta_chi2']:.0f})</div>
          </div>
        </div>""")

    page = f"""<!DOCTYPE html>
<html lang="bg">
<head>
<meta charset="utf-8"/>
<title>SEM-EDS Expert Review Gallery — Priority 25</title>
<style>
  body {{ font-family: "Segoe UI", Arial, sans-serif; background: #f1f5f9; color: #0f172a; margin: 20px auto; max-width: 1120px; padding: 0 16px; }}
  h1 {{ color: #1e3a5f; margin-bottom: 4px; }}
  .sub {{ color: #475569; margin-bottom: 20px; font-size: 14px; }}
  .card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 14px 16px; margin-bottom: 18px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); break-inside: avoid; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #e2e8f0; padding-bottom: 8px; margin-bottom: 10px; }}
  .rid {{ background: #1e3a5f; color: #fff; padding: 2px 8px; border-radius: 4px; font-weight: 700; margin-right: 8px; }}
  .meta {{ color: #64748b; font-size: 13px; margin-left: 6px; }}
  .badge {{ font-size: 12px; font-weight: 600; padding: 3px 9px; border-radius: 12px; }}
  .badge.ok {{ background: #dcfce7; color: #166534; }}
  .badge.warn {{ background: #fef3c7; color: #92400e; }}
  .badge.fail {{ background: #fee2e2; color: #991b1b; }}
  .imgs {{ display: flex; gap: 14px; align-items: center; flex-wrap: wrap; margin-bottom: 10px; }}
  .imgs img.bse {{ width: 250px; border: 1px solid #94a3b8; border-radius: 4px; }}
  .imgs img.eds {{ flex: 1; min-width: 440px; max-width: 620px; border: 1px solid #94a3b8; border-radius: 4px; }}
  .details {{ font-size: 13px; line-height: 1.55; background: #f8fafc; padding: 8px 10px; border-radius: 6px; }}
  .cand {{ color: #b91c1c; font-weight: 700; }}
</style>
</head>
<body>
  <h1>Lab × GeoAI — Визуален каталог за експертна валидация (Топ {len(sel_df)} приоритетни точки)</h1>
  <div class="sub">Офлайн визуализация към Excel файла <code>MGU_SEM_EDS_Expert_Review_v0.1.xlsx</code> (лист <code>1_Приоритет_Спорни</code>). Данните са 100% локални и анонимизирани ({date.today().isoformat()}).</div>
  {"".join(cards)}
</body>
</html>
"""
    out_html.write_text(page, encoding="utf-8")


def update_sha256sums_and_verify_pii(dataset_dir: Path, raw_root: Path) -> tuple[int, list[str]]:
    files = sorted(p for p in dataset_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    lines = [f"{sha256_file(p)}  {p.relative_to(dataset_dir).as_posix()}" for p in files]
    sums_path = dataset_dir / "SHA256SUMS"
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Verify read-back
    for ln in sums_path.read_text(encoding="utf-8").splitlines():
        digest, rel = ln.split("  ", 1)
        if sha256_file(dataset_dir / rel) != digest:
            raise RuntimeError(f"SHA256 mismatch on {rel}")

    # Zero-leak PII scan across expert_review/
    personal_tokens: set[str] = set()
    generic = {"jeol", "user", "admin", "operator", "default", "redacted", "unknown", "none", "n/a"}
    for txt_path in raw_root.rglob("img.txt"):
        m = re.search(r"^\$CM_OPERATOR\s+(.*)$", txt_path.read_text(encoding="latin-1", errors="replace"), re.M)
        if m:
            tok = m.group(1).strip()
            if len(tok) >= 3 and tok.lower() not in generic:
                personal_tokens.add(tok)

    leaks: list[str] = []
    needles = [(t, t.lower().encode("utf-8")) for t in personal_tokens]
    for p in sorted((dataset_dir / "expert_review").rglob("*")):
        if not p.is_file():
            continue
        raw_low = p.read_bytes().lower()
        for _, ndl in needles:
            if ndl in raw_low:
                leaks.append(f"{p.name}: personal_operator")
        if b"\\users\\" in raw_low or b"/users/" in raw_low or b"/home/" in raw_low:
            leaks.append(f"{p.name}: local_user_path")
    return len(files), leaks


def main() -> int:
    ap = argparse.ArgumentParser(description="Build mineralogist / expert expert review workbook, CSVs, and offline gallery.")
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT_DEFAULT)
    ap.add_argument("--dataset-dir", type=Path, default=DATASET_DIR_DEFAULT)
    ap.add_argument("--top-n", type=int, default=25)
    args = ap.parse_args()

    dataset_dir = args.dataset_dir.resolve()
    raw_root = args.raw_root.resolve()
    review_dir = dataset_dir / "expert_review"
    thumb_dir = review_dir / "thumbnails"
    thumb_dir.mkdir(parents=True, exist_ok=True)

    fields_df = pd.read_parquet(dataset_dir / "data" / "fields.parquet")
    points_df = pd.read_parquet(dataset_dir / "data" / "points.parquet")
    findings_df = pd.read_parquet(dataset_dir / "data" / "residual_findings.parquet")
    docx_df = pd.read_csv(dataset_dir / "qa" / "docx_crosscheck.csv")

    print(f"[1/4] Selecting top {args.top_n} physics-verified priority points...")
    sel_df = select_priority_points(findings_df, points_df, target_n=args.top_n)
    print(f"      Selected {len(sel_df)} points across {sel_df['sample_series'].nunique()} sample series: {sel_df['sample_series'].value_counts().to_dict()}")

    # Build clean finding summary map for all 255 points (Tab 2)
    clean_all = findings_df[
        (findings_df["confidence"] == "HIGH")
        & (findings_df["chi2_red_after"] <= 2.2)
        & (findings_df["delta_chi2"] >= 200.0)
        & (findings_df["primary_sigma"] >= 12.0)
    ].copy()
    clean_all = clean_all[~clean_all.apply(is_known_scanner_artifact, axis=1)]
    clean_findings_by_pt: dict[str, str] = {}
    for puid, grp in clean_all.groupby("point_uid"):
        parts = [f"{r['candidate_element']}({r['primary_sigma']:.0f}σ, χ² {r['chi2_red_before']:.1f}→{r['chi2_red_after']:.1f})" for _, r in grp.iterrows()]
        clean_findings_by_pt[str(puid)] = "; ".join(parts)

    print(f"[2/4] Rendering {len(sel_df) * 2} crisp BSE + EDS thumbnails...")
    for old in thumb_dir.glob("*.png"):
        old.unlink()
    pts_idx = points_df.set_index("point_uid")
    flds_idx = fields_df.set_index("field_uid")
    thumb_paths: dict[str, tuple[Path, Path]] = {}
    for _, r in sel_df.iterrows():
        rid = str(r["review_id"])
        puid = str(r["point_uid"])
        fuid = str(r["field_uid"])
        thumb_paths[rid] = render_point_thumbnails(rid, r, pts_idx.loc[puid], flds_idx.loc[fuid], dataset_dir, thumb_dir)

    print("[3/4] Writing Excel workbook, UTF-8-BOM CSV mirrors, and offline HTML gallery...")
    xlsx_path = review_dir / "MGU_SEM_EDS_Expert_Review_v0.1.xlsx"
    build_excel_workbook(xlsx_path, sel_df, points_df, fields_df, docx_df, clean_findings_by_pt, thumb_paths)

    # CSV mirrors (utf-8-sig for seamless Cyrillic display in Excel)
    prio_csv_rows = []
    for _, r in sel_df.iterrows():
        pt = pts_idx.loc[str(r["point_uid"])]
        prio_csv_rows.append({
            "review_id": r["review_id"],
            "point_uid": r["point_uid"],
            "sample_series": r["sample_series"],
            "session_date": r["session_date"],
            "vendor_quant_mode": pt["vendor_quant_mode"],
            "vendor_formula_wt_pct": format_comp_summary(str(pt["vendor_quant_formula_wt_pct_json"])),
            "vendor_element_wt_pct": format_comp_summary(str(pt["vendor_quant_wt_pct_json"])),
            "bse_grey_at_point": int(pt["bse_grey_at_point"]),
            "live_time_s": round(float(pt["live_time_s"]), 2),
            "dead_time_pct": round(float(pt["dead_time_pct"]), 1),
            "qa_status": pt["qa_status"],
            "top_candidate": r["top_candidate"],
            "top_primary_line": r["top_primary_line"],
            "top_sigma": r["top_sigma"],
            "chi2_before": r["top_chi2_before"],
            "chi2_after": r["top_chi2_after"],
            "all_clean_candidates": r["all_clean_candidates"],
            "bse_thumb_relpath": f"thumbnails/{thumb_paths[r['review_id']][0].name}",
            "eds_thumb_relpath": f"thumbnails/{thumb_paths[r['review_id']][1].name}",
            "expert_mineral_name": "",
            "mineral_class": "",
            "missed_element_verdict": "",
            "expert_confidence": "",
            "public_release_ok": "",
            "expert_notes": "",
        })
    pd.DataFrame(prio_csv_rows).to_csv(review_dir / "priority_25_review.csv", index=False, encoding="utf-8-sig")

    all_csv_rows = []
    for _, pt in points_df.sort_values(by=["sample_series", "field_uid", "point_label"]).iterrows():
        puid = str(pt["point_uid"])
        all_csv_rows.append({
            "point_uid": puid,
            "field_uid": pt["field_uid"],
            "sample_series": pt["sample_series"],
            "session_date": pt["session_date"],
            "point_label": pt["point_label"],
            "bse_grey_at_point": int(pt["bse_grey_at_point"]),
            "bse_patch5_std": round(float(pt["bse_patch5_std"]), 1),
            "live_time_s": round(float(pt["live_time_s"]), 2),
            "dead_time_pct": round(float(pt["dead_time_pct"]), 1),
            "qa_status": pt["qa_status"],
            "vendor_quant_mode": pt["vendor_quant_mode"],
            "vendor_formula_wt_pct": format_comp_summary(str(pt["vendor_quant_formula_wt_pct_json"])),
            "vendor_element_wt_pct": format_comp_summary(str(pt["vendor_quant_wt_pct_json"])),
            "eds_scan_clean_flags": clean_findings_by_pt.get(puid, ""),
            "expert_mineral_name": "",
            "mineral_class": "",
            "missed_element_verdict": "",
            "expert_confidence": "",
            "public_release_ok": "",
            "expert_notes": "",
        })
    pd.DataFrame(all_csv_rows).to_csv(review_dir / "all_255_points_review.csv", index=False, encoding="utf-8-sig")

    html_path = review_dir / "review_gallery.html"
    build_offline_html_gallery(html_path, sel_df, points_df, thumb_paths)

    print("[4/4] Verifying workbook read-back, Zero-Leak PII, and updating SHA256SUMS...")
    wb_check = openpyxl.load_workbook(xlsx_path)
    sheets = wb_check.sheetnames
    ws1_check = wb_check["1_Приоритет_Спорни"]
    ws2_check = wb_check["2_Всички_255_Точки"]
    n_imgs = len(ws1_check._images)
    n_dvs = len(ws1_check.data_validations.dataValidation) + len(ws2_check.data_validations.dataValidation)
    print(f"      Workbook verified: sheets={sheets} | Tab1 rows={ws1_check.max_row - 1}, embedded imgs={n_imgs} | Tab2 rows={ws2_check.max_row - 1} | dropdowns={n_dvs}")
    if n_imgs != len(sel_df) * 2 or ws2_check.max_row - 1 != len(points_df):
        raise RuntimeError("Workbook structural check failed!")

    n_hashed, leaks = update_sha256sums_and_verify_pii(dataset_dir, raw_root)
    if leaks:
        print(f"ERROR: PII/path leak in expert_review/: {leaks}", file=sys.stderr)
        return 3
    print(f"      Zero-Leak PII check PASS | SHA256SUMS updated & verified: {n_hashed} files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
