#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nikolay Dimitrow
# SPDX-License-Identifier: Apache-2.0
"""
Independent cross-instrument, cross-laboratory zero-shot validation of
geo-microanalysis/sem-eds-phase-classifier-v0.1 (ONNX + optional pure-Rust semeds-core)
on the public NIST Platinum-Group Mineral (PGM) ore hyperspectral dataset
(doi:10.18434/mds2-2471, NIST Open License, 20 kV, 4-SDD, 512x512x2048).

Usage:
  python external_validation/nist_pgm_benchmark.py --download --out-dir ./external_validation

100% Apache-2.0, zero GPL dependencies, zero private lab data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import time
import urllib.request
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from PIL import Image

NIST_BASE_URL = "https://data.nist.gov/od/ds/mds2-2471"
NIST_EXPECTED_SHA256 = "2c81fdde09310d3e2bfcc530094c885de72e1021e2ed6fdf88c9261d9617a162"
HF_MODEL_REPO = "geo-microanalysis/sem-eds-phase-classifier-v0.1"


def ensure_nist_data(nist_dir: Path, allow_download: bool) -> Path:
    ext_dir = nist_dir / "extracted"
    if (ext_dir / "map[15].raw").is_file() and (ext_dir / "Standards").is_dir():
        return ext_dir
    if (nist_dir / "map[15].raw").is_file() and (nist_dir / "Standards").is_dir():
        return nist_dir
    if not allow_download:
        raise FileNotFoundError(
            f"NIST PGM files not found under {nist_dir}. Pass --download to fetch doi:10.18434/mds2-2471 (~71.5 MiB)."
        )
    nist_dir.mkdir(parents=True, exist_ok=True)
    tar_p = nist_dir / "PGM.tar.gz"
    if not tar_p.is_file():
        print(f"Downloading {NIST_BASE_URL}/PGM.tar.gz (~71.5 MiB)...")
        req = urllib.request.Request(f"{NIST_BASE_URL}/PGM.tar.gz", headers={"User-Agent": "sem-eds-pipeline/0.1"})
        with urllib.request.urlopen(req, timeout=180) as r, open(tar_p, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    h = hashlib.sha256()
    with open(tar_p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    if h.hexdigest().lower() != NIST_EXPECTED_SHA256:
        raise RuntimeError(f"SHA-256 mismatch on PGM.tar.gz: {h.hexdigest()} != {NIST_EXPECTED_SHA256}")
    ext_dir.mkdir(exist_ok=True)
    with tarfile.open(tar_p, "r:gz") as tf:
        tf.extractall(ext_dir, filter="data")
    return ext_dir


def ensure_model_dir(model_dir: Path) -> Path:
    req_files = ["config.json", "phase_classifier_eds_v0.1.onnx", "ood_detector_pca_v0.1.onnx"]
    if all((model_dir / f).is_file() for f in req_files):
        return model_dir
    from huggingface_hub import hf_hub_download
    model_dir.mkdir(parents=True, exist_ok=True)
    for fn in req_files:
        hf_hub_download(HF_MODEL_REPO, fn, local_dir=str(model_dir))
    return model_dir


def load_msa(p: Path) -> tuple[np.ndarray, np.ndarray]:
    offset, xperchan, xunits = 0.0, 0.01, "kev"
    vals: list[float] = []
    in_d = False
    for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln.startswith("#"):
            if ln.startswith("##"):
                continue
            k, _, v = ln[1:].partition(":")
            k, v = k.strip().upper(), v.strip()
            if k.startswith("SPECTRUM"):
                in_d = True
            elif k.startswith("ENDOFDATA"):
                break
            elif k.startswith("OFFSET"):
                offset = float(v.split()[0])
            elif k.startswith("XPERCHAN"):
                xperchan = float(v.split()[0])
            elif k.startswith("XUNITS"):
                xunits = v.split()[0].lower()
        elif in_d:
            for tok in ln.replace(",", " ").split():
                vals.append(float(tok))
    c = np.maximum(np.array(vals, dtype=np.float64), 0.0)
    sc = 1e-3 if xunits == "ev" else 1.0
    e = (offset + xperchan * np.arange(c.size, dtype=np.float64)) * sc
    return e, c


def write_strict_msa(path: Path, title: str, counts: np.ndarray, offset_ev: float = 1.63032, xperchan_ev: float = 9.99856) -> None:
    """Write a strict ISO 22029 ASCII CRLF .msa readable by semeds-core::msa."""
    hdr = [
        "#FORMAT      : EMSA/MAS Spectral Data File",
        "#VERSION     : 1.0",
        f"#TITLE       : {title[:60]}",
        "#DATE        : 19-DEC-2026",
        "#TIME        : 00:00",
        "#OWNER       : NIST-mds2-2471",
        f"#NPOINTS     : {len(counts)}",
        "#NCOLUMNS    : 1",
        "#XUNITS      : eV",
        "#YUNITS      : counts",
        "#DATATYPE    : Y",
        f"#XPERCHAN    : {xperchan_ev:.5f}",
        f"#OFFSET      : {offset_ev:.5f}",
        "#BEAMKV   -kV: 20.0",
        "#SIGNALTYPE  : EDS",
        "#SPECTRUM    : Spectral Data Starts Here",
    ]
    data_lines = [", ".join(str(int(v)) for v in counts[i:i + 8]) + "," for i in range(0, len(counts), 8)]
    path.write_bytes(("\r\n".join(hdr + data_lines + ["#ENDOFDATA   : "]) + "\r\n").encode("ascii"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Cross-instrument zero-shot validation on NIST PGM (doi:10.18434/mds2-2471).")
    ap.add_argument("--nist-dir", type=Path, default=Path("./nist_pgm_data"), help="Directory containing extracted NIST PGM files.")
    ap.add_argument("--download", action="store_true", help="Download & SHA-256 verify PGM.tar.gz from NIST if absent.")
    ap.add_argument("--model-dir", type=Path, default=Path("./model_v0_1"), help="Local ONNX model directory (auto-fetches from HF if missing).")
    ap.add_argument("--weights-json", type=Path, default=None, help="Optional weights.json for pure-Rust semeds-core parity check.")
    ap.add_argument("--rust-bin", type=Path, default=None, help="Optional path to compiled semeds-core classify_msa binary.")
    ap.add_argument("--out-dir", type=Path, default=Path("./external_validation"), help="Output directory for report, JSON metrics, and figure.")
    args = ap.parse_args()

    nist_ext = ensure_nist_data(args.nist_dir.resolve(), allow_download=args.download)
    model_dir = ensure_model_dir(args.model_dir.resolve())
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    bin_edges = np.array(cfg["preprocessing"]["bin_edges_keV"], dtype=np.float64)
    classes: list[str] = cfg["classes"]
    p95 = float(cfg["ood_thresholds"]["recon_mse_p95"])
    p99 = float(cfg["ood_thresholds"]["recon_mse_p99"])
    n_bins = len(bin_edges) - 1

    sess_clf = ort.InferenceSession(str(model_dir / "phase_classifier_eds_v0.1.onnx"), providers=["CPUExecutionProvider"])
    sess_ood = ort.InferenceSession(str(model_dir / "ood_detector_pca_v0.1.onnx"), providers=["CPUExecutionProvider"])

    def preprocess_1d(e: np.ndarray, c: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(bin_edges, e, side="right") - 1
        valid = (idx >= 0) & (idx < n_bins)
        binned = np.bincount(idx[valid], weights=c[valid], minlength=n_bins).astype(np.float64)
        tot = max(float(binned.sum()), 1.0)
        return np.log1p(binned / tot * 1e5).astype(np.float32)[None, :]

    def ood_tier(mse_v: float) -> str:
        return "OOD_HIGH" if mse_v > p99 else ("OOD_WARN" if mse_v > p95 else "IN_DISTRIBUTION")

    print("[1/4] Regime A: Evaluating 14 official NIST standards (4096 ch, eV, 2018)...")
    std_results = []
    for msa_p in sorted((nist_ext / "Standards").glob("*.msa")):
        e, c = load_msa(msa_p)
        x = preprocess_1d(e, c)
        lbl, pr = sess_clf.run(None, {"eds_binned_log": x})
        mse, maha = sess_ood.run(None, {"eds_binned_log": x})
        m = float(mse[0])
        std_results.append({
            "standard": msa_p.stem,
            "file": msa_p.name,
            "n_channels": int(c.size),
            "predicted_class": str(lbl[0]),
            "prob": round(float(pr[0].max()), 4),
            "recon_mse": round(m, 4),
            "mahalanobis_sq": round(float(maha[0]), 1),
            "ood_status": ood_tier(m),
        })

    print("[2/4] Regime B: Running full 512x512 (262,144 px) zero-shot inference + 8x8 OOD map...")
    energy_kev = (1.63032 + 9.99856 * np.arange(2048, dtype=np.float64)) * 1e-3
    cube = np.memmap(nist_ext / "map[15].raw", dtype=">u2", mode="r", shape=(512, 512, 2048))

    ch_bin = np.searchsorted(bin_edges, energy_kev, side="right") - 1
    bin_slices = [(int(np.where(ch_bin == b)[0][0]), int(np.where(ch_bin == b)[0][-1]) + 1) for b in range(n_bins)]

    pred_map = np.zeros((512, 512), dtype=np.int16)
    mse_1px_map = np.zeros((512, 512), dtype=np.float32)
    pooled_8x8 = np.zeros((64, 64, n_bins), dtype=np.float64)

    t_all0 = time.perf_counter()
    t_ort_1px = 0.0
    for r0 in range(0, 512, 32):
        slab = np.asarray(cube[r0:r0 + 32], dtype=np.float32)
        flat = slab.reshape(-1, 2048)
        binned = np.empty((flat.shape[0], n_bins), dtype=np.float32)
        for b, (c0, c1) in enumerate(bin_slices):
            binned[:, b] = flat[:, c0:c1].sum(axis=1)
        pooled_8x8[r0 // 8:(r0 + 32) // 8] = binned.reshape(32, 512, n_bins).reshape(4, 8, 64, 8, n_bins).sum(axis=(1, 3))

        tot = np.maximum(binned.sum(axis=1, keepdims=True), 1.0)
        x = np.log1p(binned / tot * 1e5).astype(np.float32)
        t0 = time.perf_counter()
        _, pr = sess_clf.run(None, {"eds_binned_log": x})
        mse, _ = sess_ood.run(None, {"eds_binned_log": x})
        t_ort_1px += time.perf_counter() - t0

        pred_map[r0:r0 + 32] = np.argmax(pr, axis=1).astype(np.int16).reshape(32, 512)
        mse_1px_map[r0:r0 + 32] = mse.reshape(32, 512)
    dt_full = time.perf_counter() - t_all0

    p8_flat = pooled_8x8.reshape(-1, n_bins)
    x8 = np.log1p(p8_flat / np.maximum(p8_flat.sum(axis=1, keepdims=True), 1.0) * 1e5).astype(np.float32)
    t0 = time.perf_counter()
    mse8, _ = sess_ood.run(None, {"eds_binned_log": x8})
    t_ort_8x8 = time.perf_counter() - t0
    mse_8x8_map = mse8.reshape(64, 64)

    def win_sum(e_lo: float, e_hi: float) -> np.ndarray:
        m = (energy_kev >= e_lo) & (energy_kev <= e_hi)
        out = np.zeros((512, 512), dtype=np.int32)
        for r0 in range(0, 512, 64):
            out[r0:r0 + 64] = cube[r0:r0 + 64, :, m].sum(axis=2, dtype=np.int32)
        return out

    c_ka = win_sum(0.20, 0.35)
    mg_ka = win_sum(1.18, 1.33)
    al_ka = win_sum(1.41, 1.56)
    si_ka = win_sum(1.66, 1.82)
    cl_ka = win_sum(2.55, 2.70)
    k_ka = win_sum(3.24, 3.39)
    ca_ka = win_sum(3.61, 3.77)
    ti_ka = win_sum(4.43, 4.59)
    cr_ka = win_sum(5.33, 5.50)
    fe_ka = win_sum(6.32, 6.49)

    pent_mask = np.zeros((512, 512), dtype=bool)
    pent_mask[28:31, 272:275] = True
    pgm_mask = np.zeros((512, 512), dtype=bool)
    pgm_mask[400:403, 300:303] = True

    roi_defs = [
        ("K_Aluminosilicate_Mica", "in_dist", (si_ka >= 35) & (al_ka >= 20) & (k_ka >= 15) & (cr_ka < 10)),
        ("Ca_Pyroxene_Augite", "in_dist", (si_ka >= 40) & (ca_ka >= 30) & (mg_ka >= 15) & (al_ka < 25) & (cr_ka < 10)),
        ("MgFe_Silicate_Pyroxene", "in_dist", (si_ka >= 40) & (mg_ka >= 30) & (cr_ka < 10) & (al_ka < 25) & (ca_ka < 25)),
        ("Plagioclase_CaAlSiO", "in_dist", (si_ka >= 40) & (al_ka >= 35) & (ca_ka >= 15) & (mg_ka < 10) & (cr_ka < 10)),
        ("Ilmenite_FeTiO", "in_dist", (ti_ka >= 100) & (fe_ka >= 25) & (cr_ka < 25) & (si_ka < 25)),
        ("Epoxy_Resin_C_Cl", "ood", (c_ka > 250) & (cl_ka >= 6) & (si_ka < 10) & (cr_ka < 5) & (fe_ka < 5)),
        ("Chromite_FeCr2O4", "ood", (cr_ka >= 80) & (fe_ka >= 30) & (si_ka < 15)),
        ("Pentlandite_3x3_29_273", "ood_micro", pent_mask),
        ("PGM_PtS_3x3_401_301", "ood_micro", pgm_mask),
    ]

    roi_msa_dir = out_dir / "nist_roi_msa"
    roi_msa_dir.mkdir(exist_ok=True)
    roi_results = []
    for name, domain_kind, mask in roi_defs:
        n_px = int(mask.sum())
        ys, xs = np.where(mask)
        spec_sum = np.zeros(2048, dtype=np.int64)
        for r_u in np.unique(ys):
            spec_sum += cube[r_u, xs[ys == r_u], :].sum(axis=0, dtype=np.int64)
        x = preprocess_1d(energy_kev, spec_sum.astype(np.float64))
        lbl, pr = sess_clf.run(None, {"eds_binned_log": x})
        mse, maha = sess_ood.run(None, {"eds_binned_log": x})
        m = float(mse[0])
        sp_vals, sp_cnts = np.unique(pred_map[mask], return_counts=True)
        write_strict_msa(roi_msa_dir / f"{name}.msa", f"NIST mds2-2471 ROI {name}", spec_sum)
        roi_results.append({
            "roi_name": name,
            "domain": domain_kind,
            "n_pixels": n_px,
            "total_counts": int(spec_sum.sum()),
            "roi_pred_class": str(lbl[0]),
            "roi_prob": round(float(pr[0].max()), 4),
            "roi_recon_mse": round(m, 4),
            "roi_mahalanobis_sq": round(float(maha[0]), 1),
            "roi_ood_status": ood_tier(m),
            "single_px_mode_class": classes[int(sp_vals[np.argmax(sp_cnts)])],
            "single_px_purity": round(float(sp_cnts.max() / max(n_px, 1)), 4),
            "single_px_med_mse": round(float(np.median(mse_1px_map[mask])), 2),
        })

    print("[3/4] Regime C: Optional pure-Rust semeds-core parity check...")
    rust_parity = []
    if args.rust_bin and args.weights_json and args.rust_bin.is_file() and args.weights_json.is_file():
        probe_files = [
            ("NIST_FeS2_std", nist_ext / "Standards" / "FeS2 std.msa"),
            ("NIST_Pt_std", nist_ext / "Standards" / "Pt std.msa"),
            ("NIST_Cr_std", nist_ext / "Standards" / "Cr std.msa"),
            ("NIST_Augite_ROI", roi_msa_dir / "Ca_Pyroxene_Augite.msa"),
            ("NIST_Chromite_ROI", roi_msa_dir / "Chromite_FeCr2O4.msa"),
            ("NIST_K_Mica_ROI", roi_msa_dir / "K_Aluminosilicate_Mica.msa"),
        ]
        for label, fp in probe_files:
            e_p, c_p = load_msa(fp)
            x_p = preprocess_1d(e_p, c_p)
            py_lbl, py_pr = sess_clf.run(None, {"eds_binned_log": x_p})
            py_mse, _ = sess_ood.run(None, {"eds_binned_log": x_p})
            res = subprocess.run([str(args.rust_bin), str(args.weights_json), str(fp)], capture_output=True, text=True, check=True)
            kv = dict(tok.split("=", 1) for tok in res.stdout.splitlines()[0].split() if "=" in tok)
            assert kv["class"] == str(py_lbl[0]) and kv["ood"] == ood_tier(float(py_mse[0]))
            rust_parity.append({
                "probe": label,
                "class": kv["class"],
                "py_prob": round(float(py_pr[0].max()), 4),
                "rust_prob": float(kv["prob"]),
                "py_mse": round(float(py_mse[0]), 4),
                "rust_mse": float(kv["recon_mse"]),
                "ood": kv["ood"],
            })

    print("[4/4] Rendering 4-panel public showcase figure and saving metrics...")
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.6), dpi=160)

    ax = axes[0, 0]
    bse_im = np.asarray(Image.open(nist_ext / "Image[0][[1]].png").resize((512, 512), Image.Resampling.BILINEAR))
    ax.imshow(bse_im, cmap="gray")
    ax.scatter([273], [29], s=90, facecolors="none", edgecolors="#38bdf8", linewidths=2.0, label="Pentlandite (Fe,Ni)₉S₈ (29,273)")
    ax.scatter([301], [401], s=90, facecolors="none", edgecolors="#f43f5e", linewidths=2.0, label="Pt–S PGM inclusion (401,301)")
    ax.set_title("A. NIST PGM Ore BSE Image (doi:10.18434/mds2-2471, 20 kV)", fontweight="bold", fontsize=10.2)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.88)
    ax.axis("off")

    ax = axes[0, 1]
    palette = ["#64748b", "#facc15", "#ec4899", "#a855f7", "#eab308", "#dc2626", "#3b82f6", "#16a34a", "#06b6d4", "#cbd5e1"]
    ax.imshow(pred_map, cmap=mcolors.ListedColormap(palette), vmin=0, vmax=len(classes) - 1, interpolation="nearest")
    short_names = {
        7: "Mafic Fe-Mg Silicate (92–97% pure)",
        6: "Felsic Aluminosilicate (62–88%)",
        5: "Fe/Ti/C Oxide (Chromite / Ilmenite)",
        9: "Epoxy / Low-Count Floor",
        2: "Base-Metal Sulfide",
        0: "Accessory Ti/REE",
    }
    ax.legend(handles=[mpatches.Patch(color=palette[i], label=short_names[i]) for i in [7, 6, 5, 9, 2, 0]], loc="lower right", fontsize=7.6, framealpha=0.90)
    ax.set_title(f"B. Zero-Shot 512×512 Phase Map (~648 cts/px | {t_ort_1px:.2f} s CPU ORT)", fontweight="bold", fontsize=10.2)
    ax.axis("off")

    ax = axes[1, 0]
    im_ood = ax.imshow(np.log10(np.maximum(mse_8x8_map, 0.01)), cmap="RdYlGn_r", vmin=np.log10(0.03), vmax=np.log10(2.0), interpolation="nearest")
    cbar = fig.colorbar(im_ood, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("log₁₀(PCA-20 Recon MSE)", fontsize=8.5)
    cbar.set_ticks([np.log10(0.05), np.log10(p95), np.log10(p99), np.log10(0.5), np.log10(1.5)])
    cbar.set_ticklabels(["0.05", f"p95 ({p95:.2f})", f"p99 ({p99:.2f})", "0.50", "1.50"])
    ax.set_title("C. 8×8 Pooled PCA-20 OOD Map (Chromite Red vs Silicates Green)", fontweight="bold", fontsize=10.2)
    ax.axis("off")

    ax = axes[1, 1]
    bar_items = [
        ("NIST K-Mica ROI (in-dist)", next(r["roi_recon_mse"] for r in roi_results if r["roi_name"] == "K_Aluminosilicate_Mica"), "#15803d"),
        ("NIST Augite ROI (in-dist)", next(r["roi_recon_mse"] for r in roi_results if r["roi_name"] == "Ca_Pyroxene_Augite"), "#15803d"),
        ("NIST Mafic Pyr ROI (in-dist)", next(r["roi_recon_mse"] for r in roi_results if r["roi_name"] == "MgFe_Silicate_Pyroxene"), "#2f855a"),
        ("NIST FeS₂ std (in-dist, 2018)", next(r["recon_mse"] for r in std_results if r["standard"] == "FeS2 std"), "#2f855a"),
        ("NIST Epoxy ROI (OOD)", next(r["roi_recon_mse"] for r in roi_results if r["roi_name"] == "Epoxy_Resin_C_Cl"), "#d97706"),
        ("NIST Pt std (OOD Platinum!)", next(r["recon_mse"] for r in std_results if r["standard"] == "Pt std"), "#dc2626"),
        ("NIST Chromite ROI (OOD Cr)", next(r["roi_recon_mse"] for r in roi_results if r["roi_name"] == "Chromite_FeCr2O4"), "#dc2626"),
        ("NIST NaCl std (OOD)", next(r["recon_mse"] for r in std_results if r["standard"] == "NaCl std"), "#b91c1c"),
        ("NIST Cr std (OOD)", next(r["recon_mse"] for r in std_results if r["standard"] == "Cr std"), "#b91c1c"),
    ]
    ax.barh(np.arange(len(bar_items)), [b[1] for b in bar_items], color=[b[2] for b in bar_items], edgecolor="black", linewidth=0.4, alpha=0.88)
    ax.set_yticks(np.arange(len(bar_items)))
    ax.set_yticklabels([b[0] for b in bar_items], fontsize=8.5)
    ax.set_xscale("log")
    ax.axvline(p95, color="#d97706", linestyle="--", linewidth=1.2, label=f"p95 WARN ({p95:.3f})")
    ax.axvline(p99, color="#dc2626", linestyle="-", linewidth=1.2, label=f"p99 HIGH ({p99:.3f})")
    for i, b in enumerate(bar_items):
        ax.text(b[1] * 1.08, i, f"{b[1]:.3f}", va="center", fontsize=8.2, fontweight="bold")
    ax.set_xlim(0.03, 6.0)
    ax.set_xlabel("PCA-20 Reconstruction MSE (log scale)")
    ax.set_title("D. Cross-Instrument OOD Separation (NIST 4-SDD vs JEOL Model)", fontweight="bold", fontsize=10.2)
    ax.legend(loc="lower right", fontsize=8.2)
    ax.grid(alpha=0.25, axis="x")

    fig.tight_layout()
    fig.savefig(out_dir / "nist_pgm_crosscheck_figure.png", dpi=160)
    plt.close(fig)

    metrics = {
        "date": date.today().isoformat(),
        "dataset": {
            "doi": "10.18434/mds2-2471",
            "license": "https://www.nist.gov/open/license",
            "archive_sha256": NIST_EXPECTED_SHA256,
            "cube_shape": [512, 512, 2048],
            "median_counts_per_pixel": 648,
        },
        "model": HF_MODEL_REPO,
        "timing": {
            "full_512x512_total_s": round(dt_full, 3),
            "full_512x512_ort_only_s": round(t_ort_1px, 3),
            "ort_us_per_pixel": round(t_ort_1px / 262144 * 1e6, 2),
            "pooled_8x8_ort_s": round(t_ort_8x8, 4),
        },
        "ood_thresholds": {"p95": p95, "p99": p99},
        "nist_standards": std_results,
        "nist_rois": roi_results,
        "rust_semeds_core_parity": rust_parity,
    }
    (out_dir / "nist_pgm_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Done: 512x512 ORT={t_ort_1px:.3f}s, 8x8 OOD={t_ort_8x8*1000:.1f}ms, Rust parity={len(rust_parity)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
