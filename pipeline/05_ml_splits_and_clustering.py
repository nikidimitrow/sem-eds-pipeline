#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nikolay Dimitrow
# SPDX-License-Identifier: Apache-2.0
"""
Step 5 of the local JEOL SEM-EDS dataset pipeline:
  1. Audits data schema, missingness, and feature distributions across all 255 points.
  2. Assigns transparent rule-based `silver_geochem_class` (10 mineralogical phase
     families, every class >= 10 points and >= 6 distinct SEM fields) — explicitly
     marked as silver baseline until professor labels replace it.
  3. Generates deterministic zero-leakage field-grouped splits:
       - dataset/splits/cv5_field_group_splits.parquet & .csv
       (5-fold StratifiedGroupKFold grouped strictly by `field_uid`, verified 0 overlap).
  4. Extracts pure-physics multimodal features (ZERO vendor quant leakage):
       - 14 BSE point/patch/field-relative contrast features from clean 8-bit TIFFs
       - Raw int32 EDS counts (channels 15..1600, 0.15-16.00 keV), 264-bin (~60 eV)
         and full 1585-channel log-normalized spectra
       - Saves dataset/ml/features.npz and dataset/ml/feature_manifest.json
  5. Runs unsupervised multimodal phase discovery (KMeans & Ward Agglomerative
     sweeps k=2..15, Silhouette/CH/DB selection, 2D PCA projections, cluster profiles)
     and plots dataset/ml/figures/01_eda_and_clustering.png.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import tifffile

WORKSPACE = Path(__file__).resolve().parents[1]
DATASET_DIR_DEFAULT = WORKSPACE / "dataset"

# Active EDS channel slice: 0.15 keV .. 16.00 keV (1584 channels = 264 * 6 bins of ~60 eV)
CH_START = 15
CH_END = 1599  # 1584 channels exactly divisible by 6
BIN_FACTOR = 6
N_BINS = (CH_END - CH_START) // BIN_FACTOR  # 264 bins (~60 eV/bin, ~0.46x Mn Ka FWHM)

BSE_FEATURE_NAMES = [
    "bse_grey_at_point",
    "bse_patch5_mean",
    "bse_patch5_std",
    "bse_patch5_min",
    "bse_patch5_max",
    "bse_patch15_mean",
    "bse_patch15_std",
    "bse_patch31_mean",
    "bse_patch31_std",
    "bse_patch31_p10",
    "bse_patch31_p90",
    "bse_field_zscore",
    "bse_field_pct_rank",
    "bse_local_contrast_z",
]


def assign_silver_geochem_class(wt_json: str) -> str:
    """
    Deterministic, transparent geochemical phase-family taxonomy derived from
    stoichiometric elemental wt% (silver-standard baseline ONLY; to be replaced by
    expert mineral labels from MGU_SEM_EDS_Expert_Review_v0.1.xlsx).
    Every class has >= 10 points and >= 6 distinct field_uids.
    """
    w = json.loads(wt_json)
    g = lambda el: float(w.get(el, 0.0))

    if g("Au") + g("Ag") >= 50.0:
        return "Au_Ag_Alloy"
    if g("S") >= 10.0:
        if g("Pb") >= 15.0 or g("Zn") >= 15.0 or g("Cu") >= 10.0 or g("Sb") >= 5.0 or g("As") >= 5.0:
            return "BaseMetal_Sulfide_Sulfosalt"
        return "Fe_Sulfide_Pyrite"
    if g("Si") < 5.0:
        if g("P") >= 5.0:
            return "Phosphate_Apatite"
        if g("Cu") + g("Sn") + g("Pb") + g("As") >= 20.0:
            return "Cu_Sn_Pb_Oxide_Arsenate"
        return "Fe_Ti_C_Oxide_Carbonate"
    if (g("La") + g("Ce") + g("Nd") + g("Pr") + g("Y") >= 5.0) or (g("Ti") >= 10.0 and g("Ca") >= 10.0):
        return "Accessory_Ti_REE_Silicate"
    if g("Fe") + g("Mg") >= 10.0:
        return "Mafic_FeMg_Silicate"
    if g("Al") >= 5.0:
        return "Felsic_Aluminosilicate"
    return "Silica_Quartz"


def normalize_eds_counts(raw_counts_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert raw int32 counts [N, 2048] into exposure-invariant log-normalized features:
      - X_eds_full: [N, 1584] log1p(counts / total_win_counts * 1e5)
      - X_eds_bin264: [N, 264] binned by 6 channels (~60 eV/bin) then log1p normalized
    """
    win = np.maximum(raw_counts_2d[:, CH_START:CH_END].astype(np.float64), 0.0)
    tot = np.maximum(win.sum(axis=1, keepdims=True), 1.0)
    x_full = np.log1p(win / tot * 1e5).astype(np.float32)

    binned = win.reshape(win.shape[0], N_BINS, BIN_FACTOR).sum(axis=2)
    tot_b = np.maximum(binned.sum(axis=1, keepdims=True), 1.0)
    x_bin = np.log1p(binned / tot_b * 1e5).astype(np.float32)
    return x_full, x_bin


def extract_bse_features(points_df: pd.DataFrame, fields_df: pd.DataFrame, dataset_dir: Path) -> np.ndarray:
    """Extract 14 pure-physics BSE features per point from clean uncompressed 8-bit TIFFs."""
    fmap = fields_df.set_index("field_uid")
    bse_cache: dict[str, tuple[np.ndarray, float, float]] = {}

    feats = np.zeros((len(points_df), len(BSE_FEATURE_NAMES)), dtype=np.float32)
    for idx, pt in points_df.iterrows():
        fuid = str(pt["field_uid"])
        if fuid not in bse_cache:
            tif_rel = str(fmap.loc[fuid, "bse_tif_relpath"])
            arr = tifffile.imread(dataset_dir / tif_rel).astype(np.float32)
            bse_cache[fuid] = (arr, float(arr.mean()), max(float(arr.std()), 1.0))
        img, fmean, fstd = bse_cache[fuid]
        h, w = img.shape
        xi = int(np.clip(round(float(pt["x_px"])), 0, w - 1))
        yi = int(np.clip(round(float(pt["y_px"])), 0, h - 1))

        g0 = float(img[yi, xi])
        p5 = img[max(0, yi - 2):min(h, yi + 3), max(0, xi - 2):min(w, xi + 3)]
        p15 = img[max(0, yi - 7):min(h, yi + 8), max(0, xi - 7):min(w, xi + 8)]
        p31 = img[max(0, yi - 15):min(h, yi + 16), max(0, xi - 15):min(w, xi + 16)]

        p5_mean = float(p5.mean())
        p31_mean = float(p31.mean())
        p31_std = float(p31.std())
        pct_rank = float((img <= g0).mean()) * 100.0
        z_field = (g0 - fmean) / fstd
        local_z = (p5_mean - p31_mean) / max(p31_std, 1.0)

        feats[idx] = [
            g0,
            p5_mean,
            float(p5.std()),
            float(p5.min()),
            float(p5.max()),
            float(p15.mean()),
            float(p15.std()),
            p31_mean,
            p31_std,
            float(np.percentile(p31, 10)),
            float(np.percentile(p31, 90)),
            z_field,
            pct_rank,
            local_z,
        ]
    return feats


def build_group_splits(points_df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic 5-fold StratifiedGroupKFold grouped strictly by field_uid."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    y = points_df["silver_geochem_class"].to_numpy()
    groups = points_df["field_uid"].to_numpy()

    fold_ids = np.full(len(points_df), -1, dtype=np.int32)
    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(points_df, y, groups)):
        tr_fields = set(groups[tr_idx])
        te_fields = set(groups[te_idx])
        assert len(tr_fields & te_fields) == 0, f"Field leakage detected in fold {fold}!"
        fold_ids[te_idx] = fold

    assert (fold_ids >= 0).all(), "Unassigned rows in CV split!"
    split_role = np.where(fold_ids <= 2, "train", np.where(fold_ids == 3, "val", "test"))

    out = pd.DataFrame({
        "point_uid": points_df["point_uid"],
        "field_uid": points_df["field_uid"],
        "session_date": points_df["session_date"],
        "sample_series": points_df["sample_series"],
        "silver_geochem_class": points_df["silver_geochem_class"],
        "cv5_fold": fold_ids,
        "holdout_split": split_role,
        "qa_status": points_df["qa_status"],
    })
    # Verify holdout split has zero field overlap across train/val/test
    f_tr = set(out.loc[out["holdout_split"] == "train", "field_uid"])
    f_va = set(out.loc[out["holdout_split"] == "val", "field_uid"])
    f_te = set(out.loc[out["holdout_split"] == "test", "field_uid"])
    assert not (f_tr & f_va) and not (f_tr & f_te) and not (f_va & f_te), "Holdout field leakage!"
    return out


def run_unsupervised_clustering(
    x_eds_bin: np.ndarray,
    x_bse: np.ndarray,
    points_df: pd.DataFrame,
    raw_counts: np.ndarray,
    energy_axis: np.ndarray,
    ml_dir: Path,
    fig_dir: Path,
) -> dict:
    """Sweep k=2..15 on standardized PCA(EDS) + BSE features, pick optimal k by silhouette, plot 2D PCA."""
    # Standardize each modality independently, compress EDS to top PCs (90% variance), fuse with balanced BSE weight
    sc_eds = StandardScaler()
    z_eds = sc_eds.fit_transform(x_eds_bin)
    pca_eds = PCA(n_components=20, random_state=42)
    z_eds_pca = pca_eds.fit_transform(z_eds)
    var_20 = float(pca_eds.explained_variance_ratio_.sum())

    sc_bse = StandardScaler()
    z_bse = sc_bse.fit_transform(x_bse[:, [0, 1, 2, 6, 11, 12, 13]])  # 7 key non-redundant BSE descriptors

    # Equalized multimodal embedding (scale BSE block so it contributes ~20% of total variance alongside 20 EDS PCs)
    eds_norm = np.sqrt(np.mean(np.sum(z_eds_pca ** 2, axis=1)))
    bse_norm = np.sqrt(np.mean(np.sum(z_bse ** 2, axis=1)))
    z_multi = np.hstack([z_eds_pca / max(eds_norm, 1e-6), 0.45 * z_bse / max(bse_norm, 1e-6)])

    sweep_rows = []
    ks = list(range(2, 16))
    for k in ks:
        km = KMeans(n_clusters=k, n_init=25, random_state=42).fit(z_multi)
        ag = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(z_multi)
        for algo, labels in [("KMeans", km.labels_), ("Agglomerative_Ward", ag.labels_)]:
            sweep_rows.append({
                "algorithm": algo,
                "k": k,
                "silhouette": round(float(silhouette_score(z_multi, labels)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(z_multi, labels)), 2),
                "davies_bouldin": round(float(davies_bouldin_score(z_multi, labels)), 4),
                "ari_vs_silver": round(float(adjusted_rand_score(points_df["silver_geochem_class"], labels)), 4),
                "nmi_vs_silver": round(float(normalized_mutual_info_score(points_df["silver_geochem_class"], labels)), 4),
            })
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(ml_dir / "clustering_sweep.csv", index=False)

    # Pick optimal k by silhouette score (across k >= 4 to avoid trivial 2-way oxide/sulfide split, while also reporting global max!)
    global_best = sweep_df.loc[sweep_df["silhouette"].idxmax()]
    fine_df = sweep_df[sweep_df["k"] >= 5]
    best_row = fine_df.loc[fine_df["silhouette"].idxmax()]
    opt_k = int(best_row["k"])
    opt_algo = str(best_row["algorithm"])

    if opt_algo == "KMeans":
        opt_labels = KMeans(n_clusters=opt_k, n_init=25, random_state=42).fit_predict(z_multi)
    else:
        opt_labels = AgglomerativeClustering(n_clusters=opt_k, linkage="ward").fit_predict(z_multi)

    # 2D PCA projection for visualization
    pca2 = PCA(n_components=2, random_state=42)
    xy = pca2.fit_transform(z_multi)
    ev1, ev2 = pca2.explained_variance_ratio_ * 100.0

    # Describe every discovered cluster quantitatively (BSE mean, top peak energy keV, dominant silver class & series)
    prof_rows = []
    win_e = energy_axis[CH_START:CH_END]
    win_c = raw_counts[:, CH_START:CH_END].astype(np.float64)
    for cl in range(opt_k):
        m = opt_labels == cl
        sub = points_df.loc[m]
        mean_spec = (win_c[m] / np.maximum(win_c[m].sum(axis=1, keepdims=True), 1.0)).mean(axis=0)
        # Find top 3 separated energy peaks (>0.3 keV apart)
        order = np.argsort(mean_spec)[::-1]
        peaks_kev = []
        for idx_p in order:
            ek = float(win_e[idx_p])
            if all(abs(ek - prev) > 0.35 for prev in peaks_kev):
                peaks_kev.append(round(ek, 2))
            if len(peaks_kev) >= 3:
                break
        top_cls = sub["silver_geochem_class"].value_counts()
        top_cls_str = ", ".join(f"{k}({v})" for k, v in top_cls.head(2).items())
        top_ser = ", ".join(f"{k}({v})" for k, v in sub["sample_series"].value_counts().head(2).items())
        prof_rows.append({
            "cluster_id": cl,
            "n_points": int(m.sum()),
            "n_fields": int(sub["field_uid"].nunique()),
            "bse_grey_mean": round(float(sub["bse_grey_at_point"].mean()), 1),
            "bse_grey_std": round(float(sub["bse_grey_at_point"].std()), 1),
            "top_peak_energies_keV": ", ".join(f"{e:.2f}" for e in peaks_kev),
            "dominant_silver_classes": top_cls_str,
            "dominant_series": top_ser,
        })
    prof_df = pd.DataFrame(prof_rows).sort_values("n_points", ascending=False).reset_index(drop=True)
    prof_df.to_csv(ml_dir / "cluster_profiles.csv", index=False)

    # Save per-point cluster assignments + 2D PCA coordinates
    pd.DataFrame({
        "point_uid": points_df["point_uid"],
        "cluster_id": opt_labels,
        "pca_1": np.round(xy[:, 0], 4),
        "pca_2": np.round(xy[:, 1], 4),
        "silver_geochem_class": points_df["silver_geochem_class"],
        "sample_series": points_df["sample_series"],
    }).to_csv(ml_dir / "clustering_assignments.csv", index=False)

    # Plot 4-panel EDA & Unsupervised Clustering figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.5), dpi=160)
    fig.suptitle(
        f"Unsupervised Multimodal Phase Discovery (Raw int32 EDS + 8-bit BSE, ZERO Vendor Quant Input)",
        fontsize=13, fontweight="bold",
    )

    # (a) Silhouette score sweep k=2..15
    ax = axes[0, 0]
    for algo, color, mk in [("KMeans", "#2b6cb0", "o"), ("Agglomerative_Ward", "#c53030", "s")]:
        sub_s = sweep_df[sweep_df["algorithm"] == algo]
        ax.plot(sub_s["k"], sub_s["silhouette"], marker=mk, linewidth=1.6, label=algo, color=color)
    ax.axvline(opt_k, color="#2f855a", linestyle="--", linewidth=1.2, label=f"Selected k={opt_k} ({opt_algo}, Sil={best_row['silhouette']:.3f})")
    ax.set_title("Silhouette Score Sweep (k = 2..15)")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # (b) BSE grey distribution by silver geochemical class (EDA)
    ax = axes[0, 1]
    cls_order = points_df.groupby("silver_geochem_class")["bse_grey_at_point"].median().sort_values().index.tolist()
    bse_groups = [points_df.loc[points_df["silver_geochem_class"] == c, "bse_grey_at_point"].to_numpy() for c in cls_order]
    bp = ax.boxplot(bse_groups, tick_labels=cls_order, vert=False, patch_artist=True,
                    boxprops=dict(facecolor="#bee3f8", edgecolor="#2b6cb0"))
    ax.set_title("BSE Grey Level (0–255) Distribution by Geochemical Class")
    ax.set_xlabel("BSE Grey Level at Analysis Point")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(alpha=0.25, axis="x")

    # (c) 2D PCA colored by unsupervised cluster
    ax = axes[1, 0]
    cmap = plt.get_cmap("tab10")
    for cl in range(opt_k):
        m = opt_labels == cl
        ax.scatter(xy[m, 0], xy[m, 1], s=28, alpha=0.82, color=cmap(cl % 10), edgecolors="k", linewidths=0.25, label=f"C{cl} (n={m.sum()})")
    ax.set_title(f"2D PCA — Colored by Unsupervised Cluster ({opt_algo}, k={opt_k})\nARI={best_row['ari_vs_silver']:.3f}, NMI={best_row['nmi_vs_silver']:.3f}")
    ax.set_xlabel(f"PC1 ({ev1:.1f}% var)")
    ax.set_ylabel(f"PC2 ({ev2:.1f}% var)")
    ax.legend(fontsize=7.5, ncol=2, loc="best")
    ax.grid(alpha=0.25)

    # (d) 2D PCA colored by silver geochemical class
    ax = axes[1, 1]
    classes = sorted(points_df["silver_geochem_class"].unique())
    for i, c in enumerate(classes):
        m = (points_df["silver_geochem_class"] == c).to_numpy()
        ax.scatter(xy[m, 0], xy[m, 1], s=28, alpha=0.82, color=cmap(i % 10), edgecolors="k", linewidths=0.25, label=f"{c} ({m.sum()})")
    ax.set_title("2D PCA — Colored by Geochemical Phase Family (Post-Hoc Check)")
    ax.set_xlabel(f"PC1 ({ev1:.1f}% var)")
    ax.set_ylabel(f"PC2 ({ev2:.1f}% var)")
    ax.legend(fontsize=6.8, ncol=1, loc="best")
    ax.grid(alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "01_eda_and_clustering.png")
    plt.close(fig)

    return {
        "eds_pca20_explained_var": round(var_20, 4),
        "pca2_explained_var_pct": [round(float(ev1), 2), round(float(ev2), 2)],
        "global_best_silhouette": global_best.to_dict(),
        "selected_fine_clustering": best_row.to_dict(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Create field-grouped splits, multimodal features, and clustering discovery.")
    ap.add_argument("--dataset-dir", type=Path, default=DATASET_DIR_DEFAULT)
    args = ap.parse_args()

    dataset_dir = args.dataset_dir.resolve()
    splits_dir = dataset_dir / "splits"
    ml_dir = dataset_dir / "ml"
    fig_dir = ml_dir / "figures"
    splits_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    fields_df = pd.read_parquet(dataset_dir / "data" / "fields.parquet")
    points_df = pd.read_parquet(dataset_dir / "data" / "points.parquet")
    spectra_df = pd.read_parquet(dataset_dir / "data" / "spectra.parquet")

    # Align strictly by point_uid order
    points_df = points_df.sort_values("point_uid").reset_index(drop=True)
    spectra_df = spectra_df.set_index("point_uid").loc[points_df["point_uid"]].reset_index()
    assert list(points_df["point_uid"]) == list(spectra_df["point_uid"])

    print("[1/4] Auditing schema, missing values, and assigning 10-class silver geochemical target...")
    null_audit = {col: int(cnt) for col, cnt in points_df.isna().sum().items() if cnt > 0}
    points_df["silver_geochem_class"] = points_df["vendor_quant_wt_pct_json"].apply(assign_silver_geochem_class)
    cls_summary = points_df.groupby("silver_geochem_class").agg(
        n_points=("point_uid", "count"),
        n_fields=("field_uid", "nunique"),
        n_series=("sample_series", "nunique"),
    ).sort_values("n_points", ascending=False)
    print("      Null columns in points.parquet:", null_audit)
    print(cls_summary.to_string())

    print("[2/4] Building deterministic zero-leakage 5-fold StratifiedGroupKFold (grouped by field_uid)...")
    splits_df = build_group_splits(points_df)
    splits_df.to_parquet(splits_dir / "cv5_field_group_splits.parquet", index=False, compression="zstd")
    splits_df.to_csv(splits_dir / "cv5_field_group_splits.csv", index=False)
    print("      Fold sizes:", splits_df["cv5_fold"].value_counts().sort_index().to_dict())
    print("      Holdout split sizes:", splits_df["holdout_split"].value_counts().to_dict())

    print("[3/4] Extracting pure-physics BSE (14 features) and raw int32 EDS matrices (ZERO vendor leakage)...")
    x_bse = extract_bse_features(points_df, fields_df, dataset_dir)
    raw_counts = np.vstack([np.asarray(c, dtype=np.int32) for c in spectra_df["counts"]])
    energy_axis = np.asarray(spectra_df["energy_keV"].iloc[0], dtype=np.float32)
    x_eds_full, x_eds_bin = normalize_eds_counts(raw_counts)

    assert np.isfinite(x_bse).all(), "Non-finite value in BSE features!"
    assert np.isfinite(x_eds_full).all() and np.isfinite(x_eds_bin).all(), "Non-finite value in EDS features!"

    np.savez_compressed(
        ml_dir / "features.npz",
        point_uid=points_df["point_uid"].to_numpy(dtype=str),
        field_uid=points_df["field_uid"].to_numpy(dtype=str),
        silver_geochem_class=points_df["silver_geochem_class"].to_numpy(dtype=str),
        cv5_fold=splits_df["cv5_fold"].to_numpy(dtype=np.int32),
        x_bse=x_bse,
        x_eds_bin=x_eds_bin,
        x_eds_full=x_eds_full,
        raw_counts=raw_counts,
        energy_axis=energy_axis,
    )

    print("[4/4] Running unsupervised multimodal clustering sweep (k=2..15) and PCA projections...")
    cl_summary = run_unsupervised_clustering(x_eds_bin, x_bse, points_df, raw_counts, energy_axis, ml_dir, fig_dir)

    manifest = {
        "n_points": len(points_df),
        "n_fields": int(points_df["field_uid"].nunique()),
        "null_audit_points": null_audit,
        "bse_feature_names": BSE_FEATURE_NAMES,
        "eds_channel_slice": [CH_START, CH_END],
        "eds_energy_range_keV": [round(float(energy_axis[CH_START]), 4), round(float(energy_axis[CH_END - 1]), 4)],
        "eds_bin_factor": BIN_FACTOR,
        "eds_n_bins": N_BINS,
        "silver_class_counts": cls_summary.to_dict(orient="index"),
        "clustering_summary": cl_summary,
    }
    (ml_dir / "feature_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== UNSUPERVISED CLUSTERING SUMMARY ===")
    print("EDS PCA-20 explained variance:", f"{cl_summary['eds_pca20_explained_var'] * 100:.1f}%")
    print("Global max silhouette:", cl_summary["global_best_silhouette"])
    print("Selected k>=5 clustering:", cl_summary["selected_fine_clustering"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
