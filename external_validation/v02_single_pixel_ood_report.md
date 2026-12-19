# v0.2 Technical Validation Report: Count-Invariant Single-Pixel OOD Detection on NIST PGM (`doi:10.18434/mds2-2471`)

**Date:** `2026-12-19` · **License:** `Apache-2.0` (zero GPL, zero private data) · **External Test Data:** NIST Public Data Repository [`doi:10.18434/mds2-2471`](https://doi.org/10.18434/mds2-2471) (`NIST Open License`).

## Abstract & Key Breakthrough
Normalized-feature PCA OOD detectors (`v0.1`) break down on fast SEM-EDS hyperspectral maps (`~648` counts/pixel): a single `0 → 1` Poisson count in a bremsstrahlung bin causes a nonlinear log jump that inflates in-distribution scores by **1,337×–1,611×** and inverts single-pixel Chromite separation (`AUROC = 0.3875 [0.3767, 0.3977]`).

By replacing `log1p`-PCA with a **`55.35 KiB` pure-ONNX (`opset 15`) Overdispersed-Poisson (Negative Binomial) KL-NMF(24)** model whose overdispersion parameter $\phi^* = 0.00877$ is auto-calibrated strictly on 5-fold field-grouped JEOL OOF spectra:
1. **Count-Invariance across 3,410× exposure range:** Median OOF in-distribution score stays within **`4.40–4.64` (±2.6%)** from `266` to `907,175` counts/spectrum.
2. **Raw `1×1` Single-Pixel NIST PGM Separation (NO `8×8` pooling):**
   - `Chromite (FeCr₂O₄)` vs `6,101` NIST in-distribution silicate/oxide pixels: **`AUROC = 1.0000 [1.0000, 1.0000]`**, **`100.0%` TPR @ `0.00%` FPR**!
   - `Chromite + Epoxy` vs in-distribution pixels: **`AUROC = 0.9822 [0.9806, 0.9838]`** (vs `0.7903` in `v0.1`).
3. **14/14 Certified NIST Standards (`15M–84M` cts) + Automatic Peak Attribution:**
   - Certified `FeS₂ std` (`55.9M` cts) scores **`6.89` (`IN_DISTRIBUTION`)**, while all `13/13` unseen pure/salt standards score **`OOD_HIGH` (`65.7–3,406.1`)**, automatically identifying `Cr Kα (5.40 keV)`, `Cl Kα (2.64 keV)`, `F Kα (0.66 keV)`, `Ni Kα (7.50 keV)`, `Br Kα (11.88 keV)`, and `Pt Lα (9.42 keV)`.
4. **Blind Single-Pixel Micro-Inclusion Discovery (`0.004%` of non-chromite map > `p95`):**
   - **#1 Blind Discovery:** Unannotated micron-scale **Fluorite (`CaF₂`)** grain at `(331, 379)` (`score = 135.97`, **`100.0th` pct**, auto-attributed to **`F Kα 0.660 keV`**; confirmed raw counts `Ca Kα = 730`, `F Kα = 179`, `O = 11`, `P = 29` — matching why NIST shipped `CaF2 std.msa`!).
   - **#2:** Micron-scale **Pentlandite `(Fe,Ni)₉S₈`** at `(29, 273)` (`score = 72.64`, **`100.0th` pct**, **`Ni Kα 7.500 keV`**).
   - **Pt–S PGM inclusion** at `(401, 301)` (`1px score = 17.06 > 13.91` fast-map `p99`, **`99.98th` pct**, **`Pt Lα 9.420 keV`**; `3×3 score = 24.90` `OOD_WARN`).
5. **Pure-Rust `semeds-core::ood_nb` Parity:** `7/7` NIST probes match ONNX Runtime on OOD tier and exact `peak_keV` (`< 0.05%` float64↔float32 relative diff), running zero-dependency Apache-2.0 Rust.

![v0.2 Single-Pixel OOD Breakthrough](v02_single_pixel_ood_breakthrough.png)

Machine-readable metrics & bootstrap CIs: [`v02_nist_ood_metrics.json`](v02_nist_ood_metrics.json) · Training & export script: [`pipeline/08_train_export_ood_v02.py`](../pipeline/08_train_export_ood_v02.py).
