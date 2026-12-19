# sem-eds-pipeline (`Apache-2.0`)

Reproducible, license-isolated Python pipeline for curating JEOL Analysis Station SEM-EDS sessions (`.asw` / `.SP3` / `.BMP`) into lossless `int32` Parquet datasets, running independent physics QA, generating mineralogist review workbooks, benchmarking multimodal models under Binomial Poisson Thinning, and exporting lightweight ONNX phase-family + PCA-20 OOD models.

**Zero private data is included in this repository.** All scripts operate strictly read-only on your local archive and enforce a clean process/file boundary between GPL and Apache-2.0 code.

## License Boundary Architecture

| Stage / Component | License | Interface |
|---|---|---|
| [`jeol-sp3-export`](https://github.com/nikidimitrow/jeol-sp3-export) (`v1.1.4`, `.venv-exporter`) | `GPL-3.0-or-later` | Invoked **strictly as an isolated CLI subprocess** (`subprocess.run`) writing open `.msa`, `.csv`, `.tif`, `.json` files. Never imported. |
| [`eds_scan`](https://github.com/nikidimitrow/jeol-sp3-space) (`v0.2.0`) | `Apache-2.0` | Physics-based bounded-NNLS missed-element and pile-up/escape scanner over open `.msa` / `metadata.json`. |
| `pipeline/01`–`07` (this repo, `.venv`) | `Apache-2.0` | Deduplication, PII scrubbing, lossless `int32` Parquet packaging, `xraydb` calibration drift audit, Excel/HTML expert review package, zero-leakage `StratifiedGroupKFold` ML + Binomial Poisson Thinning, and ONNX + pure-ONNX PCA-20 OOD export. |

## Pipeline Stages

| Script | Responsibility |
|---|---|
| `pipeline/01_export_and_scrub.py` | SHA-256 session deduplication, isolated subprocess export, structural & byte-level PII scrubbing, read-only raw archive check |
| `pipeline/02_build_tables_and_qa.py` | Builds `fields.parquet`, `points.parquet`, lossless `int32` `spectra.parquet` / `spectra_long.parquet`, independent `xraydb` energy calibration drift audit, and optional `.docx` report cross-check |
| `pipeline/03_residual_scan_and_report.py` | Runs `eds_scan` missed-element screening, generates QA figures, dataset card draft, and `SHA256SUMS` |
| `pipeline/04_build_expert_review.py` | Builds formatted Excel review workbook (with embedded BSE/EDS thumbnails + dropdowns), UTF-8-BOM CSVs, and an offline HTML review gallery |
| `pipeline/05_ml_splits_and_clustering.py` | Zero-leakage 5-fold `StratifiedGroupKFold` by `field_uid`, deterministic geochemical phase-family rules, and unsupervised PCA/HDBSCAN clustering |
| `pipeline/06_ml_benchmark_and_thinning.py` | Multimodal BSE+EDS benchmark, Leave-One-Date-Out (LODO) cross-date generalization, slice error audit, and Binomial Poisson Thinning stress test |
| `pipeline/07_train_export_onnx_v01.py` | Trains Poisson-augmented 264-bin EDS classifier + pure-ONNX PCA-20 OOD detector (`opset 15`, `zipmap=False`), verifies `<1e-6` sklearn↔ORT parity, and benchmarks CPU latency |

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\Activate.ps1 on Windows
pip install -r requirements.txt

# Run synthetic smoke & license-boundary tests (no raw lab data required)
pytest -q
```

## External Cross-Instrument Validation (`NIST PGM`, `doi:10.18434/mds2-2471`)

Zero-shot cross-laboratory validation of [`geo-microanalysis/sem-eds-phase-classifier-v0.1`](https://huggingface.co/geo-microanalysis/sem-eds-phase-classifier-v0.1) + pure-Rust [`semeds-core`](https://github.com/nikidimitrow/semeds-core) on the public **NIST Platinum-Group Mineral ore dataset** (`512 × 512 × 2048` Ripple cube + 14 certified `4096`-channel `eV` standards, acquired 2018 on a 4-SDD detector, `NIST Open License`, zero private data):

- **Throughput:** All `262,144` raw single pixels (`~648` counts/px) classified in **`0.661 s`** CPU ONNX Runtime (`2.52 µs/px`); `8×8` spatial OOD map in **`30.7 ms`**.
- **Low-Count Generalization:** **`97%`** single-pixel purity on `Mg–Fe Silicate`, **`92%`** on `Augite`, **`88%`** on `Plagioclase`, **`90%`** on `Ilmenite`, and **`0.995`** on NIST certified `FeS₂ std` (`Fe_Sulfide_Pyrite`, `MSE = 0.0935`).
- **OOD Separation (>20× gap):** Unseen **`Chromite (FeCr₂O₄)`** (`MSE = 1.537`), **`Pt std`** (`MSE = 0.597`, preventing a Platinum-as-Gold `Au_Ag_Alloy` false positive), **`Epoxy`** (`MSE = 0.204`), **`Cr std`** (`2.850`), and **`NaCl std`** (`2.840`) are caught as **`OOD_HIGH`**, while in-distribution NIST silicates (`K-Mica 0.058`, `Augite 0.071`) stay `IN_DISTRIBUTION`.
- **Pure-Rust Parity:** `6/6` exact 4-decimal match between Python `onnxruntime` and `semeds-core::phase_classifier`.

![NIST PGM Cross-Instrument Validation](external_validation/nist_pgm_crosscheck_figure.png)

Full reproducible script & report: [`external_validation/nist_pgm_benchmark.py`](external_validation/nist_pgm_benchmark.py) · [`external_validation/nist_pgm_validation_report.md`](external_validation/nist_pgm_validation_report.md).

## Related Ecosystem (`geo-microanalysis`)

- **Published ONNX Model (`Apache-2.0`):** [`geo-microanalysis/sem-eds-phase-classifier-v0.1`](https://huggingface.co/geo-microanalysis/sem-eds-phase-classifier-v0.1)
- **Interactive Browser-Local Demo (`Apache-2.0`):** [`geo-microanalysis/sem-eds-phase-demo`](https://huggingface.co/spaces/geo-microanalysis/sem-eds-phase-demo)
- **Rust Open-Format Core & Pure-Rust Classifier (`Apache-2.0`):** [`nikidimitrow/semeds-core`](https://github.com/nikidimitrow/semeds-core)
- **JEOL `.asw`/`.SP3` Lossless Exporter (`GPL-3.0-or-later`):** [`nikidimitrow/jeol-sp3-export`](https://github.com/nikidimitrow/jeol-sp3-export) ([DOI: 10.5281/zenodo.25277275](https://doi.org/10.5281/zenodo.25277275))
- **Online Converter Space (`GPL-3.0-or-later`):** [`nikidimitrow/jeol-sp3-export`](https://huggingface.co/spaces/nikidimitrow/jeol-sp3-export)
- **Hugging Face Collection:** [JEOL SEM-EDS Open Microanalysis Stack](https://huggingface.co/collections/geo-microanalysis/jeol-sem-eds-open-microanalysis-stack-6b261089240dc30859478e39)
