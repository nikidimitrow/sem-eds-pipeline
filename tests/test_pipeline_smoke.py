# SPDX-FileCopyrightText: 2026 Nikolay Dimitrow
# SPDX-License-Identifier: Apache-2.0
"""Synthetic smoke, license-boundary, and ONNX parity tests for sem-eds-pipeline."""

from __future__ import annotations

import ast
import importlib.util
import py_compile
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PIPE_DIR = ROOT / "pipeline"
EXT_DIR = ROOT / "external_validation"
FORBIDDEN_GPL_IMPORTS = {"rosettasciio", "rsciio", "hyperspy", "exspy"}


def test_all_pipeline_scripts_compile_and_have_zero_gpl_imports():
    pipe_scripts = sorted(PIPE_DIR.glob("*.py"))
    ext_scripts = sorted(EXT_DIR.glob("*.py"))
    assert len(pipe_scripts) == 8
    assert len(ext_scripts) >= 1
    for script in pipe_scripts + ext_scripts:
        py_compile.compile(str(script), doraise=True)
        tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0].lower()
                    assert top not in FORBIDDEN_GPL_IMPORTS, f"GPL import {top} in {script.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0].lower()
                assert top not in FORBIDDEN_GPL_IMPORTS, f"GPL import {top} in {script.name}"


def test_no_hardcoded_user_paths_or_personal_emails():
    targets = (
        list(PIPE_DIR.glob("*.py"))
        + list(EXT_DIR.glob("*.py"))
        + list(EXT_DIR.glob("*.md"))
        + list(EXT_DIR.glob("*.json"))
        + [ROOT / "README.md", ROOT / "CITATION.cff"]
    )
    for path in targets:
        txt = path.read_text(encoding="utf-8")
        assert not re.search(r"[A-Za-z]:\\Users\\", txt), f"Windows user path in {path.name}"
        assert not re.search(r"[\w.+-]+@(?:gmail|yahoo|outlook|abv)\.\w+", txt), f"Email in {path.name}"


def test_preprocess_and_pure_onnx_pca_ood_parity(tmp_path):
    spec = importlib.util.spec_from_file_location("train_mod", PIPE_DIR / "07_train_export_onnx_v01.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(123)
    e = np.arange(2048, dtype=np.float64) * 0.01
    # Synthetic 40-spectrum matrix across 264 energy bins
    raw_counts = rng.poisson(200.0, size=(40, 2048)).astype(np.int32)
    X = mod.energy_bin_log_normalize(raw_counts, e)
    assert X.shape == (40, mod.N_BINS)
    assert np.all(np.isfinite(X))

    scaler = StandardScaler().fit(X)
    pca = PCA(n_components=10, random_state=42).fit(scaler.transform(X))
    out_onnx = tmp_path / "ood_test.onnx"
    mod.export_ood_pca_onnx(scaler, pca, out_onnx)

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    ort_mse, ort_maha = sess.run(None, {"eds_binned_log": X.astype(np.float32)})

    z = scaler.transform(X)
    t = pca.transform(z)
    z_rec = pca.inverse_transform(t)
    sk_mse = np.mean((z - z_rec) ** 2, axis=1)
    sk_maha = np.sum((t ** 2) / np.maximum(pca.explained_variance_, 1e-6), axis=1)

    assert np.max(np.abs(ort_mse - sk_mse)) < 1e-5
    assert np.max(np.abs(ort_maha - sk_maha)) < 1e-3


def test_v02_klnmf_nb_ood_pure_onnx_parity(tmp_path):
    spec = importlib.util.spec_from_file_location("ood_v02_mod", PIPE_DIR / "08_train_export_ood_v02.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(7)
    # 30 synthetic 264-bin training spectra + 5 unseen-peak probes
    base = np.full((30, mod.N_BINS), 10.0, dtype=np.float64)
    base[:, 30:35] += rng.uniform(500.0, 2000.0, size=(30, 5))
    base[:, 100:105] += rng.uniform(500.0, 2000.0, size=(30, 5))
    B = mod.fit_kl_nmf_basis(base, k_comp=4)

    probes = base[:5].copy()
    probes[0, 150:154] += 1500.0  # strong unseen peak around bin 151 (~9.2 keV)

    out_onnx = tmp_path / "ood_v02_test.onnx"
    mod.export_klnmf_nb_onnx(B, phi=0.01, q_floor=2e-4, n_iter=10, top_m=4, out_path=out_onnx)

    np_top4, np_mean, np_e = mod.score_klnmf_nb(probes, B, phi=0.01, q_floor=2e-4, n_iter=10, top_m=4)
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    ort_top4, ort_mean, ort_e = sess.run(None, {"eds_binned_counts": probes.astype(np.float32)})

    assert np.max(np.abs(np_top4 - ort_top4)) < 1e-2
    assert np.max(np.abs(np_mean - ort_mean)) < 1e-2
    assert np.allclose(np_e, ort_e)
    assert ort_top4[0] > ort_top4[1] * 5.0
