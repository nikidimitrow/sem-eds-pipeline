#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nikolay Dimitrow
# SPDX-License-Identifier: Apache-2.0
"""
Step 1 of the local JEOL SEM-EDS dataset pipeline:
  1. Read-only inventory & SHA-256 deduplication of raw JEOL sessions.
  2. Lossless export via isolated GPL-3.0-or-later subprocess
     (vendor/jeol-sp3-export/parse_jeol_sp3.py v1.1.3 using .venv-exporter).
  3. Strict Operator PII & local-path scrubbing across .msa, metadata.json,
     tree_*.json (both value and raw_hex), and report.txt, with recomputed
     outputs_sha256.
  4. Zero-leak byte-level verification audit and read-only raw-archive proof.

Strictly respects the GPL-3.0-or-later / Apache-2.0 file boundary: this script
never imports rosettasciio or parse_jeol_sp3.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
RAW_ROOT_DEFAULT = WORKSPACE / "raw_data"
EXPORTER_PYTHON = WORKSPACE / ".venv-exporter" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
EXPORTER_SCRIPT = WORKSPACE / "vendor" / "jeol-sp3-export" / "parse_jeol_sp3.py"
DATASET_DIR_DEFAULT = WORKSPACE / "dataset"
STAGING_DIR = WORKSPACE / "_staging_exports"

DATE_RE_DMY = re.compile(r"^(\d{2})\.(\d{2})\.(\d{4})$")
DATE_RE_YMD = re.compile(r"^(\d{4})\.(\d{2})\.(\d{2})$")
PII_KEYS_LOWER = {"operator", "cm_operator", "$cm_operator"}
GENERIC_NON_PII_TOKENS = {"jeol", "user", "admin", "operator", "default", "redacted", "unknown", "none", "n/a"}


def is_personal_pii_token(tok: str) -> bool:
    t = tok.strip()
    return len(t) >= 3 and t.lower() not in GENERIC_NON_PII_TOKENS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_img_txt(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="latin-1", errors="replace").splitlines():
        line = line.strip()
        if not line or not line.startswith("$"):
            continue
        parts = line.split(None, 1)
        key = parts[0].lstrip("$")
        val = parts[1].strip() if len(parts) > 1 else ""
        out[key] = val
    return out


def normalize_date_from_folder(rel_parts: tuple[str, ...], img_txt: dict[str, str]) -> str:
    cm_date = img_txt.get("CM_DATE", "").strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}$", cm_date):
        return cm_date
    if rel_parts:
        top = rel_parts[0]
        m = DATE_RE_DMY.match(top)
        if m:
            return f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
        m = DATE_RE_YMD.match(top)
        if m:
            return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return "unknown-date"


def infer_series(session_name: str, rel_parts: tuple[str, ...]) -> tuple[str, str]:
    """Return generic (sample_series, material_group_hint) inferred from folder prefix."""
    m = re.match(r"^([A-Za-z]+(?:[-_][A-Za-z0-9]+)?)", session_name.strip())
    if m:
        series = m.group(1)
    else:
        series = rel_parts[1] if len(rel_parts) >= 2 else session_name
    return series, "unspecified"


def session_fingerprint(session_dir: Path) -> tuple[str, int, int]:
    """Deterministic SHA-256 fingerprint over core session binary & metadata files."""
    h = hashlib.sha256()
    sp3_count = 0
    core_files: list[tuple[str, Path]] = []
    for p in sorted(session_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(session_dir).as_posix()
        ext = p.suffix.lower()
        if ext == ".asw":
            core_files.append(("__ASW__", p))
        elif ext == ".sp3":
            sp3_count += 1
            core_files.append((rel, p))
        elif rel.lower() in {
            "sample000/view001/000000.bmp",
            "sample000/view001/000001.bmp",
            "img.txt",
        }:
            core_files.append((rel.lower(), p))
    core_files.sort(key=lambda x: x[0])
    for norm_rel, p in core_files:
        fhash = sha256_file(p)
        h.update(f"{norm_rel}:{fhash}\n".encode("utf-8"))
    return h.hexdigest(), len(core_files), sp3_count


def snapshot_raw_archive(raw_root: Path) -> dict[str, tuple[int, int]]:
    """Fast integrity snapshot (size, mtime_ns) of every file in raw_root."""
    snap: dict[str, tuple[int, int]] = {}
    for p in sorted(raw_root.rglob("*")):
        if p.is_file():
            st = p.stat()
            snap[p.relative_to(raw_root).as_posix()] = (st.st_size, st.st_mtime_ns)
    return snap


def discover_sessions(raw_root: Path) -> tuple[list[dict], list[dict]]:
    """Discover all .asw session folders and non-session archival items."""
    asw_dirs: dict[Path, list[Path]] = {}
    for p in sorted(raw_root.rglob("*.asw")):
        if p.is_file():
            asw_dirs.setdefault(p.parent, []).append(p)

    records: list[dict] = []
    for sdir, asw_list in sorted(asw_dirs.items()):
        rel = sdir.relative_to(raw_root)
        rel_parts = rel.parts
        img_txt = parse_img_txt(sdir / "img.txt")
        iso_date = normalize_date_from_folder(rel_parts, img_txt)
        fp, n_core, n_sp3 = session_fingerprint(sdir)
        has_date_prefix = bool(
            rel_parts and (DATE_RE_DMY.match(rel_parts[0]) or DATE_RE_YMD.match(rel_parts[0]))
        )
        docx_files = sorted(p.name for p in sdir.glob("*.docx"))
        series, mat_hint = infer_series(sdir.name, rel_parts)
        records.append({
            "raw_dir": sdir,
            "rel_path": rel.as_posix(),
            "session_name": sdir.name,
            "asw_file": asw_list[0].name,
            "n_asw": len(asw_list),
            "n_sp3": n_sp3,
            "n_core_files": n_core,
            "has_docx": len(docx_files) > 0,
            "docx_files": ";".join(docx_files),
            "session_date": iso_date,
            "sample_series": series,
            "material_group_hint": mat_hint,
            "fingerprint_sha256": fp,
            "has_date_prefix": has_date_prefix,
            "cm_operator_present": bool(img_txt.get("CM_OPERATOR", "").strip()),
        })

    # Deduplicate by fingerprint_sha256, keeping dated canonical folder first
    by_fp: dict[str, list[dict]] = {}
    for rec in records:
        by_fp.setdefault(rec["fingerprint_sha256"], []).append(rec)

    unique_sessions: list[dict] = []
    manifest_rows: list[dict] = []
    used_uids: set[str] = set()

    for fp, group in sorted(by_fp.items(), key=lambda kv: (kv[1][0]["session_date"], kv[1][0]["rel_path"])):
        group.sort(key=lambda r: (not r["has_date_prefix"], len(r["rel_path"]), r["rel_path"]))
        canonical = group[0]
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", canonical["session_name"])
        field_uid = f"{canonical['session_date']}__{safe_name}"
        if field_uid in used_uids:
            raise RuntimeError(f"Duplicate field_uid generated: {field_uid}")
        used_uids.add(field_uid)
        canonical["field_uid"] = field_uid
        canonical["status"] = "INCLUDED"
        canonical["duplicate_of"] = ""
        unique_sessions.append(canonical)
        manifest_rows.append({
            "item_type": "session_folder",
            "rel_path": canonical["rel_path"],
            "field_uid": field_uid,
            "session_date": canonical["session_date"],
            "sample_series": canonical["sample_series"],
            "n_sp3": canonical["n_sp3"],
            "fingerprint_sha256": fp,
            "status": "INCLUDED",
            "reason": "canonical unique session",
        })
        for dup in group[1:]:
            manifest_rows.append({
                "item_type": "session_folder",
                "rel_path": dup["rel_path"],
                "field_uid": field_uid,
                "session_date": dup["session_date"],
                "sample_series": dup["sample_series"],
                "n_sp3": dup["n_sp3"],
                "fingerprint_sha256": fp,
                "status": "EXCLUDED_DUPLICATE",
                "reason": f"SHA-256 bit-identical core files to {canonical['rel_path']}",
            })

    # Also record .zip files and non-session folders like 2026.10.13/K
    for zp in sorted(raw_root.rglob("*.zip")):
        if zp.is_file():
            manifest_rows.append({
                "item_type": "zip_archive",
                "rel_path": zp.relative_to(raw_root).as_posix(),
                "field_uid": "",
                "session_date": "",
                "sample_series": "",
                "n_sp3": 0,
                "fingerprint_sha256": sha256_file(zp),
                "status": "EXCLUDED_ARCHIVE_DUPLICATE",
                "reason": "packed copy of already-unpacked session folder",
            })

    k_dir = raw_root / "2026.10.13" / "K"
    if k_dir.is_dir():
        manifest_rows.append({
            "item_type": "survey_only_folder",
            "rel_path": "2026.10.13/K",
            "field_uid": "",
            "session_date": "2026-10-13",
            "sample_series": "K",
            "n_sp3": 0,
            "fingerprint_sha256": "",
            "status": "EXCLUDED_NO_EDS_SESSION",
            "reason": "contains only survey JPG/TXT images, no .asw or .SP3 files",
        })

    unique_sessions.sort(key=lambda r: r["field_uid"])
    return unique_sessions, manifest_rows


def scrub_tree_node(node: dict, pii_tokens: set[str]) -> int:
    """Recursively redact Operator nodes in tree_*.json (both value and raw_hex)."""
    redacted_count = 0
    name = str(node.get("name", ""))
    if name.lower() in PII_KEYS_LOWER:
        val = node.get("value")
        if isinstance(val, str) and val.strip():
            pii_tokens.add(val.strip())
        node["value"] = "REDACTED"
        if "raw_hex" in node:
            node["raw_hex"] = ""
        node["pii_redacted"] = True
        redacted_count += 1
    for child in node.get("children", []):
        if isinstance(child, dict):
            redacted_count += scrub_tree_node(child, pii_tokens)
    return redacted_count


def scrub_text_tokens(text: str, pii_tokens: set[str], extra_paths: list[str]) -> str:
    out = text
    for pstr in extra_paths:
        if pstr:
            out = out.replace(pstr, "<export_dir>")
            out = out.replace(pstr.replace("\\", "/"), "<export_dir>")
    # Also redact any Windows user profile path pattern
    out = re.sub(r"[A-Za-z]:\\Users\\[^\\\s\"']+\\[^\s\"']*", "<local_path>", out)
    out = re.sub(r"[A-Za-z]:/Users/[^/\s\"']+/[^\s\"']*", "<local_path>", out)
    for tok in sorted((t for t in pii_tokens if is_personal_pii_token(t)), key=len, reverse=True):
        out = re.sub(re.escape(tok), "REDACTED", out, flags=re.IGNORECASE)
    return out


def export_and_scrub_one(session: dict, final_exports_root: Path, staging_root: Path) -> dict:
    field_uid = session["field_uid"]
    raw_dir: Path = session["raw_dir"]
    stage_dir = staging_root / field_uid
    final_dir = final_exports_root / field_uid

    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(EXPORTER_PYTHON),
        str(EXPORTER_SCRIPT),
        "--input",
        str(raw_dir),
        "--out",
        str(stage_dir),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )

    pii_tokens: set[str] = set()
    # Read operator from raw img.txt in memory ONLY to build exact leak-check set
    raw_img_txt = parse_img_txt(raw_dir / "img.txt")
    if raw_img_txt.get("CM_OPERATOR", "").strip():
        pii_tokens.add(raw_img_txt["CM_OPERATOR"].strip())

    if proc.returncode == 2:
        return {
            "field_uid": field_uid,
            "rel_path": session["rel_path"],
            "returncode": proc.returncode,
            "error": proc.stderr.strip()[:500],
            "pii_tokens": pii_tokens,
            "n_pass": 0,
            "n_warn": 0,
            "n_fail": 0,
            "n_skip": 0,
        }

    meta_path = stage_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Collect operator tokens from metadata.json before redacting
    img_txt_meta = meta.get("img_txt") or {}
    if isinstance(img_txt_meta, dict) and str(img_txt_meta.get("CM_OPERATOR", "")).strip():
        pii_tokens.add(str(img_txt_meta["CM_OPERATOR"]).strip())
        img_txt_meta["CM_OPERATOR"] = "REDACTED"

    for sp in (meta.get("spectra") or {}).values():
        if isinstance(sp, dict) and str(sp.get("operator", "")).strip():
            pii_tokens.add(str(sp["operator"]).strip())
            sp["operator"] = "REDACTED"

    # Scrub all tree_*.json
    n_tree_redacted = 0
    for tree_path in sorted(stage_dir.glob("tree_*.json")):
        tree = json.loads(tree_path.read_text(encoding="utf-8"))
        n_tree_redacted += scrub_tree_node(tree, pii_tokens)
        tree_path.write_text(json.dumps(tree, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    # Scrub all *.msa (#OWNER header)
    n_msa_redacted = 0
    for msa_path in sorted(stage_dir.glob("*.msa")):
        lines = msa_path.read_text(encoding="utf-8", errors="replace").splitlines()
        new_lines = []
        for ln in lines:
            if ln.upper().startswith("#OWNER"):
                colon_idx = ln.find(":")
                if colon_idx != -1:
                    val = ln[colon_idx + 1:].strip()
                    if val:
                        pii_tokens.add(val)
                    ln = ln[:colon_idx + 1] + " REDACTED"
                    n_msa_redacted += 1
            new_lines.append(ln)
        text = "\n".join(new_lines) + "\n"
        text = scrub_text_tokens(text, pii_tokens, [str(stage_dir), str(raw_dir)])
        msa_path.write_text(text, encoding="utf-8")

    # Scrub report.txt
    report_path = stage_dir / "report.txt"
    if report_path.is_file():
        rep_txt = report_path.read_text(encoding="utf-8", errors="replace")
        rep_txt = scrub_text_tokens(rep_txt, pii_tokens, [str(stage_dir), str(raw_dir)])
        report_path.write_text(rep_txt, encoding="utf-8")

    # Add dataset provenance & PII sanitization metadata, recompute outputs_sha256
    meta["dataset_field_uid"] = field_uid
    meta["dataset_session_date"] = session["session_date"]
    meta["dataset_sample_series"] = session["sample_series"]
    meta["dataset_material_group_hint"] = session["material_group_hint"]
    meta["pii_sanitization"] = {
        "operator_redacted": True,
        "local_paths_redacted": True,
        "msa_owner_fields_redacted": n_msa_redacted,
        "tree_nodes_redacted": n_tree_redacted,
        "note": "Operator PII and local filesystem paths removed post-export; outputs_sha256 recomputed.",
    }

    new_outputs_sha: dict[str, str] = {}
    for p in sorted(stage_dir.iterdir()):
        if p.is_file() and p.name != "metadata.json":
            new_outputs_sha[p.name] = sha256_file(p)
    meta["outputs_sha256"] = new_outputs_sha
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")

    # Count validation outcomes
    val_items = meta.get("validation") or []
    counts = {"PASS": 0, "WARN": 0, "FAIL": 0, "SKIPPED": 0}
    failed_checks: list[str] = []
    warn_checks: list[str] = []
    for item in val_items:
        st = item.get("status", "")
        if st in counts:
            counts[st] += 1
        if st == "FAIL":
            failed_checks.append(f"[{item.get('group')}] {item.get('name')}: {item.get('observed')}")
        elif st == "WARN":
            warn_checks.append(f"[{item.get('group')}] {item.get('name')}: {item.get('observed')}")

    # Move clean directory into final dataset/exports/<field_uid>
    if final_dir.exists():
        shutil.rmtree(final_dir)
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(stage_dir), str(final_dir))

    return {
        "field_uid": field_uid,
        "rel_path": session["rel_path"],
        "returncode": proc.returncode,
        "error": "",
        "pii_tokens": pii_tokens,
        "n_pass": counts["PASS"],
        "n_warn": counts["WARN"],
        "n_fail": counts["FAIL"],
        "n_skip": counts["SKIPPED"],
        "failed_checks": failed_checks,
        "warn_checks": warn_checks,
        "n_spectra": len(meta.get("spectra") or {}),
    }


def verify_zero_pii_leaks(exports_root: Path, pii_tokens: set[str]) -> list[str]:
    """
    Two-layer Zero-Leak Audit:
      1. Structural check on all metadata.json, *.msa (#OWNER), and tree_*.json (Operator nodes).
      2. Byte-level scan across all exported files for personal operator tokens (plain + hex) and local user paths.
    """
    leaks: list[str] = []

    # Layer 1: structural redaction verification
    for mf in sorted(exports_root.glob("*/metadata.json")):
        mj = json.loads(mf.read_text(encoding="utf-8"))
        img_op = (mj.get("img_txt") or {}).get("CM_OPERATOR")
        if img_op not in (None, "", "REDACTED"):
            leaks.append(f"{mf.relative_to(exports_root).as_posix()}: img_txt.CM_OPERATOR not REDACTED")
        for fn, sp in (mj.get("spectra") or {}).items():
            if sp.get("operator") not in (None, "", "REDACTED"):
                leaks.append(f"{mf.relative_to(exports_root).as_posix()}: spectra.{fn}.operator not REDACTED")

    for msa in sorted(exports_root.glob("*/*.msa")):
        for ln in msa.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.upper().startswith("#OWNER"):
                val = ln.split(":", 1)[1].strip() if ":" in ln else ""
                if val != "REDACTED":
                    leaks.append(f"{msa.relative_to(exports_root).as_posix()}: #OWNER not REDACTED")

    def _check_tree(node: dict, rel: str) -> None:
        if str(node.get("name", "")).lower() in PII_KEYS_LOWER:
            if node.get("value") != "REDACTED" or node.get("raw_hex", "") != "":
                leaks.append(f"{rel}: Operator node not REDACTED")
        for ch in node.get("children", []):
            if isinstance(ch, dict):
                _check_tree(ch, rel)

    for tf in sorted(exports_root.glob("*/tree_*.json")):
        _check_tree(json.loads(tf.read_text(encoding="utf-8")), tf.relative_to(exports_root).as_posix())

    # Layer 2: byte-level scan for personal operator tokens + Windows user paths
    personal_tokens = [t for t in sorted(pii_tokens) if is_personal_pii_token(t)]
    needles_bytes: list[tuple[str, bytes]] = []
    for tok in personal_tokens:
        needles_bytes.append(("personal_operator_plain", tok.lower().encode("utf-8")))
        hx = tok.encode("ascii", errors="ignore").hex().lower().encode("ascii")
        if len(hx) >= 6:
            needles_bytes.append(("personal_operator_hex", hx))
    home_tok = Path.home().name.lower().encode("utf-8")
    if len(home_tok) >= 3:
        needles_bytes.append(("user_home_bs", b"\\users\\" + home_tok + b"\\"))
        needles_bytes.append(("user_home_fs", b"/users/" + home_tok + b"/"))

    for p in sorted(exports_root.rglob("*")):
        if not p.is_file():
            continue
        raw_low = p.read_bytes().lower()
        for label, needle in needles_bytes:
            if needle and needle in raw_low:
                leaks.append(f"{p.relative_to(exports_root).as_posix()} matched {label}")
    return leaks


def main() -> int:
    ap = argparse.ArgumentParser(description="Deduplicate, export via jeol-sp3-export v1.1.4, and scrub PII.")
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT_DEFAULT)
    ap.add_argument("--dataset-dir", type=Path, default=DATASET_DIR_DEFAULT)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if not EXPORTER_PYTHON.is_file():
        print(f"ERROR: exporter venv python not found: {EXPORTER_PYTHON}", file=sys.stderr)
        return 2
    if not EXPORTER_SCRIPT.is_file():
        print(f"ERROR: exporter script not found: {EXPORTER_SCRIPT}", file=sys.stderr)
        return 2

    raw_root = args.raw_root.resolve()
    dataset_dir = args.dataset_dir.resolve()
    exports_root = dataset_dir / "exports"
    qa_dir = dataset_dir / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Snapshotting read-only raw archive: {raw_root}")
    before_snap = snapshot_raw_archive(raw_root)
    print(f"      Raw files snapshotted: {len(before_snap)}")

    print("[2/4] Discovering & deduplicating JEOL sessions...")
    unique_sessions, manifest_rows = discover_sessions(raw_root)
    total_sp3 = sum(s["n_sp3"] for s in unique_sessions)
    print(f"      Unique sessions: {len(unique_sessions)} | Total unique .SP3: {total_sp3}")

    manifest_csv = qa_dir / "dedup_manifest.csv"
    with open(manifest_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "item_type", "rel_path", "field_uid", "session_date",
                "sample_series", "n_sp3", "fingerprint_sha256", "status", "reason",
            ],
        )
        w.writeheader()
        w.writerows(manifest_rows)

    print(f"[3/4] Running isolated GPL exporter (v1.1.3) + PII scrubber across {len(unique_sessions)} sessions (workers={args.workers})...")
    if STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR)
    STAGING_DIR.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    all_pii_tokens: set[str] = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(export_and_scrub_one, sess, exports_root, STAGING_DIR): sess["field_uid"]
            for sess in unique_sessions
        }
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            done += 1
            all_pii_tokens.update(res.pop("pii_tokens", set()))
            results.append(res)
            if done % 10 == 0 or done == len(unique_sessions) or res["returncode"] != 0:
                print(
                    f"      [{done:2d}/{len(unique_sessions)}] {res['field_uid']}: rc={res['returncode']} "
                    f"(PASS={res['n_pass']}, WARN={res['n_warn']}, FAIL={res['n_fail']})"
                )

    if STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR)

    results.sort(key=lambda r: r["field_uid"])
    export_summary_path = qa_dir / "export_validation_summary.json"
    export_summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    rc_counts = {0: 0, 1: 0, 2: 0}
    for r in results:
        rc_counts[r["returncode"]] = rc_counts.get(r["returncode"], 0) + 1
    print(f"      Exporter exit codes: rc=0 (all mandatory pass): {rc_counts[0]}, rc=1 (mandatory fail): {rc_counts[1]}, rc=2 (fatal): {rc_counts[2]}")

    print(f"[4/4] Running Zero-Leak PII & local-path audit across {exports_root} (tokens tracked: {len(all_pii_tokens)}, never printed)...")
    leaks = verify_zero_pii_leaks(exports_root, all_pii_tokens)
    if leaks:
        print(f"ERROR: PII/path leak detected in {len(leaks)} file(s):", file=sys.stderr)
        for lk in leaks[:20]:
            print(f"  - {lk}", file=sys.stderr)
        return 3
    print("      ZERO PII/local-path leaks verified across all exported bytes.")

    after_snap = snapshot_raw_archive(raw_root)
    if before_snap != after_snap:
        print("ERROR: Raw archive changed during export!", file=sys.stderr)
        return 4
    print(f"      Read-only proof PASS: all {len(after_snap)} raw files untouched (identical size + mtime_ns).")

    if rc_counts[2] > 0:
        print("ERROR: One or more sessions had fatal exit code 2.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
