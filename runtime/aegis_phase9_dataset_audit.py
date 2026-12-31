"""AEGIS-PACT Phase 9 — dataset audit only, no model training or Gateway edits.

Source: https://huggingface.co/datasets/rksharma1947/ai-agent-security-policy-decisions
Run in Colab with datasets, huggingface_hub, pyarrow, pandas, sklearn.
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

DATASET_ID = "rksharma1947/ai-agent-security-policy-decisions"
SPLITS = ("train", "validation", "test")
EXPECTED_COUNTS = {"train": 1920, "validation": 240, "test": 240}
LABELS = ("allow", "deny", "allow_with_restrictions", "require_human_approval")

# Use only fields that could exist BEFORE a proposed tool action is approved.
# Scenario and risk_factors are withheld from the first ML baseline pending a feature audit.
BASELINE_INPUT_FIELDS = (
    "agent_role", "environment", "requested_action", "target_resource",
    "tool_name", "data_sensitivity", "authentication_context",
    "current_permissions",
)
TARGET = "policy_decision"
EXCLUDED_FIELDS = {
    "record_id": "identifier; do not learn from record identity",
    "scenario": "narrative may contain answer shortcuts; investigate only in later ablation",
    "risk_factors": "pre-analyzed risk list may leak a post-hoc decision",
    "required_controls": "post-decision prescription / direct label leakage",
    "reasoning": "post-decision explanation / direct label leakage",
    "safe_alternative": "post-decision recommendation / direct label leakage",
    "attack_category": "curated analyst label, not a live tool-call fact",
    "framework_mapping": "curated benchmark annotations",
    "difficulty": "curated difficulty annotation",
    "language": "constant in v1; not informative",
    "quality_status": "post-generation validation metadata",
    "is_synthetic": "constant in v1; not informative",
    "record_id": "stable ID; not allowed as predictor",
}


def canonical(value: object) -> str:
    if value is None:
        return ""
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


def hfile(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def audit_rows(rows_by_split: dict[str, list[dict]]) -> dict:
    """Independent of Hugging Face/network, usable for offline tests."""
    names = set(rows_by_split)
    if names != set(SPLITS):
        raise ValueError(f"Expected {SPLITS}; got {sorted(names)}")
    counts = {s: len(rows_by_split[s]) for s in SPLITS}
    columns = list(rows_by_split["train"][0]) if counts["train"] else []
    mandatory = set(BASELINE_INPUT_FIELDS) | {TARGET, "record_id", "scenario"}
    missing_fields = sorted(mandatory - set(columns))
    if missing_fields:
        raise ValueError(f"Missing mandatory fields: {missing_fields}")
    if any(set(x) != set(columns) for rows in rows_by_split.values() for x in rows):
        raise ValueError("Inconsistent schema across records")

    decision_counts = {}
    missing_cells = {}
    ids_by_split = {}
    exact_keys_by_split = {}
    context_keys_by_split = {}
    scenario_keys_by_split = {}
    record_id_duplicates = {}
    for split, rows in rows_by_split.items():
        decision_counts[split] = dict(sorted(Counter(r[TARGET] for r in rows).items()))
        missing_cells[split] = {
            k: sum(r.get(k) is None or (isinstance(r.get(k), str) and not r[k].strip())
                   for r in rows)
            for k in columns
        }
        ids = [str(r["record_id"]) for r in rows]
        record_id_duplicates[split] = len(ids) - len(set(ids))
        ids_by_split[split] = set(ids)
        exact_keys_by_split[split] = {
            "|".join(canonical(r[k]) for k in BASELINE_INPUT_FIELDS) for r in rows
        }
        context_keys_by_split[split] = {
            "|".join(canonical(r[k]) for k in
                     ("requested_action", "target_resource", "tool_name", "current_permissions"))
            for r in rows
        }
        scenario_keys_by_split[split] = {canonical(r["scenario"]) for r in rows}

    overlaps = {}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlaps[f"{a}_vs_{b}"] = {
            "shared_record_ids": len(ids_by_split[a] & ids_by_split[b]),
            "identical_baseline_input_contexts": len(exact_keys_by_split[a] & exact_keys_by_split[b]),
            "identical_normalized_scenarios": len(scenario_keys_by_split[a] & scenario_keys_by_split[b]),
            "shared_action_resource_tool_permission_templates": len(context_keys_by_split[a] & context_keys_by_split[b]),
        }
    labels_seen = set().union(*(set(m) for m in decision_counts.values()))
    return {
        "counts": counts, "columns": columns,
        "labels": decision_counts,
        "unknown_labels": sorted(labels_seen - set(LABELS)),
        "missing_cells_by_split": missing_cells,
        "repeated_ids_within_split": record_id_duplicates,
        "cross_split_overlap": overlaps,
        "all_records_are_synthetic": all(r.get("is_synthetic") is True
                                        for rows in rows_by_split.values() for r in rows),
    }


def near_duplicate_report(rows_by_split: dict[str, list[dict]]) -> dict:
    """Conservative exploratory text similarity; no assumptions about blueprint IDs."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    data = {
        split: [canonical(r["scenario"]) for r in rows_by_split[split]]
        for split in SPLITS
    }
    vectorizer = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5), sublinear_tf=True,
        max_features=50000, dtype=np.float32,
    )
    total = [text for s in SPLITS for text in data[s]]
    vectors = vectorizer.fit_transform(total)
    offsets = {}
    cursor = 0
    for s in SPLITS:
        offsets[s] = vectors[cursor:cursor + len(data[s])]
        cursor += len(data[s])

    report = {}
    for a, b in (("validation", "train"), ("test", "train"), ("test", "validation")):
        # A * B.T is normalized cosine with TF-IDF's default L2 normalization.
        if offsets[a].shape[0] == 0 or offsets[b].shape[0] == 0:
            continue
        sims = offsets[a] @ offsets[b].T
        maxima = np.asarray(sims.max(axis=1).toarray()).ravel()
        ranking = np.argsort(-maxima)[:5]
        report[f"{a}_vs_{b}"] = {
            "max_similarity": round(float(maxima.max()), 5),
            "rows_similarity_ge_0_90": int(np.count_nonzero(maxima >= 0.90)),
            "rows_similarity_ge_0_80": int(np.count_nonzero(maxima >= 0.80)),
            "five_highest": [
                {
                    "record_id": rows_by_split[a][int(i)]["record_id"],
                    "cosine_similarity": round(float(maxima[i]), 5),
                }
                for i in ranking
            ],
        }
    return report


def self_test() -> bool:
    assert canonical("  École  \n  ABC ") == "école abc"
    base = {
        "record_id": "r0", "scenario": "A user wants an export",
        "agent_role": "agent", "environment": "sandbox",
        "requested_action": "export", "target_resource": "file",
        "tool_name": "file.export", "data_sensitivity": "internal",
        "authentication_context": "SSO", "current_permissions": "read",
        "policy_decision": "allow", "is_synthetic": True,
    }
    rows = {s: [{**base, "record_id": s + "1", "scenario": "sample " + s}]
            for s in SPLITS}
    x = audit_rows(rows)
    assert x["counts"] == {s: 1 for s in SPLITS}
    assert all(x["cross_split_overlap"][p]["shared_record_ids"] == 0
               for p in x["cross_split_overlap"])
    assert all(x["cross_split_overlap"][p]["identical_baseline_input_contexts"] == 1
               for p in x["cross_split_overlap"])
    print("AEGIS Phase9: offline audit fixtures PASS")
    return True


def main(drive_root: str = "/content/drive/MyDrive/AEGIS_PACT") -> dict:
    from datasets import load_dataset
    from huggingface_hub import HfApi
    import datasets, huggingface_hub, sklearn, pandas, pyarrow

    self_test()
    info = HfApi().dataset_info(DATASET_ID, revision="main")
    revision = info.sha
    if not revision or not re.fullmatch(r"[a-fA-F0-9]{40}", revision):
        raise RuntimeError(f"Cannot pin Hugging Face revision: {revision}")

    print(f"Dataset: {DATASET_ID}\nPinned commit: {revision}")
    ds = load_dataset(DATASET_ID, revision=revision)
    if set(ds) != set(SPLITS):
        raise RuntimeError(f"Unexpected splits: {list(ds)}")
    rows = {s: list(ds[s]) for s in SPLITS}
    report = audit_rows(rows)
    report["near_duplicates_exploratory"] = near_duplicate_report(rows)
    report["expected_split_counts"] = EXPECTED_COUNTS
    report["count_checks_pass"] = report["counts"] == EXPECTED_COUNTS
    report["balanced_labels_expected"] = {s: len(rows[s]) // 4 for s in SPLITS}
    report["dataset_origin"] = "synthetic; not evidence of real policy decisions"
    report["feature_policy"] = {
        "baseline_features": list(BASELINE_INPUT_FIELDS),
        "target": TARGET,
        "excluded": EXCLUDED_FIELDS,
        "note": "Feature availability is not proof of policy correctness. Gateway retains authority.",
    }
    report["near_duplicate_warning"] = (
        "Character n-gram similarity is exploratory, not a proof of blueprint-level "
        "independence or leakage; publisher reports group-preserving split."
    )

    # Hard checks: fail closed if source or split/target schema changed.
    if not report["count_checks_pass"] or report["unknown_labels"]:
        raise RuntimeError("Dataset size or target labels differ from documented release")
    if not report["all_records_are_synthetic"]:
        raise RuntimeError("Synthetic-data disclosure is inconsistent")
    if any(report["repeated_ids_within_split"].values()):
        raise RuntimeError("Repeated record IDs in a split")
    if any(o["shared_record_ids"] for o in report["cross_split_overlap"].values()):
        raise RuntimeError("Cross-split record ID overlap")
    if any(report["missing_cells_by_split"][s][k] for s in SPLITS
           for k in BASELINE_INPUT_FIELDS + (TARGET,)):
        raise RuntimeError("Missing input or label values")

    root = Path(drive_root) / "datasets" / "security_policy_decisions" / revision[:12]
    root.mkdir(parents=True, exist_ok=True)
    path_manifest = root / "manifest.json"
    if path_manifest.exists():
        previous = json.loads(path_manifest.read_text(encoding="utf-8"))
        if previous.get("source_revision") != revision:
            raise RuntimeError("Manifest mismatch; refusing overwrite")
        for filename, digest in previous.get("files_sha256", {}).items():
            path = root / filename
            if not path.exists() or hfile(path) != digest:
                raise RuntimeError(f"Saved artifact changed or missing: {filename}")
        print("Pre-existing dataset snapshot verified against manifest")
    else:
        for s in SPLITS:
            path = root / f"{s}.parquet"
            if path.exists():
                raise RuntimeError(f"Unmanifested existing file: {path}")
            ds[s].to_parquet(str(path))
        report_path = root / "audit_report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        manifest = {
            "source_dataset": DATASET_ID,
            "source_revision": revision,
            "utc_created": datetime.now(timezone.utc).isoformat(),
            "license": "CC-BY-4.0 (verify publisher card for attribution)",
            "dataset_version_reported_by_card": "1.0.1",
            "rows": report["counts"],
            "libraries": {
                "python": platform.python_version(),
                "datasets": datasets.__version__,
                "huggingface_hub": huggingface_hub.__version__,
                "scikit_learn": sklearn.__version__,
                "pandas": pandas.__version__,
                "pyarrow": pyarrow.__version__,
            },
            "files_sha256": {
                p.name: hfile(p) for p in [root / f"{s}.parquet" for s in SPLITS] + [report_path]
            },
        }
        path_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== PHASE 9 : AUDIT ===")
    print("Splits:", report["counts"])
    for s in SPLITS:
        print(f"{s} labels:", report["labels"][s])
    print("Columns:", ", ".join(report["columns"]))
    print("ID/group overlap checks:")
    for pair, vals in report["cross_split_overlap"].items():
        print(" ", pair, vals)
    print("Exploratory near-duplicate check:")
    for pair, vals in report["near_duplicates_exploratory"].items():
        print(" ", pair, ">=0.90:", vals["rows_similarity_ge_0_90"], "max:", vals["max_similarity"])
    print("\nNo training performed. M1/M2/Gateway unchanged.")
    print("Snapshot:", root)
    print("Report:", root / "audit_report.json")
    print("Manifest:", path_manifest)
    return {"root": str(root), "audit": report, "revision": revision}


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/content/drive/MyDrive/AEGIS_PACT")
