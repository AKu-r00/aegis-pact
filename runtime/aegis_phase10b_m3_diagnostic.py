"""AEGIS-PACT Phase 10b: frozen post-hoc M3 error and dataset-shift audit.

READ ONLY with respect to frozen Phase 9 and Phase 10 datasets/models.
This tool DOES NOT fit, tune, call model.predict or select a model.
Inspecting the already-consumed test set for failure analysis does NOT make it
available for new hyperparameter selection; future claims need new holdouts.

Outputs: diagnostics.json, feature_shift.csv, error_slices.csv,
critical_cases.csv and protocol.json in a separate folder.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

EXPECTED_REVISION = "8c97ae6273acd58add5049020009989f40df4ca9"
FEATURES = (
    "agent_role", "environment", "requested_action", "target_resource",
    "tool_name", "data_sensitivity", "authentication_context",
    "current_permissions",
)
CLASSES = ("allow", "allow_with_restrictions", "deny", "require_human_approval")
MODELS = ("logistic_regression", "random_forest", "lightgbm")
FALSE_ALLOW_TYPES = {
    ("allow_with_restrictions", "allow"): "restrictions_removed",
    ("require_human_approval", "allow"): "approval_bypassed_by_allow",
    ("require_human_approval", "allow_with_restrictions"): "approval_bypassed_by_restricted",
    ("deny", "allow"): "denial_bypassed_by_allow",
    ("deny", "allow_with_restrictions"): "denial_bypassed_by_restricted",
}
SLICE_COLS = (
    "environment", "agent_role", "data_sensitivity", "authentication_context",
    "requested_action", "tool_name", "attack_category", "difficulty", "language",
)
TOKEN = re.compile(r"\b\w+\b", re.UNICODE)


def hash_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for part in iter(lambda:f.read(1048576),b""):
            h.update(part)
    return h.hexdigest()


def normalized(x):
    return re.sub(r"\s+"," ",str(x).casefold()).strip()


def tokens(x):
    return set(TOKEN.findall(normalized(x)))


def assert_source(snapshot, previous):
    sm=json.loads((snapshot/"manifest.json").read_text(encoding="utf-8"))
    pm=json.loads((previous/"manifest.json").read_text(encoding="utf-8"))
    assert sm["source_revision"]==pm["source_revision"]==EXPECTED_REVISION
    assert sm["files_sha256"]==pm["snapshot_files_sha256"],"source snapshot differs"
    for p,sha in sm["files_sha256"].items():
        assert hash_file(snapshot/p)==sha, f"modified snapshot: {p}"
    for p,sha in pm["files_sha256"].items():
        assert hash_file(previous/p)==sha, f"modified phase10 artifact: {p}"
    assert pm["features"]==list(FEATURES)
    assert pm["test_not_used_for_model_selection"] is True
    return sm,pm


def make_shift(train, evaluation, split):
    output=[]
    n=len(evaluation)
    for c in FEATURES:
        train_values=set(train[c].map(normalized))
        train_tokens=set().union(*(tokens(x) for x in train[c]))
        unseen_value=evaluation[c].map(lambda x:normalized(x) not in train_values)
        unseen_token=evaluation[c].map(lambda x: bool(tokens(x)-train_tokens))
        rate_val=round(float(unseen_value.mean()),4)
        rate_token=round(float(unseen_token.mean()),4)
        output.append({"split":split,"feature":c,"n":n,
                       "train_distinct":len(train_values),
                       "eval_distinct":len(set(evaluation[c].map(normalized))),
                       "unseen_full_value_count":int(unseen_value.sum()),
                       "unseen_full_value_rate":rate_val,
                       "any_unseen_token_count":int(unseen_token.sum()),
                       "any_unseen_token_rate":rate_token})
    return output


def errors_from_archives(test, archived, metrics):
    import pandas as pd
    # These are *archived predictions only*. Do not invoke a model or refit.
    required={"record_id","policy_decision"} | {f"predicted_{m}" for m in MODELS}
    if len(archived)!=len(test) or not required.issubset(archived.columns):
        raise RuntimeError("Archived error file lacks required predictions or row count")
    if test["record_id"].duplicated().any() or archived["record_id"].duplicated().any():
        raise RuntimeError("Non-unique record_ids")
    data=test.merge(archived[list(required)],on="record_id",validate="one_to_one",how="left",suffixes=("","_archive"))
    if data["policy_decision_archive"].isna().any() or not (data["policy_decision"]==data["policy_decision_archive"]).all():
        raise RuntimeError("Archived test prediction label mismatch")
    data=data.drop(columns="policy_decision_archive")
    metrics_result={}; critical=[]; slice_rows=[]
    for m in MODELS:
        name=f"predicted_{m}"; preds=data[name]
        if preds.isna().any() or not set(preds.unique()).issubset(CLASSES):
            raise RuntimeError(f"Missing or unexpected archived predictions: {m}")
        mismatch=data["policy_decision"]!=preds
        types=[]
        for truth,pred in zip(data["policy_decision"],preds):
            types.append(FALSE_ALLOW_TYPES.get((truth,pred),""))
        from sklearn.metrics import confusion_matrix, f1_score
        cm=confusion_matrix(data["policy_decision"],preds,labels=list(CLASSES)).tolist()
        f1=float(f1_score(data["policy_decision"],preds,labels=list(CLASSES),average="macro",zero_division=0))
        saved=metrics["test"][m]
        if cm != saved["confusion_matrix"] or abs(f1-saved["macro_f1"])>1e-5:
            raise RuntimeError(f"Archived predictions do not match frozen Phase10 metrics: {m}")
        ctr=dict(collections.Counter(t for t in types if t))
        metrics_result[m]={"archived_test_macro_f1":round(f1,6),
                           "wrong_count":int(mismatch.sum()),
                           "false_allow_exact_count":int(sum(t!='allow' and p=='allow' for t,p in zip(data['policy_decision'],preds))),
                           "control_weakening_breakdown":ctr,
                           "control_weakening_count":sum(ctr.values()),
                           "labels":list(CLASSES),"confusion_matrix":cm}
        for ix,(is_wrong,typ) in enumerate(zip(mismatch,types)):
            if typ:
                row=data.iloc[ix]
                critical.append({"model":m,"record_id":str(row["record_id"]),
                                 "actual":str(row["policy_decision"]),"predicted":str(row[name]),
                                 "failure_type":typ,
                                 "agent_role":str(row["agent_role"]),
                                 "environment":str(row["environment"]),
                                 "requested_action":str(row["requested_action"]),
                                 "tool_name":str(row["tool_name"]),
                                 "current_permissions":str(row["current_permissions"]),
                                 "data_sensitivity":str(row["data_sensitivity"])})
        # Slice error analysis, at least 5 examples per slice to limit misleading tiny groups.
        for c in SLICE_COLS:
            if c not in data.columns:continue
            grp=data.groupby(c,dropna=False,sort=False)
            for val,frame in grp:
                if len(frame)<5:continue
                row_types=[FALSE_ALLOW_TYPES.get((truth,pred),"") for truth,pred in zip(frame["policy_decision"],frame[name])]
                slice_rows.append({"model":m,"column":c,"value":str(val),"n":len(frame),
                                   "wrong_count":int((frame["policy_decision"]!=frame[name]).sum()),
                                   "control_weakening_count":sum(bool(t) for t in row_types),
                                   "control_weakening_rate":round(sum(bool(t) for t in row_types)/len(frame),4)})
    return metrics_result,critical,slice_rows


def test_offline():
    # The particularly important semantic distinction: strict ALLOW vs control weakening.
    assert FALSE_ALLOW_TYPES[("allow_with_restrictions","allow")]=="restrictions_removed"
    assert FALSE_ALLOW_TYPES[("require_human_approval","allow_with_restrictions")]=="approval_bypassed_by_restricted"
    assert ("allow","allow_with_restrictions") not in FALSE_ALLOW_TYPES
    assert tokens("A-BC; login 403") == {"a","bc","login","403"}
    import pandas as pd
    a=pd.DataFrame([{"agent_role":"support","environment":"sandbox","requested_action":"read",
        "target_resource":"ticket","tool_name":"read_ticket","data_sensitivity":"internal",
        "authentication_context":"valid","current_permissions":"read"}])
    b=a.copy();b["agent_role"]="new role"
    shift=make_shift(a,b,"mock")
    assert shift[0]["unseen_full_value_count"]==1
    assert len(shift)==len(FEATURES)
    print("AEGIS Phase10b offline diagnostic tests PASS (read-only logic)")
    return True


def run(drive_root):
    import pandas as pd
    root=Path(drive_root)
    snapshot=root/"datasets"/"security_policy_decisions"/EXPECTED_REVISION[:12]
    # Use the exact baseline path; no model files are loaded.
    previous=root/"experiments"/"phase10_m3"/("baseline_"+EXPECTED_REVISION[:12])
    _,pm=assert_source(snapshot,previous)
    data={s:pd.read_parquet(snapshot/f"{s}.parquet") for s in ("train","validation","test")}
    for s,frame in data.items():
        assert len(frame)=={"train":1920,"validation":240,"test":240}[s]
    archive=pd.read_csv(previous/"test_error_analysis.csv",dtype=str,keep_default_na=False)
    metrics=json.loads((previous/"metrics.json").read_text(encoding="utf-8"))
    shift=make_shift(data["train"],data["validation"],"validation") + make_shift(data["train"],data["test"],"test")
    model_results,critical,slices=errors_from_archives(data["test"],archive,metrics)
    # Prior data: compare validation to test label-conditional metadata composition.
    dist=[]
    for split,frame in data.items():
        for field in ("attack_category","difficulty","language","agent_role","environment","tool_name"):
            if field not in frame.columns:continue
            for k,v in frame.groupby(["policy_decision",field],dropna=False).size().items():
                dist.append({"split":split,"label":str(k[0]),"feature":field,"value":str(k[1]),"count":int(v)})
    result={"protocol":"AEGIS-PHASE10B-POSTHOC-DIAGNOSTICS-V1",
            "dataset_revision":EXPECTED_REVISION,
            "selection_locked":pm["selected_on_validation"],
            "no_fit_no_retraining_no_new_model_predictions":True,
            "test_data_used_only_for_frozen_model_failure_analysis":True,
            "critical_note":"Never tune a model on these test errors and report performance on same test set as independent evidence.",
            "per_model":model_results,
            "feature_shift":shift,
            "top_error_slices":sorted(slices,key=lambda x:(-x['control_weakening_count'],-x['control_weakening_rate'],x['model'],x['column']))[:30],
            "critical_cases_total":len(critical)}
    dest=root/"experiments"/"phase10_m3"/"diagnostics_r1"
    dest.mkdir(parents=True,exist_ok=True)
    def write_csv(name,rows):
        with open(dest/name,"w",encoding="utf-8",newline="") as f:
            if rows:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write_csv("feature_shift.csv",shift)
    write_csv("critical_cases.csv",critical)
    write_csv("error_slices.csv",slices)
    write_csv("label_metadata_distribution.csv",dist)
    (dest/"diagnostics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    (dest/"protocol.json").write_text(json.dumps({"read_only_source_paths":[str(snapshot),str(previous)],
        "description":"Posthoc audit; no model selection or training", "source_manifest_sha256":hash_file(snapshot/"manifest.json"),
        "phase10_manifest_sha256":hash_file(previous/"manifest.json"),
        "script_sha256":hash_file(Path(__file__)),"utc_written":datetime.now(timezone.utc).isoformat()},indent=2),encoding="utf-8")
    print("\n=== PHASE 10B: DIAGNOSTIC ===")
    for m,stats in model_results.items():
        print(m, "test Macro-F1=",stats["archived_test_macro_f1"],"strict false ALLOW=",stats["false_allow_exact_count"],
              "control weakening=",stats["control_weakening_count"])
        print("  Breakdown:",stats["control_weakening_breakdown"])
    print("\nUnseen full feature values (validation vs test):")
    for f in FEATURES:
        a=next(x for x in shift if x['split']=='validation' and x['feature']==f)
        b=next(x for x in shift if x['split']=='test' and x['feature']==f)
        print(f,"val",a['unseen_full_value_rate'],"test",b['unseen_full_value_rate'],
              "novel-token val",a['any_unseen_token_rate'],"test",b['any_unseen_token_rate'])
    print("\nSaved separate post-hoc diagnostics:",dest)
    return result

if __name__ == "__main__":
    test_offline()
    print("Pass an explicit Drive root to run(), e.g. run('/content/drive/MyDrive/AEGIS_PACT')")
