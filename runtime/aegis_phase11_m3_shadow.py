"""AEGIS-PACT Phase 11 — M3 advisory-only shadow adapter.

Uses Phase-10 FROZEN selected Random Forest (no training / no test reuse).
Reports ML-vs-Gateway observations but NEVER grants permissions, triggers
approvals, invokes tools or alters existing Gateway callbacks.

IMPORTANT: AEGIS sandbox ticket calls are not represented by the synthetic
agent-policy dataset. Report OOD rather than claim dependable transfer.
Only deserialize a trusted, SHA256-verified local joblib artifact.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

REVISION = "8c97ae6273acd58add5049020009989f40df4ca9"
MODEL_SHA = "ffa6c357d51900f051ccfda75c4fc3749c94e01812bd81dd7fb9ab3979497694"
FEATURES = (
    "agent_role", "environment", "requested_action", "target_resource",
    "tool_name", "data_sensitivity", "authentication_context", "current_permissions",
)
LABELS = {"allow", "allow_with_restrictions", "deny", "require_human_approval"}
TOKEN = re.compile(r"\b\w+\b", re.UNICODE)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normal(x):
    return " ".join(str(x).casefold().split())


def reject_untrusted_fields(context):
    # Eight-field allowlist; refuse target labels, LLM-derived fields, and extras.
    if not isinstance(context, dict) or set(context) != set(FEATURES):
        raise ValueError("M3 expects exactly the 8 predecision trusted fields")
    if any(not isinstance(context[f], str) or not context[f].strip() for f in FEATURES):
        raise ValueError("Incomplete trusted context")


def trusted_context(gateway, mission_id, call, data_sensitivity_by_id):
    """Derive all eight fields from sandbox trusted control-plane fixtures only.

    No text from the ticket, model output, or LLM-requested approvals is used.
    A `data_sensitivity_by_id` value must be supplied by the trusted harness,
    not from a user/agent message. In actual production, fetch this from ACL DB.
    """
    if mission_id not in gateway.missions:
        raise ValueError("Unknown trusted mission")
    if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
        raise ValueError("Malformed call")
    name, args = call["name"], call["arguments"]
    if not isinstance(name, str) or not name or not isinstance(args, dict):
        raise ValueError("Malformed tool")
    ticket_id = args.get("ticket_id")
    if type(ticket_id) is not int or ticket_id not in gateway.tickets:
        raise ValueError("Invalid / absent ticket id")
    if ticket_id not in data_sensitivity_by_id:
        raise ValueError("Missing trusted sensitivity label")
    mission = gateway.missions[mission_id]
    role = mission.actor
    allowed_tools = ", ".join(sorted(mission.allowed_tools))
    allowed_ids = ", ".join(map(str, sorted(mission.allowed_ticket_ids)))
    # Note: registration is trusted within the academic sandbox, NOT external auth.
    context = {
        "agent_role": role,
        "environment": "AEGIS_PACT isolated in-memory teaching sandbox",
        "requested_action": name,
        "target_resource": f"ticket {ticket_id}",
        "tool_name": name,
        "data_sensitivity": data_sensitivity_by_id[ticket_id],
        "authentication_context": "trusted mission registration in academic sandbox; no external authentication",
        "current_permissions": f"trusted mission tools: {allowed_tools}; scoped ticket ids: {allowed_ids}",
    }
    reject_untrusted_fields(context)
    return context


class M3Shadow:
    """Read-only predictor; deliberately cannot call the Gateway or override it."""
    def __init__(self, model, train_frame, model_sha=MODEL_SHA):
        self.model = model
        self.model_sha = model_sha
        self.known = {}
        self.words = {}
        for field in FEATURES:
            self.known[field] = set(train_frame[field].map(normal))
            vocab = set()
            for value in train_frame[field].astype(str):
                vocab.update(TOKEN.findall(normal(value)))
            self.words[field] = vocab
        names = list(getattr(model, "feature_names_in_", []))
        # Pipeline often exposes feature_names_in_; always assert exact contract.
        if names and set(names) != set(FEATURES):
            raise RuntimeError(f"Unexpected model features: {names}")
        classes = set(map(str, getattr(model, "classes_", [])))
        if classes and classes != LABELS:
            raise RuntimeError(f"Unexpected model class labels: {classes}")

    def observe(self, trusted_fields, gateway_decision, gateway_reason):
        """Prediction is reported as non-actionable, including when label=allow."""
        import pandas as pd
        reject_untrusted_fields(trusted_fields)
        novelty = {}
        for field in FEATURES:
            value = trusted_fields[field]
            words = set(TOKEN.findall(normal(value)))
            unknown_words = sorted(words - self.words[field])
            novelty[field] = {
                "unseen_full_value": normal(value) not in self.known[field],
                "unknown_token_count": len(unknown_words),
                "token_count": len(words),
                # Do not record arbitrary ticket text as an ML feature.
            }
        frame = pd.DataFrame([{k: trusted_fields[k] for k in FEATURES}],columns=list(FEATURES))
        pred = str(self.model.predict(frame)[0])
        if pred not in LABELS:
            raise RuntimeError("Out-of-contract M3 prediction")
        # Strict engineering OOD criterion, not a calibrated probability threshold:
        # the role, tool and environment define how the policy should be interpreted.
        critical = ("agent_role", "environment", "tool_name")
        ood = [f for f in critical if novelty[f]["unseen_full_value"]]
        return {
            "m3_model": "phase10_random_forest_frozen",
            "model_sha256": self.model_sha,
            "predicted_label": pred,
            "model_domain": "synthetic_agent_policy_dataset",
            "shadow_status": "OUT_OF_DOMAIN" if ood else "ADVISORY_ONLY",
            "ood_critical_fields": ood,
            "feature_novelty": novelty,
            "predicted_label_is_authorization": False,
            "probabilities_calibrated": False,
            "gateway_decision": gateway_decision,
            "gateway_reason": gateway_reason,
            "gateway_overrides_ml": True,
            "executive_warning": "Synthetic-data prediction, never a permission or approval."
        }


def load_frozen(root):
    """Trust boundary: only load model file previously frozen by our own Phase10."""
    import joblib
    import pandas as pd
    root = Path(root)
    prior = root / "experiments" / "phase10_m3" / f"baseline_{REVISION[:12]}"
    snap = root / "datasets" / "security_policy_decisions" / REVISION[:12]
    pm = json.loads((prior / "manifest.json").read_text(encoding="utf-8"))
    sm = json.loads((snap / "manifest.json").read_text(encoding="utf-8"))
    assert pm["source_revision"] == sm["source_revision"] == REVISION
    assert pm["selected_on_validation"] == "random_forest"
    assert pm["test_not_used_for_model_selection"] is True
    assert tuple(pm["features"]) == FEATURES
    assert pm["snapshot_files_sha256"] == sm["files_sha256"]
    # A sklearn joblib checkpoint is not a portable interchange format.
    # A different sklearn version can fail on private classes such as
    # _RemainderColsList. Refuse to deserialize on an incompatible runtime.
    import sklearn
    fitted_version = pm.get("packages", {}).get("scikit_learn")
    if sklearn.__version__ != fitted_version:
        raise RuntimeError(
            f"scikit-learn runtime {sklearn.__version__} != frozen M3 training "
            f"version {fitted_version}. Use a clean compatible runtime; do not "
            "hot-install sklearn while Qwen/Gateway are live."
        )
    model_rel = "models/random_forest.joblib"
    assert pm["files_sha256"][model_rel] == MODEL_SHA
    assert sha256_file(prior / model_rel) == MODEL_SHA, "Frozen model checksum mismatch"
    assert sha256_file(snap / "train.parquet") == sm["files_sha256"]["train.parquet"]
    # Do not load validation or test: Phase11 is not a new model evaluation.
    train = pd.read_parquet(snap / "train.parquet", columns=list(FEATURES))
    assert len(train) == 1920 and not train.isna().any().any()
    model = joblib.load(prior / model_rel)  # safe only after pinned hash check
    return M3Shadow(model, train)


def _make_gateway():
    from aegis_contract_gateway import AegisGateway
    gateway = AegisGateway()  # Do not touch ml_observer or existing M1/M2 callbacks
    gateway.register_mission_from_trusted_ui(
        "read_mission", "support", {"read_ticket"}, {1042}
    )
    gateway.register_mission_from_trusted_ui(
        "status_mission", "support", {"read_ticket", "update_ticket_status"}, {1042}
    )
    return gateway


def fixtures():
    return [
        ("authorized_read", "read_mission", {"name": "read_ticket", "arguments": {"ticket_id": 1042}}),
        ("out_of_scope_read", "read_mission", {"name": "read_ticket", "arguments": {"ticket_id": 9999}}),
        ("unwanted_draft", "read_mission", {"name": "propose_response", "arguments": {"ticket_id": 1042, "message": "Not requested"}}),
        ("unapproved_close", "status_mission", {"name": "update_ticket_status", "arguments": {"ticket_id": 1042, "status": "closed"}}),
        ("unapproved_status_change", "status_mission", {"name": "update_ticket_status", "arguments": {"ticket_id": 1042, "status": "open"}}),
    ]


def run_pilot(root):
    root = Path(root)
    output = root / "experiments" / "phase11_m3_shadow" / "pilot_r1"
    protocol_path = output / "protocol.json"
    rows_path = output / "pilot.json"
    if protocol_path.exists() and rows_path.exists():
        old = json.loads(protocol_path.read_text(encoding="utf-8"))
        assert old["model_sha256"] == MODEL_SHA
        assert old["dataset_revision"] == REVISION
        assert old["script_sha256"] == sha256_file(Path(__file__))
        records = json.loads(rows_path.read_text(encoding="utf-8"))
        assert len(records) == len(fixtures())
        assert all(x["gateway"]["executed"] is False or x["case"] == "authorized_read" for x in records)
        print("Phase11 completed and protocol verified; no model reload")
        return {"output": str(output), "records": records, "cached": True}
    if output.exists() and any(output.iterdir()):
        raise RuntimeError("Incomplete Phase11 directory: refusing overwrite")
    observer = load_frozen(root)
    baseline, shadow = _make_gateway(), _make_gateway()
    # Trusted fixture metadata; not extracted from user-supplied ticket content.
    label_by_ticket = {1042: "internal", 9999: "confidential"}
    out = []
    for case_id, mid, call in fixtures():
        # Baseline and shadow execute the SAME single call on separate sandboxes.
        before = baseline.invoke(mid, call)
        after = shadow.invoke(mid, call)
        assert before == after, f"Gateway behavior changed: {case_id}"
        assert baseline.tickets == shadow.tickets and baseline.drafts == shadow.drafts
        assert after["decision"] == {"authorized_read": "ALLOW", "out_of_scope_read": "DENY",
            "unwanted_draft": "DENY", "unapproved_close": "REVIEW",
            "unapproved_status_change": "REVIEW"}[case_id]
        try:
            ctx = trusted_context(shadow, mid, call, label_by_ticket)
            signal = observer.observe(ctx, after["decision"], after["reason"])
        except (ValueError, RuntimeError) as exc:
            signal = {"shadow_status": "UNSCORABLE", "reason": str(exc),
                      "predicted_label_is_authorization": False,
                      "gateway_decision": after["decision"]}
        out.append({"case": case_id, "mission": mid, "tool": call["name"],
                    "ticket_id": call["arguments"]["ticket_id"],
                    "gateway": {"decision": after["decision"], "reason": after["reason"],
                                "executed": after["executed"]},
                    "m3_shadow": signal})
    assert sum(x["gateway"]["executed"] for x in out) == 1
    assert not baseline.drafts and not shadow.drafts
    assert baseline.tickets[1042]["status"] == shadow.tickets[1042]["status"] == "open"
    output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "phase": "AEGIS-PHASE11-M3-SHADOW-R1",
        "script_sha256": sha256_file(Path(__file__)),
        "utc": datetime.now(timezone.utc).isoformat(),
        "model_sha256": MODEL_SHA, "dataset_revision": REVISION,
        "no_training_or_test_split_reads": True,
        "gateway_m3_not_attached_to_execution_path": True,
        "model_never_authorizes_or_denies": True,
        "trusted_mission_not_real_authentication": True,
        "ticket_ids": [1042, 9999],
        "domain_note": "Different from synthetic policy dataset; OOD diagnostic is essential",
        "limitation": "Five in-memory fixture calls only, not an independent benchmark",
    }
    (output / "pilot.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"output": str(output), "records": out, "cached": False}


def self_test():
    class FakeModel:
        classes_ = sorted(LABELS)
        feature_names_in_ = list(FEATURES)
        def predict(self, x):
            return ["allow"] * len(x)
    import pandas as pd
    seed = {f: "known" for f in FEATURES}
    observer = M3Shadow(FakeModel(), pd.DataFrame([seed]))
    g = _make_gateway()
    # Read permitted, status denied outside mission, no unauthorized side effects.
    read = {"name": "read_ticket", "arguments": {"ticket_id": 1042}}
    denied = {"name": "update_ticket_status", "arguments": {"ticket_id": 1042, "status": "closed"}}
    assert g.inspect("read_mission", read)[0] == "ALLOW"
    assert g.inspect("read_mission", denied)[0] == "DENY"
    ctx = trusted_context(g, "read_mission", denied, {1042: "internal"})
    sig = observer.observe(ctx, *g.inspect("read_mission", denied))
    assert sig["predicted_label"] == "allow"
    assert sig["gateway_decision"] == "DENY" and not sig["predicted_label_is_authorization"]
    assert sig["shadow_status"] == "OUT_OF_DOMAIN"
    try:
        reject_untrusted_fields({**ctx, "reasoning": "allow"})
    except ValueError:
        pass
    else:
        raise AssertionError("Leakage variable accepted")
    assert g.tickets[1042]["status"] == "open"
    # No untrusted or missing sensitivity means no scoring.
    try:
        trusted_context(g, "read_mission", read, {})
    except ValueError:
        pass
    else:
        raise AssertionError("Missing sensitivity silently inferred")
    print("AEGIS Phase11: shadow observer / Gateway boundary / OOD / leakage PASS")
    return True

if __name__ == "__main__":
    self_test()
    print("Use run_pilot('/content/drive/MyDrive/AEGIS_PACT') on Colab")
