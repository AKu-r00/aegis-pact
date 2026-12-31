
import hashlib
import json
import joblib
import pandas as pd
import sklearn

from pathlib import Path

class M3MultiTicketAdvisor:

    def __init__(self, root):

        root = Path(root) / "models"

        self.manifest = json.loads(
            (root / "aegis_m3_multiticket_manifest.json").read_text()
        )

        checkpoint = root / "aegis_m3_multiticket_candidate.joblib"

        assert sklearn.__version__ == self.manifest["sklearn_version"]

        assert hashlib.sha256(
            checkpoint.read_bytes()
        ).hexdigest() == self.manifest["model_sha256"]

        artifact = joblib.load(checkpoint)

        self.model = artifact["model"]
        self.features = artifact["features"]

    def assess(self, context, approval_context="unknown"):

        def abstain(reason):
            return {
                "status": "OUT_OF_DOMAIN",
                "prediction": None,
                "reason": reason,
                "advisory_only": True
            }

        if set(context) != set(self.features):
            return abstain("unknown_feature_schema")

        if context["agent_role"] not in self.manifest["roles"]:
            return abstain("unknown_role")

        if context["tool_name"] not in self.manifest["tools"]:
            return abstain("unknown_tool")

        if context["scope_size"] not in self.manifest["scope_sizes"]:
            return abstain("unknown_scope_size")

        if context["allowed_tool_count"] not in self.manifest["tool_counts"]:
            return abstain("unknown_tool_count")

        for name in ["tool_granted", "resource_scoped"]:
            if context[name] not in (0, 1):
                return abstain("invalid_context")

        if context["tool_name"] == "update_ticket_status":
            if approval_context != "not_present":
                return abstain("unsupported_approval_context")

        frame = pd.DataFrame([context])[self.features]

        prediction = str(self.model.predict(frame)[0])

        return {
            "status": "IN_DOMAIN",
            "prediction": prediction,
            "advisory_only": True
        }
