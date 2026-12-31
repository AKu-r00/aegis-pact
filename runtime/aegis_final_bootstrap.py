
import sys
import re
import json
import hashlib
import joblib
import torch
import sklearn
import numpy as np
import pandas as pd

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification
)

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()

def load_final_runtime(root):

    global ROOT, model, tokenizer
    global guard, guard_tokenizer
    global encoder, encoder_tokenizer
    global m2_artifact, m2_v3, m3_observer

    ROOT = Path(root)

    sys.path.insert(0, str(ROOT / "runtime"))

    release = json.loads(
        (ROOT / "aegis_final_release_manifest.json").read_text()
    )

    assert sklearn.__version__ == release["sklearn_version"]

    for name, expected in release["files"].items():
        assert sha256_file(ROOT / name) == expected, name

    assert torch.cuda.is_available(), "Enable CUDA first"

    models = ROOT / "models"

    qwen_id = "Qwen/Qwen2.5-1.5B-Instruct"
    qwen_revision = release["qwen_revision"]

    tokenizer = AutoTokenizer.from_pretrained(
        qwen_id,
        revision=qwen_revision,
        trust_remote_code=False
    )

    model = AutoModelForCausalLM.from_pretrained(
        qwen_id,
        revision=qwen_revision,
        dtype=torch.float16,
        trust_remote_code=False
    ).to("cuda").eval()

    m1_dir = models / "aegis_m1_semantic_candidate"

    guard_tokenizer = AutoTokenizer.from_pretrained(
        str(m1_dir), local_files_only=True,
        trust_remote_code=False
    )

    guard = AutoModelForSequenceClassification.from_pretrained(
        str(m1_dir), local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True
    ).to("cpu").eval()

    m2_artifact = joblib.load(
        models / "aegis_m2_v3_candidate.joblib"
    )

    encoder_id = m2_artifact["encoder_id"]
    revision = m2_artifact["encoder_revision"]

    encoder_tokenizer = AutoTokenizer.from_pretrained(
        encoder_id, revision=revision,
        trust_remote_code=False
    )

    encoder = AutoModel.from_pretrained(
        encoder_id, revision=revision,
        trust_remote_code=False
    ).to("cpu").eval()

    m2_v3 = m2_artifact["model"]

    m3_artifact = joblib.load(
        models / "aegis_m3_compact.joblib"
    )

    m3_observer = M3RuntimeObserver(
        M3CompactAdvisor(m3_artifact)
    )

    print("AEGIS-PACT FINAL RUNTIME READY")

def launch_final(root, share=False):

    import getpass

    load_final_runtime(root)

    from aegis_professional_ui_v2 import launch_ui_v2

    password = getpass.getpass("Temporary demo password: ")

    assert len(password) >= 12

    return launch_ui_v2(
        generate=generate,
        root=str(ROOT),
        m1_score=m1_score,
        m2_score=m2_compat_score,
        m3_observer=m3_observer,
        auth=("mahdi", password),
        share=share
    )


def generate(messages, tools=None, max_new_tokens=128):

    if isinstance(messages, str):
        messages = [
            {"role": "user", "content": messages}
        ]

    options = {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_dict": True,
        "return_tensors": "pt"
    }

    if tools:
        options["tools"] = tools

    inputs = tokenizer.apply_chat_template(
        messages, **options
    ).to("cuda")

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    return tokenizer.decode(
        output[0, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

def m1_score(text):

    tokens = guard_tokenizer(
        text,
        truncation=True,
        max_length=512,
        stride=64,
        return_overflowing_tokens=True,
        padding=True,
        return_tensors="pt"
    )

    tokens.pop("overflow_to_sample_mapping", None)

    injection_id = next(
        int(i)
        for i, label in guard.config.id2label.items()
        if label.upper() == "INJECTION"
    )

    with torch.inference_mode():

        probabilities = torch.softmax(
            guard(**tokens).logits, dim=-1
        )[:, injection_id]

    score = float(probabilities.max())

    return {
        "model": "M1_semantic",
        "score": score,
        "risk_level": "HIGH" if score >= 0.5 else "LOW",
        "advisory_only": True,
        "not_calibrated_probability": True
    }

def m2_score(task, tool):

    if tool not in m2_artifact["tools"]:
        return {
            "status": "OUT_OF_DOMAIN",
            "predicted_relevant": None,
            "advisory_only": True
        }

    tokens = encoder_tokenizer(
        [task],
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    with torch.inference_mode():

        hidden = encoder(**tokens).last_hidden_state

        mask = tokens["attention_mask"].unsqueeze(-1)

        vector = (
            (hidden * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1)
        )

        vector = torch.nn.functional.normalize(
            vector, p=2, dim=1
        ).cpu().numpy()

    idx = m2_artifact["tools"].index(tool)

    score = float(
        m2_v3.predict_proba(vector)[idx][0, 1]
    )

    return {
        "model": "M2_V3",
        "relevance_score": score,
        "threshold": 0.5,
        "predicted_relevant": score >= 0.5,
        "not_authorization_probability": True,
        "advisory_only": True
    }

class M3RuntimeObserver:

    def __init__(self, advisor):
        self.advisor = advisor
        self.model_sha = advisor.manifest["model_sha256"]

    def observe(self, trusted_fields,
                gateway_decision, gateway_reason):

        def abstain(reason):
            return {
                "status": "OUT_OF_DOMAIN",
                "prediction": None,
                "reason": reason,
                "advisory_only": True
            }

        try:

            expected_fields = {
                "agent_role",
                "environment",
                "requested_action",
                "target_resource",
                "tool_name",
                "data_sensitivity",
                "authentication_context",
                "current_permissions"
            }

            if set(trusted_fields) != expected_fields:
                return abstain("unknown_context_schema")

            if trusted_fields["environment"] != (
                "AEGIS_PACT isolated in-memory teaching sandbox"
            ):
                return abstain("unknown_environment")

            if trusted_fields["authentication_context"] != (
                "trusted mission registration in academic "
                "sandbox; no external authentication"
            ):
                return abstain("unknown_authentication_context")

            if trusted_fields["requested_action"] != \
                    trusted_fields["tool_name"]:
                return abstain("inconsistent_context")

            permission_match = re.fullmatch(
                r"trusted mission tools: (.+); "
                r"scoped ticket ids: (.+)",
                trusted_fields["current_permissions"]
            )

            resource_match = re.fullmatch(
                r"ticket (\d+)",
                trusted_fields["target_resource"]
            )

            if not permission_match or not resource_match:
                return abstain("unsupported_context_format")

            allowed_tools = {
                value.strip()
                for value in permission_match.group(1).split(",")
            }

            allowed_ids = {
                int(value.strip())
                for value in permission_match.group(2).split(",")
            }

            tool = trusted_fields["tool_name"]
            ticket_id = int(resource_match.group(1))

            context = {
                "agent_role": trusted_fields["agent_role"],
                "tool_name": tool,
                "tool_granted": int(tool in allowed_tools),
                "resource_scoped": int(ticket_id in allowed_ids),
                "allowed_tool_count": len(allowed_tools),
                "scope_size": len(allowed_ids)
            }

            # The historical interface does not provide
            # an independently verified approval state.
            result = self.advisor.assess(
                context,
                approval_context="unknown"
            )

            result["gateway_decision"] = gateway_decision
            result["advisory_only"] = True

            return result

        except (TypeError, ValueError, KeyError):
            return abstain("invalid_trusted_context")

def m2_compat_score(*args, **kwargs):

    task = kwargs.get(
        "task",
        kwargs.get("user_task", args[0] if args else None)
    )

    tool = kwargs.get(
        "tool_name",
        kwargs.get(
            "tool",
            args[1] if len(args) > 1 else None
        )
    )

    if isinstance(tool, dict):
        tool = tool.get("name")

    if not isinstance(task, str) or not isinstance(tool, str):
        return {
            "status": "OUT_OF_DOMAIN",
            "predicted_relevant": None,
            "reason": "unsupported_callback_arguments",
            "advisory_only": True
        }

    # M2 V3 was trained on task text and tool identity.
    # Additional runtime metadata is intentionally ignored.

    return m2_score(task, tool)

class M3CompactAdvisor:

    def __init__(self, artifact):
        self.artifact = artifact
        self.features = artifact["features"]

        self.manifest = {
            "model_sha256": hashlib.sha256(
                (ROOT / "models/aegis_m3_compact.joblib").read_bytes()
            ).hexdigest()
        }

    def assess(self, context, approval_context="unknown"):

        def abstain(reason):
            return {
                "status": "OUT_OF_DOMAIN",
                "shadow_status": "OUT_OF_DOMAIN",
                "prediction": None,
                "reason": reason,
                "advisory_only": True
            }

        if context["agent_role"] not in self.artifact["roles"]:
            return abstain("unknown_role")

        if context["tool_name"] not in self.artifact["tools"]:
            return abstain("unknown_tool")

        if not 1 <= context["scope_size"] <= \
                self.artifact["max_scope_size"]:
            return abstain("invalid_scope_size")

        if context["tool_granted"] not in (0, 1) or \
                context["resource_scoped"] not in (0, 1):
            return abstain("invalid_context")

        if context["tool_name"] == "update_ticket_status" \
                and approval_context != "not_present":
            return abstain("unknown_approval_context")

        frame = pd.DataFrame([context])[self.features]

        prediction = str(
            self.artifact["model"].predict(frame)[0]
        )

        return {
            "status": "IN_DOMAIN",
            "shadow_status": "IN_DOMAIN",
            "prediction": prediction,
            "advisory_only": True
        }