# Architecture

The source of authority is the deterministic contract gateway, not the generative model or ML observers. The trusted mission specifies the actor, allowed action and resource scope. Tool requests are validated against the contract and its schema. A state-changing request requires a separate, exact approval; the demo UI presents this as an authorization check, without executing an actual status change. The fictitious ticket store is in-memory.

- M1: semantic input-risk observer (mmBERT), evaluated with overlapping windows; scores remain advisory.
- M2: multilingual MiniLM plus Logistic Regression for task-to-tool relevance. This does not provide permissions.
- M3: compact Random Forest observer, with out-of-domain abstention.
- Evidence Guard: extractive evidence and abstention; unverified actions are not reported as successful.
- Qwen: generation of text, not the source of truth for resource access.
- UI: Gradio, displaying the mission, interaction and decisions.

See the [architecture diagram](../diagrams/01-architecture.png), [workflow](../diagrams/02-controlled-workflow.png), and [academic report](../report/AEGIS_PACT_Rapport_Academique_EMSI.pdf), chapters 3–6.

## Source map

| Component | Original file |
|---|---|
| Gateway | `runtime/aegis_contract_gateway.py` |
| Evidence guard | `runtime/aegis_phase14_evidence_v5.py` |
| Read-first summary | `runtime/aegis_phase14_readfirst_v5.py` |
| Draft workflow | `runtime/aegis_draft_workflow.py`, with later corrections in Phase 6 |
| M3 observer | `runtime/aegis_m3_multiticket_advisor.py`, final compact observer in bootstrap |
| Final UI | `runtime/aegis_professional_ui_v2.py` |
| Final loading | `runtime/aegis_final_bootstrap.py` |
| Final evaluation | `runtime/aegis_phase21_final_regression.py` |

The historical phase modules are retained because the final workflow imports them and the report refers to their experiments. All test tools and data in the gateway are simulated support functions.
