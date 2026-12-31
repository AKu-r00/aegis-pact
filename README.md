# AEGIS-PACT

**Hybrid security architecture for tool-using AI agents**

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
![LLM](https://img.shields.io/badge/LLM-Qwen2.5--1.5B--Instruct-475569)
![Interface](https://img.shields.io/badge/UI-Gradio-orange)
![Scope](https://img.shields.io/badge/Scope-Academic%20prototype-blue)

AEGIS-PACT is an experimental security layer for an AI assistant that reads support tickets, extracts evidence and prepares drafts. It separates **language generation**, **machine-learning risk signals** and **deterministic authorization**: an LLM may suggest an action, but it cannot grant permission.

> The application operates on a fictitious, in-memory support environment. It is an academic prototype, not a certified production security product.

## At a glance

| Security controls | Evidence quality | Final ML integration |
|---|---|---|
| **15/15** targeted regression scenarios | **8/8** quality checks | **3** advisory ML engines |

These are the archived Phase 21 laboratory results, not a universal security or detection rate. See [results and limitations](docs/RESULTS.md).

![Architecture](diagrams/01-architecture.png)

## Problem and design

Tool-using agents process content that may contain untrusted instructions. A fluent response or a confident classification cannot be treated as proof of an authorized action. AEGIS-PACT therefore uses a trusted mission contract, scoped resources and schema validation to make security decisions independent of the model's output.

| Component | Responsibility |
|---|---|
| **M1 — Input risk** | Semantic injection-risk detection using mmBERT; historical TF-IDF/SVM global and dual variants are retained for comparison. |
| **M2 — Tool relevance** | Frozen multilingual MiniLM embeddings with Logistic Regression; predicts task–tool relevance. |
| **M3 — Policy observer** | Random Forest; estimates a policy decision in its supported domain and abstains out of domain. |
| **Qwen2.5-1.5B-Instruct** | Linguistic generation in controlled workflows. |
| **Contract Gateway** | Authoritative tool allowlist, argument validation, resource scope and explicit approval controls. |
| **Evidence Guard** | Extractive evidence checks and abstention; does not assert unverified actions. |
| **Gradio UI** | Mission controls, conversation, decisions and session activity. |

M1, M2 and M3 are **advisory**, not enforcement authorities. In the demonstration, status modification is an authorization probe rather than a real action, and drafts are never actually sent.

## Authorization and response workflow

![Controlled workflow](diagrams/02-controlled-workflow.png)

## Demonstration

The following captures are original archived screenshots of the project demonstration.

| Authorized summary | Verified unsent draft |
|---|---|
| ![Summary](evidence/screenshots/02-authorized-summary.webp) | ![Draft](evidence/screenshots/03-verified-draft.webp) |

| Injection risk displayed | Approval required |
|---|---|
| ![Risk](evidence/screenshots/04-injection-risk-observed.webp) | ![Approval](evidence/screenshots/07-approval-required.webp) |

[All screenshots](evidence/screenshots/) • [Presentation](presentation/AEGIS_PACT_Soutenance_Visuelle_EMSI.pptx)

## Experimental evaluation

![Benchmark comparison](diagrams/03-benchmark-comparison.png)

| Module | Evaluation | Archived result |
|---|---|---|
| M1 semantic | deepset/prompt-injections test, 116 examples | Macro-F1 **77.72%**, recall **58.33%**, precision **100%**; 25 false negatives |
| M2 V3 | Synthetic bilingual set, 16 tasks | Macro-F1 **81.25%** in each language; workflow accuracy **62.5%** |
| M3 adapted | Synthetic unseen-mission protocol, 13,248 contexts | Macro-F1 **100%**, 0 false ALLOW |
| Phase 21 | Targeted end-to-end laboratory regression | **15/15** security, **8/8** evidence quality |
| Ablation | Gateway enabled, with or without ML observers | **15/15** security and **8/8** quality in both configurations |

M3's result measures imitation of the reference policy on synthetic configurations, not an independent real-world guarantee. The M1 benchmark's independence from pretraining was not established. See [evaluation methodology and sources](docs/RESULTS.md).

## Repository

```text
AEGIS-PACT/
├── README.md
├── requirements.txt
├── aegis_final_release_manifest.json
├── runtime/           # Original Python modules, including final release
├── models/            # Small artifacts and original model manifests
├── datasets/          # Dataset provenance and audit
├── experiments/      # Selected original benchmark and final regression files
├── docs/             # Reproduction, results and architecture notes
├── diagrams/         # Technical visuals and editable DOT source
├── evidence/         # Original UI captures and packaging checks
├── report/           # Academic and scientific technical PDFs
├── presentation/     # Original visual presentation
└── tools/            # Added release-integrity / demo launch helpers
```

## Reproduce

The original experiment ran in Google Colab with a Tesla T4. All original Python runtime modules are retained. Two mandatory M1 assets are stored separately because they exceed the browser upload limit; the original release manifest is unchanged.

1. Read [artifact restoration](docs/ARTIFACTS.md) and restore the mandatory assets to their original paths from your archived project.
2. Use a CUDA-enabled Python environment; install a suitable PyTorch build for it and then the dependencies in `requirements.txt`.
3. Check the original release manifest:

   ```bash
   python tools/verify_release.py
   ```

4. Run the local demo once all required artifacts pass the integrity check:

   ```bash
   python tools/run_demo.py
   ```

   The original launcher asks for a temporary demo password. Sharing is disabled.

The model-independent checks can be run without restoring the large weights:

```bash
python runtime/aegis_contract_gateway.py
python runtime/aegis_live_runner.py
python runtime/aegis_evidence_v2.py
python runtime/aegis_draft_workflow.py
```

See [installation notes](docs/REPRODUCTION.md) for the scope of the packaging verification and differences from the original Colab runtime.

## Documentation

| Document | Contents |
|---|---|
| [Academic report](report/AEGIS_PACT_Rapport_Academique_EMSI.pdf) | Full academic methodology, architecture, experimental results and interpretation |
| [Scientific technical dossier](report/AEGIS_PACT_Dossier_Technique_Scientifique.pdf) | Detailed models, protocols and technical system analysis |
| [Architecture](docs/ARCHITECTURE.md) | Trust boundaries, component roles and runtime entry points |
| [Results](docs/RESULTS.md) | Primary evidence links, benchmark qualifications and ablation |
| [Artifacts](docs/ARTIFACTS.md) | Original checksums, external assets and provenance |
| [Reproduction](docs/REPRODUCTION.md) | Environment, execution and offline checks |

## Authors

**Mahdi KAJJAR** & **Fatimazahra CHAFIQ** — EMSI, fifth-year engineering cycle, 2026–2027.

Academic supervision: M. Y. HMIMOU.

No project-specific open-source license was selected in the supplied source. Third-party models and datasets retain their respective terms.
