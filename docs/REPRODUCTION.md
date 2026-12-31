# Reproduction

Original environment: Google Colab / NVIDIA Tesla T4, Python, PyTorch, Transformers, pandas, NumPy, Gradio, scikit-learn **1.6.1**, joblib. CUDA is required by the original final loader. The archive preserves the original Colab paths in older phase files; the added root-relative demo helper is the recommended starting point for the final release.

1. Use a suitable CUDA-enabled environment. Install PyTorch for that CUDA platform using the official distribution instructions. Install `requirements.txt`; only scikit-learn was pinned in the final manifest, so other requirements are listed without claiming exact historical version reproduction.
2. Restore the two mandatory M1 files described in [ARTIFACTS.md](ARTIFACTS.md). Keep the original relative paths.
3. Run `python tools/verify_release.py`. A missing artifact produces an incomplete status until restored. Do not edit the release manifest merely to make validation pass.
4. Run the model-independent checks in the README. They use in-memory, fictitious data, no network target and no real ticket/email backend.
5. Run `python tools/run_demo.py`. It invokes the original final bootstrap from the repository root with share disabled. Enter a temporary password of at least twelve characters when prompted.
6. The archive retains the original Phase 21 regression module and archived result files. The complete GPU regression was not rerun in the packaging environment.

The historical reports and presentation are supplied unmodified. New diagrams summarize the recorded final architecture; they are not screenshots or new experimental evidence.
