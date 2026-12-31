# External artifacts and provenance

The original manifest is `aegis_final_release_manifest.json`. The source modules and small binary artifacts in this archive preserve their original file bytes. The large assets below were **not copied into the GitHub browser-upload bundle**.

## Required for the final runtime

Restore these files from the original project folder's `models/aegis_m1_semantic_candidate/` directory. Verify the byte-for-byte SHA-256 values using `python tools/verify_release.py`.

| Missing file relative to project root | Bytes | SHA-256 |
|---|---:|---|
| `models/aegis_m1_semantic_candidate/model.safetensors` | 562583392 | `f60c7f0cb7af48f610ae0f20e799f5f3e4c18765b5a02d82f832672c905ecfe0` |
| `models/aegis_m1_semantic_candidate/tokenizer.json` | 34388250 | `7650ec8e61bb346c1850945372967d10b8e3c4c75792f9258624625cf7d2c4fe` |

The original model manifest names `Horizon-Labs/prompt-injection-guard-small`. The original files, not arbitrary replacements, are needed for the pinned checksums. Also consult the publisher's license before distributing any weights. The release downloads Qwen2.5-1.5B-Instruct and the encoder identified by the trusted M2 artifact during initial model loading. Do not deserialize untrusted joblib files.

## Historical artifacts

The former cross-encoder weight `models/aegis_m2_crossencoder/model.safetensors` (90,866,412 bytes) is not included; it is not required by the final release manifest. It remains in the original archive. Reproduce historical experiments using their corresponding model snapshots.

The original synthetic Phase 20 M3 CSV splits are included. Third-party raw dataset snapshots and every historical experiment output are not duplicated in this portfolio bundle. The archived dataset manifest records the dataset `rksharma1947/ai-agent-security-policy-decisions`, revision `8c97ae6273acd58add5049020009989f40df4ca9`, train/validation/test counts of 1920/240/240, and SHA-256 digests. Its recorded license is CC-BY-4.0, subject to checking the publisher card and attribution requirements. Restore the original snapshots for historical training.

The private original Drive folder is intentionally not embedded in public-facing docs. Preserve it privately, or distribute model weights through a suitable external artifact store only after reviewing licensing. Do not commit credentials or access links.

