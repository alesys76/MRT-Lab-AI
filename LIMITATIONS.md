# Known Limitations

## 1. Not a Medical Device / No Clinical Validity
- All outputs are experimental research scores (raw logits and `sigmoid(logits)`).
- Scores are **not** calibrated probabilities and must **not** be used for diagnosis, triage, or ruling out fractures or soft-tissue injuries.
- `rsna_resnet18` upstream `thresholds.json` (`ACL: 0.05`, others `0.5`) is post-hoc calibrated and not clinically validated.

## 2. Missing Public Benchmark Validation
- Local evaluation on a public annotated RSNA DICOM dataset (`T06`) has **not** been completed due to missing public annotated DICOM data.
- Sensitivity/specificity on target protocols is unmeasured.

## 3. Protocol & Input Constraints
- **Enhanced / Multi-frame DICOM**: Explicitly rejected (`unsupported_multiframe_or_enhanced_dicom`).
- **Missing Sequence Slots**: Target protocols with 4 primary sequences (1 coronal, 2 sagittal, 1 axial) leave the second coronal slot of `raptor_coatnet` empty; slot omission is flagged in `warnings`.
- **SWIFT / Localizer Series**: Filtered out during staging; SWIFT series are not treated as independent diagnostic sequences.
- **No Dedicated Fracture Subtype Class**: The 12 RSNA classes include `Fracture` and `Contusion`, but no dedicated class for specific subtypes.

## 4. Explainability (XAI) Limitations
- Occlusion sensitivity and Grad-CAM highlight regions influencing model logits; they are **not** anatomical segmentations or lesion masks.
- Grad-CAM requires PyTorch and the original checkpoint; ONNX-only setups use occlusion sensitivity.

## 5. Optional LLM Summary Constraints
- `mrtlab.llm_explain` is strictly restricted to summarizing anonymized JSON scores in German (`max_tokens=512`).
- Requires an external local `llama-server` binary and `Qwen3.5-9B` GGUF model (not bundled). Without them, the deterministic fallback is used.

## 6. Platform & Hardware Scope
- DirectML acceleration (`DmlExecutionProvider`) is Windows-only.
- CPU reference and ONNX CPU providers are supported across platforms, but GUI and scripts target Windows PowerShell.
