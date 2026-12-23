# Changelog

## [1.0.0] - 2026-12-23 (Technical Proof of Concept)

### Added
- Strict, PHI-free DICOM metadata inspector (`mrtlab inspect`) and DirectML probe (`mrtlab probe`).
- Isolated PyTorch CPU adapters with SHA-256 verification and `weights_only=True` enforcement for `rsna_resnet18` and `raptor_coatnet`.
- Static-shape FP32 ONNX (opset 17) export and parity verification for `CPUExecutionProvider` and `DmlExecutionProvider`.
- Dual-model benchmark runner with automatic `LOCALIZER`/`SCOUT` and `SWIFT` series filtering.
- Explainable AI (`mrtlab.xai`): input contact sheets, synthetic sensitivity suite, DirectML occlusion sensitivity, optional PyTorch Grad-CAM, and geometric slice overlay projection.
- PySide6 workstation (`mrtlab.gui`) with 3-plane viewer, Overview & Expert modes, hash-based caching, A4 landscape PDF export, and optional external `Qwen3.5-9B` (`llama.cpp`) JSON-only summary with deterministic fallback.
- Release documentation, privacy/secret audit, and configurable relative paths.
