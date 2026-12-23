# Architecture

## Package Layout

```text
src/mrtlab/
├── __init__.py
├── __main__.py                 # CLI: inspect, probe, hash
├── inspect.py                  # PHI-free DICOM metadata classifier & series profiler
├── probe.py                    # DirectML ExecutionProvider synthetic Add-net probe
├── benchmark.py                # Dual-model ONNX runner & Localizer/SWIFT series filter
├── xai.py                      # Contact sheets, sensitivity tests, occlusion, Grad-CAM, overlay projection
├── llm_explain.py              # Optional external Qwen3.5-9B (llama.cpp) JSON-only summary + deterministic fallback
├── gui.py                      # PySide6 workstation (3-plane viewer, Overview/Expert modes, PDF export)
└── adapters/
    ├── rsna_resnet18.py        # Isolated PyTorch CPU adapter + DICOM preprocessing
    ├── rsna_resnet18_onnx.py   # Static FP32 opset-17 ONNX export & ORT session runner
    ├── raptor_coatnet.py       # Isolated PyTorch CPU adapter + 5-slot eval window builder
    └── raptor_coatnet_onnx.py  # Static FP32 opset-17 ONNX export & ORT session runner
```

## Data & Execution Flow

1. **DICOM Staging & Filtering (`benchmark.py`, `inspect.py`)**
   - Scans input directory without loading pixel data first (`stop_before_pixels=True`).
   - Excludes `LOCALIZER` / `SCOUT` and `SWIFT` duplicate series.
   - Assigns pseudonymous series identifiers (SHA-256 prefixes of UIDs) and never logs PatientName, PatientID, or raw UIDs.

2. **Model Adapters & Preprocessing**
   - **`rsna_resnet18`**: Groups up to 6 series, sorts slices along 3D normal (`IOP × IPP`), samples 16 slices per series (`[1, 6, 16, 1, 224, 224]`), builds 10-dim metadata (`[fluid(3), fat(3), plane(4)]`) and `series_mask [1, 6]`. Normalizes per-slice `[1, 99]` percentile to `[0, 1]`.
   - **`raptor_coatnet`**: Maps series into 5 anatomical slots (2 sagittal, 2 coronal, 1 axial), constructs `K_EVAL=6` evaluation windows of `[1, 6, 3, 384, 384]` using ImageNet normalization. Missing slots (e.g., missing second coronal slot) are explicitly flagged in `warnings`.

3. **ONNX Export & AMD DirectML**
   - Both adapters export static-shape FP32 ONNX graphs (opset 17) after SHA-256 checkpoint verification.
   - Runtime execution supports `CPUExecutionProvider` and `DmlExecutionProvider` (Windows DirectML).
   - Profiling can be enabled per session to verify `DmlExecutionProvider` node placement.

4. **Explainability (`xai.py`)**
   - **Input Contact Sheets**: Renders sampled model input slices for visual sanity checks.
   - **Sensitivity Suite**: Evaluates model response to black images, Gaussian noise, sequence omission, and reversed slice order.
   - **Occlusion Sensitivity**: Slides configurable occlusion patches (`resnet_patch=32`, `raptor_patch=64`) over input slices using DirectML ONNX sessions.
   - **Optional Grad-CAM**: PyTorch-based gradient activation maps when checkpoints are present.
   - **Geometric Back-Projection**: Maps 2D model-space heatmaps back onto original DICOM slice coordinates per series and plane.

5. **Workstation GUI & Optional LLM Summary (`gui.py`, `llm_explain.py`)**
   - PySide6 3-plane DICOM viewer with strict slice/series/plane heatmap alignment.
   - Overview mode (plain-language 12-class summary, deterministic) and Expert mode (raw logits, sigmoid scores, XAI overlays).
   - `llm_explain.py` optionally launches an external local `llama-server` (`127.0.0.1`) with a `Qwen3.5-9B` GGUF (`max_tokens=512`), passing **only** rounded sigmoid scores and series-filter warnings as JSON. Results are cached by SHA-256 of payload + model metadata + prompt hash. If unavailable, a deterministic rule-based summary is returned.
   - Exports A4 landscape PDF reports via `QPrinter` / `QTextDocument` without re-running inference or LLM calls.
