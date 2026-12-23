# MRT-Lab AI (Technical Proof of Concept v1.0.0)

> **Research Software — Not a Medical Device.**
> This project is a technical proof of concept for local knee MRI inference, ONNX DirectML execution on Windows/AMD GPUs, explainability (XAI), and DICOM inspection. It must **not** be used for clinical diagnosis, patient triage, or ruling out pathology. Model outputs are raw logits and sigmoid-transformed scores—never calibrated clinical probabilities.

## Overview

MRT-Lab AI provides a modular, offline-capable local pipeline for experimenting with two public RSNA Knee Abnormality Detection models (`rsna_resnet18` and `raptor_coatnet`) on Windows without CUDA:

- **Strict DICOM Contract (`mrtlab.inspect`, `mrtlab.adapters`)**: Groups studies/series by UID, deduplicates `SOPInstanceUID`, sorts slices via 3D `ImageOrientationPatient` × `ImagePositionPatient` projection, applies `RescaleSlope`/`RescaleIntercept` and `MONOCHROME1` handling, rejects unsupported multi-frame/enhanced MR inputs, and filters out Localizer and SWIFT series before inference.
- **Verified Model Loading**: Checks expected SHA-256 hashes before loading checkpoints and enforces `weights_only=True` deserialization.
- **ONNX FP32 & AMD DirectML (`mrtlab.adapters.*_onnx`)**: Exports static-shape FP32 ONNX (opset 17) graphs and runs inference via `CPUExecutionProvider` or `DmlExecutionProvider` (Windows DirectML, tested on AMD Radeon RX 6800).
- **Technical Validation & XAI (`mrtlab.xai`)**: Generates local input contact sheets, runs synthetic sensitivity checks (black images, Gaussian noise, sequence omission, reversed slice order), computes GPU-accelerated occlusion sensitivity heatmaps, optional PyTorch Grad-CAM, and geometrically back-projected slice overlays.
- **Local PySide6 Workstation (`mrtlab.gui`)**: Interactive 3-plane viewer (Sagittal / Coronal / Axial) with Overview & Expert modes, hash-based result caching, A4 landscape PDF export, and optional local LLM summary integration (`mrtlab.llm_explain`) with a deterministic fallback.

## Requirements

- **OS**: Windows 10/11 (x64)
- **Python**: 3.10–3.13 (3.11 or 3.12 recommended)
- **Hardware**: CPU reference supported; AMD DirectML GPU acceleration optional (`onnxruntime-directml`, tested with Radeon RX 6800 16 GB, 32 GB RAM)
- **Model Weights**: Not bundled in this repository. See [models/registry.json](models/registry.json) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream sources, SHA-256 hashes, and licenses.

## Installation

```powershell
# 1. Create virtual environment and install base package
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1

# 2. Install ONNX + DirectML support (required for ONNX export and GPU inference)
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -DirectML

# 3. Install PyTorch, timm, Pillow, and PySide6 (needed for checkpoint export, XAI, GUI, and full test discovery)
.\.venv\Scripts\python.exe -m pip install torch torchvision timm pillow pyside6
```

For ONNX CPU-only installations, use `.\.venv\Scripts\python.exe -m pip install onnx numpy onnxruntime` instead of step 2. Install only one ONNX Runtime package in a given environment.

## Obtaining Models, Verifying SHA-256, and Exporting ONNX

1. **Download upstream checkpoints manually** (verify license terms in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) first):
   - **`rsna_resnet18`**: Download `best_model.pth` from `https://github.com/SlockAhuja/rsna-knee-mri-model/blob/a254152c1e7cf4aa1d7391cb9260d54a4185118c/best_model.pth` and save it as `models\best_model.pth`.
   - **`raptor_coatnet`**: Download `raptor_ft_coatnet_v4_full.pt` from `https://www.kaggle.com/dreaddevelopment/raptor-knee-widedense` and save it as `models\raptor_ft_coatnet_v4_full.pt`.

2. **Verify SHA-256 checksums** before loading or exporting:
   ```powershell
   .\.venv\Scripts\python.exe -m mrtlab hash models\best_model.pth
   # Expected: 68bd5d3fd040fa6e4c464d99d2c7dcacaebd2a40388ec0902133d4e26be0f791

   .\.venv\Scripts\python.exe -m mrtlab hash models\raptor_ft_coatnet_v4_full.pt
   # Expected: 89606f05849838529e1b4658d28fb049623205d9853371548403bca460361ded
   ```

3. **Export static FP32 ONNX (opset 17) models**:
   ```powershell
   .\.venv\Scripts\python.exe -c "from pathlib import Path; from mrtlab.adapters.rsna_resnet18_onnx import export_rsna_resnet18_onnx; print(export_rsna_resnet18_onnx(Path('models/best_model.pth'), Path('models/rsna_resnet18_fp32_opset17.onnx')))"
   .\.venv\Scripts\python.exe -c "from pathlib import Path; from mrtlab.adapters.raptor_coatnet_onnx import export_raptor_coatnet_onnx; print(export_raptor_coatnet_onnx(Path('models/raptor_ft_coatnet_v4_full.pt'), Path('models/raptor_coatnet_fp32_opset17.onnx')))"
   ```

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
> **Note:** Model-dependent tests (`test_rsna_resnet18_adapter`, `test_rsna_resnet18_onnx`, `test_raptor_coatnet_adapter`, `test_raptor_coatnet_onnx`, and ONNX-dependent cases in `test_benchmark` / `test_xai`) are automatically skipped when checkpoints or exported ONNX files are not present in `models/`.

## Running the Application

1. **Probe DirectML Execution Provider**:
   ```powershell
   .\.venv\Scripts\python.exe -m mrtlab probe
   ```
2. **Inspect DICOM Metadata (No Pixels, No PHI Output)**:
   ```powershell
   .\.venv\Scripts\python.exe -m mrtlab inspect path\to\dicom_folder
   ```
3. **Run Dual-Model Benchmark & XAI** (requires exported ONNX files in `models/`):
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_local_benchmark.ps1 -DicomDir data\dicom -OutDir results
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_local_xai.ps1 -DicomDir data\dicom -OutDir results
   ```
4. **Launch Local Workstation GUI**:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_gui.ps1
   ```
5. **Optional External Qwen3.5-9B Summary Integration**:
   `mrtlab.llm_explain` is an optional component. It can invoke a local `llama-server` (`llama.cpp`) with a `Qwen3.5-9B` GGUF model to summarize **only** anonymized JSON scores (never images or PHI). If unconfigured or unavailable, it automatically falls back to a deterministic rule-based summary.
   ```powershell
   $env:MRTLAB_LLM_MODEL_PATH = "path\to\Qwen3.5-9B-Q4_K_M.gguf"
   $env:MRTLAB_LLAMA_SERVER_BIN = "path\to\llama-server.exe"
   ```

## Citation

Version 1.0.0 is archived on Zenodo under [DOI 10.5281/zenodo.25562960](https://doi.org/10.5281/zenodo.25562960). See [CITATION.cff](CITATION.cff) for citation metadata.

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Module layout, data flow, DICOM contract, ONNX/DirectML & optional Qwen integration
- [BENCHMARKS.md](BENCHMARKS.md) — Recorded ONNX parity tolerances, skipped-test behavior, and missing clinical validation
- [LIMITATIONS.md](LIMITATIONS.md) — Known technical, clinical, and protocol limitations
- [PRIVACY.md](PRIVACY.md) — Local execution, identifier handling, and privacy limitations
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — Adapted code notices, model origins, SHA-256 hashes, and license audit
- [CHANGELOG.md](CHANGELOG.md) — Release history for v1.0.0 PoC
- [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) — Pre-publication verification and open blockers
