# Third-Party Notices & License Audit

## 1. Own Code License

- **License for MRT-Lab AI source code**: **MIT License** ([LICENSE](LICENSE), copyright alesys76; adapted upstream portions retain their applicable notices).
- **PySide6 Note**: `PySide6` is licensed under **LGPLv3 / GPLv3 / Commercial**. Dynamic usage of `PySide6` via standard PyPI wheels is compatible with an MIT-licensed Python application under LGPLv3, provided LGPLv3 notices are preserved and users can swap the Qt libraries.

## 2. Adapted Upstream Code Sections & Modifications

### A. `rsna_resnet18` (`src/mrtlab/adapters/rsna_resnet18.py`)
- **Upstream Source**: `https://github.com/SlockAhuja/rsna-knee-mri-model` (Commit `a254152c1e7cf4aa1d7391cb9260d54a4185118c`)
- **Adapted Components**: Model architecture (`SliceEncoder`, `MeanMaxPool`, `SeriesMetadataEmbedder`, `HierarchicalKneeMRIModel` in `_build_resnet18_mil_model`), 10-dim series metadata encoding, and `[1, 99]` percentile normalization.
- **Modifications in MRT-Lab AI**: Added strict DICOM contract validation (UID grouping, SOP deduplication, `IOP × IPP` slice sorting, `RescaleSlope`/`Intercept`, `MONOCHROME1`, rejection of multi-frame/enhanced MR), SHA-256 verification, and `weights_only=True` checkpoint loading.
- **Upstream Code License**: **MIT License** (`Copyright (c) 2026 Slock Ahuja`):

```text
MIT License

Copyright (c) 2026 Slock Ahuja

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- **Weights (`best_model.pth`)**: `https://github.com/SlockAhuja/rsna-knee-mri-model/blob/a254152c1e7cf4aa1d7391cb9260d54a4185118c/best_model.pth`, SHA-256 `68bd5d3fd040fa6e4c464d99d2c7dcacaebd2a40388ec0902133d4e26be0f791` (`152,040,442` bytes). **No separate weights license**; trained on RSNA Knee Abnormality Detection Challenge data. Weights are **not** bundled.

### B. `raptor_coatnet` (`src/mrtlab/adapters/raptor_coatnet.py`)
- **Upstream Sources**:
  - Inference notebook: `https://www.kaggle.com/code/dreaddevelopment/knee-mri-twelve-findings-from-a-single-model`
  - Training notebook: `https://www.kaggle.com/code/dreaddevelopment/knee-mri-training-the-twelve-finding-model`
- **Adapted Components**: `RaptorClassifier` (`_build_raptor_coatnet_model`), `K_EVAL=6` evaluation window construction (`build_eval_windows`), `CROP_MM`, ImageNet normalization, and 5-slot anatomical layout.
- **Modifications in MRT-Lab AI**: Added strict DICOM contract validation, SHA-256 verification, `weights_only=True` checkpoint loading, and explicit `warnings` for missing slots (e.g., missing second coronal slot).
- **Upstream Code License**: **Apache License, Version 2.0** (confirmed on both public Kaggle notebook pages during the release audit). See the [complete license text](licenses/Apache-2.0.txt):

```text
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

- **Weights (`raptor_ft_coatnet_v4_full.pt`)**: `https://www.kaggle.com/dreaddevelopment/raptor-knee-widedense` (Revision `kaggle_v2_epoch12`), SHA-256 `89606f05849838529e1b4658d28fb049623205d9853371548403bca460361ded`. Declared **CC0** by the author on the public Kaggle dataset page, confirmed during the release audit. Weights are **not** bundled.

## 3. Optional External LLM Integration (`Qwen3.5-9B` + `llama.cpp`)

- **Status**: Optional external component; neither `llama-server` nor any `.gguf` file is bundled. The application functions without it using a deterministic fallback.
- **`llama.cpp`**: MIT License (`https://github.com/ggerganov/llama.cpp`).
- **`Qwen3.5-9B` GGUF**: License depends on the exact upstream/quantized GGUF model chosen and must be verified by the user.

## 4. Python Dependencies (Previously Recorded Test Environment)

| Package | Tested Version | License (Standard Upstream) | Notes |
|---|---|---|---|
| `pydicom` | `3.0.2` | MIT | Core dependency in `pyproject.toml` |
| `numpy` | `2.5.5` | BSD-3-Clause | Array & preprocessing |
| `pillow` | `13.0.0` | HPND (MIT-CMU) | Contact sheets & image handling |
| `torch` | `2.16.0+cpu` | BSD-3-Clause | PyTorch CPU reference & ONNX export |
| `torchvision` | `0.29.2+cpu` | BSD-3-Clause | ResNet18 backbone |
| `timm` | `1.0.32` | Apache-2.0 | CoAtNet backbone |
| `onnx` | `1.24.0` | Apache-2.0 | ONNX graph export & check |
| `onnxruntime-directml` | `1.24.4` | MIT | CPU & DirectML inference |
| `pyside6` | `6.12.1` | LGPLv3 / GPLv3 / Commercial | Optional GUI workstation |
