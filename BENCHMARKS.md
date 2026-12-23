# Benchmarks & Verification Status

The information below reflects prior development records, test assertions, and upstream registry records. The release audit checked the assertions statically without rerunning model tests. No synthetic or unmeasured runtime numbers are reported.

## 1. ONNX FP32 Parity & DirectML Verification

Previously verified according to the development records; thresholds below are the assertions in the automated parity tests (`tests/test_rsna_resnet18_onnx.py` and `tests/test_raptor_coatnet_onnx.py`) using opset 17 FP32 exports when local checkpoints are present:

| Model | Static Input Shape | PyTorch CPU vs ONNX CPU (Max Abs Logit Diff) | PyTorch CPU / ONNX CPU vs DirectML (Max Abs Logit Diff) | DirectML GPU Node Observed |
|---|---|---|---|---|
| `rsna_resnet18` | `images [1,6,16,1,224,224]`, `metadata [1,6,10]`, `series_mask [1,6]` | `< 1e-4` (across 1, 3, and 6 active series masks) | `< 1e-3` | Verified in profiler |
| `raptor_coatnet` | `windows [1,6,3,384,384]` | `< 1e-4` (full 5 slots & missing `Coronal_1` slot) | `< 5e-3` | Verified in profiler |

## 2. Model-Dependent Tests Without Bundled Weights

Because model checkpoints and ONNX files are **not** bundled in this repository, tests that require binary weights or ONNX models (`test_rsna_resnet18_adapter`, `test_rsna_resnet18_onnx`, `test_raptor_coatnet_adapter`, `test_raptor_coatnet_onnx`, and ONNX-dependent cases in `test_benchmark` and `test_xai`) are automatically **skipped** until the user downloads and exports the models locally as described in [README.md](README.md).

## 3. Upstream Reference Metrics (Unverified Locally)

From [models/registry.json](models/registry.json):
- **`rsna_resnet18`**: No independent validation metrics provided by upstream repository.
- **`raptor_coatnet`**: Author-reported public macro-AUC of `0.924` on RSNA Knee Abnormality Detection (not specific injury accuracy; not independently verified in this project).

## 4. Clinical Validation & Public Annotated Benchmark (T06) — Not Executed

- **No Clinical Validation**: This proof of concept has **not** undergone clinical validation; model outputs are uncalibrated research scores and must not be used for medical decisions.
- **Public Annotated Benchmark Blocked**: No public annotated RSNA Knee Abnormality Detection DICOM dataset is included or available locally. Consequently, no local AUC, sensitivity, specificity, or calibration curves are claimed.

## 5. Private Data Exclusion

No private DICOM studies, private inference scores, or private timing/XAI outputs are included in this release.
