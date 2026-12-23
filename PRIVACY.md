# Privacy & Data Handling

MRT-Lab AI is designed for strictly local execution without transmitting Protected Health Information (PHI) or medical images.

## Safeguards & Limitations

1. **Identifier minimization in Logs and Outputs**:
   - `mrtlab.inspect` reads selected technical DICOM tags only (no pixel data, no PatientName, no PatientID, no raw UIDs, no file paths in output).
   - `mrtlab.benchmark`, `mrtlab.xai`, and `mrtlab.gui` identify series and SOP instances internally using truncated SHA-256 hashes of UIDs.
2. **Offline Inference**:
   - Model adapters and ONNX runners perform zero network requests during inference.
   - All model checkpoints are verified against expected SHA-256 digests before loading.
3. **Optional LLM Summary Isolation (`mrtlab.llm_explain`)**:
   - Communicates only with a local `127.0.0.1` `llama-server` process.
   - Sends **only** rounded sigmoid scores and series-filter warning flags—never DICOM files, pixel arrays, or patient metadata.
4. **Repository Hygiene**:
   - `.gitignore` excludes DICOMs (`*.dcm`, `*.dicom`, `DICOMDIR`), NIfTI files, `data/`, `private/`, `results/`, `logs/`, model weights (`*.pth`, `*.pt`, `*.onnx`, `*.gguf`), and `.venv/`.

5. **Sensitive local outputs**:
   - Contact sheets, heatmap overlays, PDF reports and other image exports can contain original MRI pixels, including burned-in annotations. Treat them as sensitive. UID hashes are pseudonymous identifiers.
   - The application is intended for local research use and does not provide complete DICOM de-identification. Keep private images, metadata and derived outputs outside the release repository.
