# Target input profile

The proof of concept targets conventional single-frame knee MRI series with sagittal, coronal and axial acquisitions. The adapters check sequence and geometry requirements, reject unsupported multi-frame inputs, and flag missing required slots. Localizer and SWIFT series are excluded during benchmark staging.

The software was developed for Windows with an AMD Radeon RX 6800 (16 GB VRAM) and 32 GB RAM. CPU execution is supported and DirectML is optional. No protocol-specific clinical performance is established.
