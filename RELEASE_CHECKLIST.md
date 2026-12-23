# Release Checklist (v1.0.0 PoC)

## Included release artifacts

- Source package, synthetic tests and PowerShell scripts.
- Model registry metadata and model-download instructions.
- Research limitations, privacy documentation, architecture, development records, citation and licensing notices.

## Final release audit

- [x] Original project kept separate; only the release directory was audited and edited.
- [x] Copyright and citation author set to the public pseudonym alesys76.
- [x] MIT upstream code license checked at the recorded GitHub commit; Raptor notebooks and weight license checked on Kaggle. Full Apache-2.0 text included.
- [x] Checkpoint hashes match the adapter constants and registry; weights excluded. No checkpoint download or model execution during this audit.
- [x] Installation sequence corrected and package version aligned to 1.0.0.
- [x] Case-specific technical profile replaced with a general input profile.
- [x] Research-only scope and absence of clinical validation documented.
- [x] Git initialized locally on main.
- [x] Staged file types, private-data patterns, common credential patterns and ignore rules reviewed; no DICOM, checkpoint or image binaries staged.
- [x] Private GitHub push approved and completed; destination confirmed private and remote main verified.
- [x] Public release v1.0.0 published with explicit approval; repository visibility and anonymous release access verified.
- [x] Zenodo software archive published with explicit approval: [10.5281/zenodo.25562960](https://doi.org/10.5281/zenodo.25562960); public record and archive checksum verified.
- [ ] Reddit and Kaggle experience reports, pending approval.

## Research limitations

The ResNet18 repository has an MIT license with no separate checkpoint license. Model redistribution is excluded. No independent clinical performance or annotated local public benchmark is claimed. Prior parity results were not rerun in the release audit.
