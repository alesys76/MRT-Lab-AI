# T02 Prüfung: `rsna_resnet18` (`SlockAhuja/rsna-knee-mri-model`)

Stand: 2026-12-22 | Status: **Code & LFS-Metadaten geprüft; Checkpoint nicht heruntergeladen/ausgeführt (wartet auf Nutzerfreigabe).**

## 1. Herkunft, Revision & Lizenz
- **Repository:** `https://github.com/SlockAhuja/rsna-knee-mri-model` (public, Branch `main`, Commit `a254152c1e7cf4aa1d7391cb9260d54a4185118c`, Push `2026-09-26T09:56:36`).
- **Checkpoint:** `best_model.pth` via Git LFS (`version https://git-lfs.github.com/spec/v1`), Größe `152040442` Bytes.
- **SHA-256 (LFS-OID):** `68bd5d3fd040fa6e4c464d99d2c7dcacaebd2a40388ec0902133d4e26be0f791` (vor Nutzung nach Download lokal gegenzuprüfen).
- **Lizenz:** `MIT License` (`Copyright (c) 2026 Slock Ahuja`, Datei `LICENSE` im Repo). Keine separate Model Card / Gewichts-Lizenz; Trainingsdaten stammen aus der RSNA Knee Abnormality Detection Challenge. Keine Trainingskripte oder unabhängige Validierungsmetriken im Repo.

## 2. Sichere Deserialisierung (Blocker vor T03-Ausführung)
- `inference.py` lädt den Checkpoint unsicher mit `torch.load(ckpt_path, map_location=self.device, weights_only=False)` und greift auf `checkpoint.get("model_state_dict", checkpoint)` zu.
- **Risiko:** `weights_only=False` erlaubt beliebige Pickle-Code-Ausführung.
- **Auflage für T03:** Nach Nutzerfreigabe zum Download Checkpoint zuerst isoliert ohne Patientenzugriff mit `weights_only=True` prüfen (bzw. in `safetensors` überführen); im eigenen Adapter kein `weights_only=False`.

## 3. Labelreihenfolge & Umrechnung
- `config.json` (`target_columns`) und `inference.py` (`DEFAULT_TARGETS`) stimmen exakt mit `models/registry.json` (`classes_rsna`, 12 Klassen) überein:
  `["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]`
- Modellausgabe sind 12 Rohlogits; `inference.py` berechnet `torch.sigmoid(logits)` und binäre Flags via `thresholds.json` (`ACL: 0.05`, alle anderen 11 Klassen: `0.5` — nachträglich kalibriert, nicht als Diagnose/Wahrscheinlichkeit ausgeben).
- Abgleich `PROFILE.md`: `Fracture` und `Contusion` sind vorhanden, aber keine spezifische Subtyp-Klasse für einzelne Fraktur-Subtypen.

## 4. Eingabe- und Fehlsequenzvertrag
- **Modell-Inputs:** `images: [B, 6, 16, 1, 224, 224]` (float32, Grayscale), `metadata: [B, 6, 10]`, `series_mask: [B, 6]`.
- **Schichten (`dicom_loader.py`):** Sortierung über 3D-Normalenprojektion (`IOP` × `IPP`) → `SliceLocation` → `InstanceNumber` → natürlicher Dateiname. Uniformes Sampling auf 16 Schichten (`np.linspace`; `< 16` wiederholt letzte Schicht). `MONOCHROME1` wird invertiert, `apply_voi_lut` versucht. Resize per `cv2.resize` auf `224x224`, danach Per-Slice-Perzentil-Clipping `[1.0, 99.0]` → `[0.0, 1.0]`.
- **Metadaten (`preprocessing.py`):** 10-Dim-One-Hot (`Fluid_Sensitive` `[0,1,unk]`, `Fat_Suppression` `[0,1,unk]`, `Anatomical_Plane` `[ax,cor,sag,unk]`). Lookup über Ordnernamen (`StudyInstanceUID`/`SeriesInstanceUID`) in optionalem DataFrame; fehlende Angaben → `unknown`.
- **Fehlsequenzen:** `< 6` Serien werden mit Null-Tensoren, `unknown`-Metadaten und `series_mask = 0.0` gepaddet; `MeanMaxPool` maskiert gepaddete Serien aus.
- **Vertragsabweichungen ggü. `ADAPTER.md` / `PROFILE.md` (in T03 zu lösen):**
  1. Stille Fallbacks auf `cv2.imread` / Null-Arrays bei Lesefehlern statt Abbruch.
  2. Keine Prüfung auf `RescaleSlope`/`RescaleIntercept`, `PixelSpacing`-Anisotropie, Multiframe oder `SOPInstanceUID`-Duplikate.
  3. `os.listdir(study_dir)[:6]` ist nicht deterministisch und filtert weder Localizer noch SWIFT-Duplikate (relevant für 9-Serien-Zielprofil).
