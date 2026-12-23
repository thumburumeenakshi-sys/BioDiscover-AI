# BioDiscover AI

**OOTY HACKS 2026 — Mission 02: Beyond the Canopy**  
**Bonus mission: The Ghost Population**

BioDiscover AI is a research prototype for multimodal biodiversity monitoring. It combines wildlife imagery, acoustic recordings, ecological metadata, confidence-aware recognition, and field-verification planning. Instead of forcing every observation into a known species class, the system can flag unfamiliar or ambiguous observations for investigation.

- **Live demo:** https://bio-discover-ai.vercel.app/
- **Source:** https://github.com/thumburumeenakshi-sys/BioDiscover-AI
- **Demo availability:** Frontend, visual inference and acoustic inference are deployed on Vercel. No local laptop or tunnel is required.

## What the platform does

| Module | Implemented functionality |
|---|---|
| Dataset Studio | Image, audio and tabular data upload, validation, optimization, augmentation and acoustic spectrograms |
| Synthetic Lab | Image degradation/augmentation, acoustic noise mixing and ecological simulation |
| Model Training | Known-species and environmental-noise model inference using trained baselines |
| Custom Models | MobileNetV3 visual embeddings, engineered acoustic features and candidate classifier comparison |
| Model Evaluation | Independent test metrics, confusion matrices, open-set rejection statistics and downloadable reports |
| Unknown Discovery | PCA and DBSCAN clustering of held-out unfamiliar visual and acoustic observations |
| Multimodal Fusion | Confidence-aware integration of image and audio predictions, environmental noise exclusion and conflict reporting |
| Explainable AI | Feature/occlusion-based prediction explanations and confidence information via backend API |
| Adaptive Engine | Human review, verified feedback, drift analysis and controlled candidate retraining in the local research workspace |
| Ghost Population | Sampling-bias-aware occupancy inference, ecological trend analysis, uncertainty and budget-constrained field verification |

The system supports scientific review; an unfamiliar cluster is **not** proof that a new species has been discovered.

## Architecture

```mermaid
flowchart LR
    A[Images, audio and ecological metadata] --> B[Validation and preprocessing]
    B --> C[Visual and acoustic features]
    C --> D[Known-species models]
    C --> E[Open-set detection and clustering]
    D --> F[Confidence-aware fusion]
    E --> F
    F --> G[Explanation and scientific review]
    G --> H[Verified feedback and candidate retraining]
    I[Detector outputs, survey effort and habitat] --> J[Ghost occupancy inference]
    J --> K[Ecological trends and uncertainty]
    K --> L[Field-verification optimization]
    F --> M[Interactive React dashboard]
    L --> M
```

**Stack:** React, Vite, FastAPI, Python 3.11, PyTorch/Torchvision, scikit-learn, Librosa, OpenCV, Pandas, NumPy, SciPy and SQLite.

## Main mission — pilot evidence

The expanded dataset passed basic integrity checks: 600 images (500 known and 100 held-out unfamiliar species images), 70 wildlife recordings, 200 environmental noise recordings and 500 ecological metadata records (1,370 total records). Metadata missingness is tracked rather than disguised as observed ecological information.

The five known species are Asian Koel, Common Myna, House Crow, Indian Peafowl and Rose-ringed Parakeet. White-throated Kingfisher and Red-vented Bulbul are held-out taxa relative to these classifiers.

| Experiment | Known/test candidate accuracy | Unknown review / rejection | Notes |
|---|---:|---:|---|
| Image V1 | 20.0% (10 test images) | 100% unknown rejection (20 images) | Correct known recognition was 0%; not a reliable field classifier |
| Audio V1 | 96.0% (50 test records) | 95% unknown rejection (20 recordings) | Test includes 40 environmental-noise samples, and known-species candidate accuracy was 80% |
| Image V2 | 50.0% (10 test images) | 75% unknown review (20 images) | Experimental candidate |
| Audio V2 | 94.0% (50 test records) | 65% unknown review (20 recordings) | Test includes noise; known-species candidate accuracy was 70% |
| Image V3 | 69.57% (69 fresh known test images) | 88.89% unknown rejection (9 images) | New experimental candidate; different test split |

V3 uses a train-only self-supervised denoising autoencoder trained on masked MobileNetV3 embeddings, then compares frozen features against frozen-plus-self-supervised features. The selected representation includes the learned 128-dimensional latent features and uses logistic regression (C = 0.1). Prior pilot images, exact duplicates and approximate near-duplicates are excluded, and identifiable photographers/observation groups are partitioned across splits. The unknown validation and test taxa differ.

**V3 fresh held-out results:** macro F1 68.66%; correct accepted known-species recognition 39.13%; wrong known-species acceptance 4.35%; unknown false acceptance 11.11%. The predetermined validation constraints were not all satisfied, so V3 is not automatically promoted or wired into live inference. The live evaluation dashboard currently displays the V1 report; the V2/V3 experiments are separately reported. V2 and V3 test sets differ, so the scores are not a controlled head-to-head comparison.

Fusion passed 11 of 11 simulated decision-logic tests. These tests check handling of agreement, conflicting evidence, missing modalities, noise and unfamiliar observations; they are not a measured real-world paired multimodal accuracy.

## Bonus mission — The Ghost Population

The bonus module cleans and joins detector outputs, survey effort and sensor conditions, habitat-by-wave, site and species metadata. It trains on labelled CAL sites and predicts BLIND occupancy independently, with site-grouped validation.

| Result | Value |
|---|---:|
| CAL accuracy (5-fold site-grouped cross-validation) | 85.375% |
| CAL precision / recall / F1 | 86.48% / 83.65% / 85.04% |
| CAL ROC-AUC | 0.9301 |
| CAL Brier score | 0.10784 |
| Prior-only Brier score | 0.20828 |
| BLIND occupancy probability estimates | 2,400 |
| BLIND site–species trends | 600 |
| Probable local loss cases | 43 |
| Possible sampling-bias cases | 4 |
| Selected field-verification sites | 21 |
| Budget | 30 / 30 resource units |
| Regional allocation | North 9, South 8, Central 4 |

The model combines logistic regression with Bayesian evidence fusion. The field-verification optimizer uses mixed integer linear programming; the computed solution satisfies both the budget and the minimum two-site-per-region constraint. BLIND ground-truth labels are not used. Probable local losses are hypotheses for field investigation, not confirmed declines or extinctions.

## Local setup (Windows PowerShell)

Prerequisites: Python 3.11, Node.js 22, Git, local datasets and model artifacts.

```powershell
git clone https://github.com/thumburumeenakshi-sys/BioDiscover-AI.git
cd BioDiscover-AI
python -m venv backend/.venv
.\backend\.venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
npm --prefix frontend ci
```

Start the backend in one terminal:

```powershell
python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Start the frontend in another:

```powershell
npm --prefix frontend run dev
```

Open the local URL supplied by Vite (normally http://localhost:5173). Health endpoint: http://127.0.0.1:8000/api/health.

### Data and artifact prerequisites

Raw datasets and private mutable storage are excluded from public Git. Selected trained model artifacts and derived reports are included in the cloud deployment. The project uses iNaturalist imagery, Xeno-canto wildlife recordings, ESC-50 noise recordings, GBIF ecological metadata and the organizer-supplied Ghost Population dataset. Preserve attribution and applicable licenses; obtain the organizer dataset separately from authorized distribution channels.

The scripts expect local dataset manifests and files under `datasets/`. Collection and model-training scripts may need network access, source data and the original package versions. The pretrained MobileNet weights must be cached/downloaded before running the advanced feature extractor offline. Once prerequisites and weights are present, core local analysis does not require a hosted AI API or an internet connection.

To reproduce the local processing sequence after preparing the required data:

```powershell
python scripts/validate_datasets.py
python scripts/clean_metadata.py
python scripts/split_datasets.py
python scripts/train_models.py
python scripts/train_custom_models.py
python scripts/optimize_thresholds.py
python scripts/evaluate_models.py 2.0
python scripts/train_v3_image.py
```

For the bonus mission, with the authorized Ghost Population data prepared:

```powershell
python scripts/inspect_ghost_dataset.py
python scripts/clean_ghost_dataset.py
python scripts/prepare_ghost_bias.py
python scripts/train_ghost_occupancy.py
python scripts/analyze_ghost_trends.py
python scripts/optimize_ghost_audit.py
```

### Public hackathon demo

The public deployment runs on three Vercel projects:

- Frontend: https://bio-discover-ai.vercel.app/
- Cloud API: https://bio-discover-ai-backend-six.vercel.app/
- Acoustic API: https://biodiscover-ai-audio.vercel.app/

The visual service uses ONNX MobileNetV3 features for the candidate model. Live baseline image and audio inference and Ghost Population report access have been verified.

The cloud version serves inference and saved research reports. Dataset modification, synthetic generation, retraining and adaptive feedback remain local workflows. Public uploads are limited to 4 MB. Do not upload private data.

## Scientific limitations and future work

- Pilot species coverage and sample sizes are limited; real-world ecological generalization is not established.
- Overlapping calls and multiple animals in one media file require more extensive multi-label separation/detection.
- Open-set confidence scores are not calibrated occurrence probabilities; unknown observations need expert confirmation.
- Multimodal fusion has simulated logic tests, not a validated paired field dataset; ecological evidence is complementary, not a substitute for species recognition.
- Reported CAL performance cannot establish BLIND accuracy. Field verification remains necessary.
- The adaptive engine must not promote unvalidated retrained models automatically.

**Goal:** support evidence-based biodiversity discovery while keeping uncertainty, model provenance and scientific review explicit.
