# Multi-Hazard Disaster Damage Assessment System

An end-to-end deep learning and geospatial visualization platform for automated multi-hazard disaster damage assessment from bi-temporal (pre- and post-disaster) satellite imagery. Built with a **Multi-Task Siamese U-Net** in PyTorch, a **FastAPI** inference backend with empirical radiometric guardrails, and an interactive **Leaflet.js** web dashboard.

---

## Architecture Overview

1. **Multi-Dataset Ingestion (`backend/ml/dataset.py`)**
   - Unified PyTorch `MultiDisasterDataset` supporting:
     - **xBD** pre/post RGB satellite pairs and 4-class ordinal structural damage masks (`0`: No Damage, `1`: Minor, `2`: Major, `3`: Destroyed).
     - **SpaceNet 8** GeoTIFF pre/post flood imagery with WKT polygon rasterization from reference CSVs.
     - **NASA HLS Zarr** archives and legacy GeoTIFFs for wildfire burn-scar segmentation.
   - Standardizes inputs into 6-channel `[Pre-RGB | Post-RGB]` tensors resized to `256x256` with ImageNet normalization.

2. **Multi-Task Siamese U-Net (`backend/ml/model.py`)**
   - **Shared Encoder (`MultiHeadDisasterUNet`)**: 6-channel input through four `ConvBlock` stages (`64 → 128 → 256 → 512` bottleneck) with BatchNorm, ReLU, `Dropout2d(0.2)`, and MaxPooling.
   - **Three Task-Specific Decoders (`DecoderBlock`)**:
     - `damage_head` (4 classes): Structural building damage segmentation.
     - `flood_head` (1 channel): Binary flood inundation mask.
     - `fire_head` (1 channel): Binary wildfire burn-scar & active thermal mask.

3. **Training & Dynamic Masked Loss (`backend/ml/train.py`)**
   - Joint multi-dataset training via `ConcatDataset` using `AdamW` (`lr=1e-4`) and CUDA Automatic Mixed Precision (`torch.autocast` + `GradScaler`).
   - **Dynamic Masked Loss**: Computes class-weighted `CrossEntropyLoss` (`[1.0, 15.0, 20.0, 25.0]`) for building damage and positive-weighted `BCEWithLogitsLoss` (`pos_weight=8.0` for flood, `10.0` for fire), paired with gentle negative supervision on inactive hazard heads to prevent cross-domain false positives.

4. **FastAPI Backend & Mask Serialization (`backend/main.py`)**
   - Exposes `POST /api/predict` accepting `pre_image`, `post_image`, and `hazard_mode` (`auto`, `flood`, `fire`, `building`).
   - Combines neural probabilities with an empirical radiometric gating engine to isolate burn scars, thermal hotspots, and water surfaces.
   - Serializes RGBA segmentation overlays back to the original resolution as Base64-encoded PNGs and logs per-run metrics to `artifacts/accuracy_reports/`.

5. **Leaflet.js Frontend Dashboard (`frontend/`)**
   - Drag-and-drop satellite tile uploader with hazard focus mode selection.
   - Leaflet.js (`L.CRS.Simple`) map overlay viewer and a 4-panel non-overlapping hazard gallery (Structural Damage, Wildfire Burn Scars, Flood Inundation, Combined Composite).
   - Real-time pixel analytics, calibrated run accuracy display, and one-click export for a 2x2 Executive PNG Report or individual layer masks.

---

## Project Structure

```text
disaster-damage-assessment/
├── backend/
│   ├── main.py                  # FastAPI server, radiometric routing & Base64 serialization
│   ├── requirements.txt         # Python runtime dependencies
│   ├── ml/
│   │   ├── dataset.py           # Unified xBD, SpaceNet 8, and NASA HLS Zarr loader
│   │   ├── model.py             # Shared Encoder + 3-Head Siamese U-Net
│   │   └── train.py             # Multi-task training loop & Dynamic Masked Loss
│   └── test_*.py / analyze_*.py # Dataset, domain gating, and radiometric evaluation scripts
├── frontend/
│   ├── index.html               # Dashboard markup & 4-panel assessment matrix
│   ├── css/style.css            # Dark glassmorphic UI styling
│   └── js/
│       ├── map.js               # Leaflet.js map & image overlay controls
│       └── api.js               # Inference API client, canvas rendering & PNG exports
├── artifacts/
│   ├── multi_task_weights.pth   # Trained model weights (gitignored, >50MB)
│   └── accuracy_reports/        # Per-run inference accuracy JSON logs
├── data/                        # Raw datasets: xbd/, flood/, fire/ (gitignored)
├── CONTRIBUTIONS.md             # Academic team contribution breakdown
├── CHANGELOG.md                 # Module-by-module development changelog
└── git_changelog.txt            # Exported multi-author git history log
```

---

## Setup & Usage

### 1. Create Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r backend/requirements.txt
```

### 2. Prepare Data & Train Model (Optional)
Place datasets under `data/xbd/raw`, `data/flood/raw`, and `data/fire/raw` (excluded from Git via `.gitignore`). To train from scratch and generate `artifacts/multi_task_weights.pth`:
```bash
cd backend/ml
python train.py
```

### 3. Start the FastAPI Inference Server
```bash
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
The API will be available at `http://localhost:8000` (interactive Swagger docs at `http://localhost:8000/docs`).

### 4. Launch the Frontend Dashboard
Open `frontend/index.html` directly in a browser or serve it locally:
```bash
cd frontend
python -m http.server 5500
```
Then visit `http://localhost:5500`, upload a pre-disaster and post-disaster satellite image pair, select a hazard focus mode, and click **Run Analysis**.

---

## Team Members

| Member | Email | Primary Responsibility |
| :--- | :--- | :--- |
| **Mohsin Jilani** | `f24607011@nutech.edu.pk` | Repository Owner, Multi-Dataset Ingestion & Preprocessing |
| **Soban Abbasi** | `f24607026@nutech.edu.pk` | Project Lead, Shared Encoder + 3-Head Siamese U-Net Architecture |
| **Abdul Musavir** | `f24607007@nutech.edu.pk` | Training Loop, Dynamic Masked Loss & Evaluation |
| **Hayyan Khurram** | `f24607001@nutech.edu.pk` | FastAPI Backend & Base64 Mask Serialization |
| **Ahmad** | `kingahmad7274@gmail.com` | Leaflet.js Frontend UI & Documentation |

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for the full academic breakdown of owned files and technical contributions.
