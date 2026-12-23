# Multi-Hazard Disaster Damage Assessment System

An end-to-end deep learning and geospatial visualization platform for automated multi-hazard disaster damage assessment from bi-temporal (or single-timestamp post-disaster) satellite imagery. Built with a **Multi-Task Siamese U-Net** in PyTorch, a **FastAPI** inference backend with empirical radiometric guardrails, and an interactive **Leaflet.js** web dashboard.

---

## Architecture Overview

1. **Multi-Dataset Ingestion (`backend/ml/dataset.py`)**
   - Unified PyTorch `MultiDisasterDataset` supporting:
     - **xBD** pre/post RGB satellite pairs and 4-class ordinal structural damage masks (`0`: No Damage, `1`: Minor, `2`: Major, `3`: Destroyed).
     - **SpaceNet 8** GeoTIFF pre/post flood imagery with WKT polygon rasterization from reference CSVs.
     - **NASA HLS Zarr** archives and legacy GeoTIFFs for wildfire burn-scar segmentation.
   - Standardizes inputs into 6-channel `[Pre-RGB | Post-RGB]` tensors resized to `256x256` with ImageNet normalization.

2. **Multi-Task Siamese U-Net (`backend/ml/model.py`)**
   - **Shared Encoder (`MultiHeadDisasterUNet`)**: 6-channel input (`in_channels=6`) through four `ConvBlock` stages (`64 → 128 → 256 → 512` bottleneck) with BatchNorm, ReLU, `Dropout2d(0.2)`, and MaxPooling.
   - **Three Task-Specific Decoders (`DecoderBlock`)**:
     - `damage_head` (4 classes): Structural building damage segmentation.
     - `flood_head` (1 channel): Binary flood inundation mask.
     - `fire_head` (1 channel): Binary wildfire burn-scar & active thermal mask.

3. **Training & Dynamic Masked Loss (`backend/ml/train.py`)**
   - Joint multi-dataset training via `ConcatDataset` using `AdamW` (`lr=1e-4`) and CUDA Automatic Mixed Precision (`torch.autocast` + `GradScaler`).
   - **Dynamic Masked Loss**: Computes class-weighted `CrossEntropyLoss` (`[1.0, 15.0, 20.0, 25.0]`) for building damage and positive-weighted `BCEWithLogitsLoss` (`pos_weight=8.0` for flood, `10.0` for fire), paired with gentle negative supervision on inactive hazard heads to prevent cross-domain false positives.

4. **FastAPI Backend & Mask Serialization (`backend/main.py`)**
   - Exposes `POST /api/predict` accepting optional `pre_image`, required `post_image`, and `hazard_mode` (`auto`, `flood`, `fire`, `building`).
   - Combines neural probabilities with an empirical radiometric gating engine to isolate burn scars, thermal hotspots, and water surfaces.
   - Projects RGBA segmentation overlays onto the post-disaster scene resolution (`img_post.size`) via nearest-neighbor interpolation as Base64-encoded PNGs, returns inference mode & resolution metadata, and logs per-run metrics to `artifacts/accuracy_reports/`.

5. **Leaflet.js Frontend Dashboard (`frontend/`)**
   - Drag-and-drop satellite tile uploader (supporting both bi-temporal pairs and post-only uploads) with hazard focus mode selection.
   - Sidebar metadata panel displaying active inference mode (`Bi-Temporal` vs. `Post-Only Fallback`) and pre/post/aligned pixel resolutions.
   - Leaflet.js (`L.CRS.Simple`) map overlay viewer and a 4-panel non-overlapping hazard gallery (Structural Damage, Wildfire Burn Scars, Flood Inundation, Combined Composite), plus one-click export for a 2x2 Executive PNG Report or individual layer masks.

---

## Multi-Resolution Harmonization & Missing Pre-Disaster Handling

1. **Training-Time Patch Standardization**
   - Heterogeneous satellite sources vary widely in native spatial resolution and tile dimensions (**xBD** $1024 \times 1024$ sub-meter optical tiles, **SpaceNet 8** multi-resolution GeoTIFF flood scenes, and **NASA HLS Zarr** $30\text{ m}$ multispectral wildfire patches).
   - During ingestion and training, RGB tiles are standardized to $256 \times 256$ using **bilinear interpolation** (preserving continuous radiometric gradients) and normalized with ImageNet channel statistics, while ground-truth segmentation masks are resized with **nearest-neighbor interpolation** (`InterpolationMode.NEAREST`) to preserve discrete ordinal class labels (`0–3`) without boundary blurring.
   - Joint task-batched learning across `ConcatDataset` with multi-scale U-Net skip connections enables scale-resilient feature extraction across all three hazard domains.

2. **Inference-Time Resolution Alignment**
   - When `pre_image` and `post_image` differ in pixel dimensions (e.g., $512 \times 512$ archival pre-event imagery vs. $1024 \times 768$ post-event aerial/satellite capture), both inputs are resampled via bilinear interpolation into the $256 \times 256$ model tensor space.
   - All predicted RGBA hazard masks (`building_mask`, `flood_mask`, `fire_mask`) are projected directly onto the post-disaster coordinate frame (`aligned_output_resolution = img_post.size`) using `Image.NEAREST`, keeping class boundaries crisp and pixel-aligned with the post-event scene across the 4-panel canvas matrix, Executive Report exports, and Leaflet `L.CRS.Simple` `imageOverlay` bounds.

3. **Single-Timestamp Post-Only Fallback**
   - When pre-disaster imagery is unavailable (`pre_image` omitted), `/api/predict` automatically switches to `post_only_fallback` mode while preserving full compatibility with the 6-channel `multi_task_weights.pth` checkpoint by constructing `tensor_pre = torch.zeros_like(tensor_post)`.
   - Synthetic temporal-difference triggers are disabled when `img_pre` is absent so single-timestamp neural logits and post-event spectral guardrails route hazards without false temporal alarms, while the frontend automatically uses `post_image` as the base map and flags the pre-disaster baseline as `Not Provided (Post-Only Fallback)`.
   - *Future Work:* Extending the encoder to a 7-channel availability-masked architecture (`[Pre-RGB | Post-RGB | Pre-Valid-Mask]`) trained with stochastic modality dropout on pre-event channels to further improve single-timestamp structural damage calibration.

---

## Project Structure

```text
disaster-damage-assessment/
├── backend/
│   ├── main.py                  # FastAPI server, post-only fallback, multi-res alignment & Base64 masks
│   ├── requirements.txt         # Python runtime dependencies
│   ├── ml/
│   │   ├── dataset.py           # Unified xBD, SpaceNet 8, and NASA HLS Zarr loader
│   │   ├── model.py             # Shared 6-channel Encoder + 3-Head Siamese U-Net
│   │   └── train.py             # Multi-task training loop & Dynamic Masked Loss
│   └── eval/
│       ├── __init__.py
│       └── evaluate.py          # Multi-dataset model checkpoint evaluation suite
├── frontend/
│   ├── index.html               # Dashboard markup, optional pre-image input & 4-panel matrix
│   ├── css/style.css            # Dark glassmorphic UI & metadata badge styling
│   └── js/
│       ├── map.js               # Leaflet.js map & aligned image overlay projection
│       └── api.js               # Inference API client, post-only fallback & PNG exports
├── artifacts/
│   ├── multi_task_weights.pth   # Trained 6-channel model weights (gitignored, >50MB)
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

### 2. Prepare Data, Train, or Evaluate (Optional)
Place datasets under `data/xbd/raw`, `data/flood/raw`, and `data/fire/raw` (excluded from Git via `.gitignore`).
```bash
# Train multi-task weights from scratch
cd backend/ml
python train.py

# Run multi-dataset checkpoint evaluation
python ../eval/evaluate.py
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
Then visit `http://localhost:5500`, upload a required post-disaster image (and optional pre-disaster image of any resolution), select a hazard focus mode, and click **Analyze Region**.

---

## Team Members

| Member | Email | Primary Responsibility |
| :--- | :--- | :--- |
| **Mohsin Jilani** | `f24607011@nutech.edu.pk` | Repository Owner, Multi-Dataset Ingestion & Preprocessing |
| **Soban Abbasi** | `f24607026@nutech.edu.pk` | Project Lead, Shared Encoder + 3-Head Siamese U-Net Architecture |
| **Abdul Musavir** | `f24607007@nutech.edu.pk` | Training Loop, Dynamic Masked Loss & Evaluation Suite |
| **Hayyan Khurram** | `f24607001@nutech.edu.pk` | FastAPI Backend, Multi-Resolution Alignment & Mask Serialization |
| **Ahmad** | `kingahmad7274@gmail.com` | Leaflet.js Frontend UI, Post-Only Fallback UX & Documentation |

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for the full academic breakdown of owned files and technical contributions.
