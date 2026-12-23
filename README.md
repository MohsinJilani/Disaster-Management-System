# Multi-Hazard Disaster Damage Assessment System

An end-to-end deep learning and geospatial visualization platform for automated multi-hazard disaster damage assessment from bi-temporal (or single-timestamp post-disaster) satellite imagery. Built with a **Multi-Task Siamese U-Net** in PyTorch, a **FastAPI** inference backend with empirical radiometric guardrails, and an interactive **Leaflet.js** web dashboard.

- **Tested Environment:** Python `3.10+` (verified on **Python `3.14.5`**, **PyTorch `2.11.0+cu128`**, **FastAPI `0.136.3`** on Windows/Linux).
- **Reproducibility:** Deterministic RNG seeding (`set_seed(42)` across `random`, `numpy`, `torch`, and `cudnn.deterministic=True`) and working-directory-independent `pathlib.Path` resolution across all training, evaluation, and API scripts.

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
   - Joint multi-dataset training via `ConcatDataset` using `AdamW` (`lr=1e-4`), deterministic seeding (`set_seed(42)`), and CUDA Automatic Mixed Precision (`torch.autocast` + `GradScaler`).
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
   - When pre-disaster imagery is unavailable (`pre_image` omitted), `/api/predict` automatically switches to `post_only_fallback` mode while preserving full compatibility with the 6-channel `multi_task_weights.pth` checkpoint by constructing `tensor_pre = tensor_post.clone()` (matching how single-timestamp tiles are stacked during training in `dataset.py`).
   - Synthetic temporal-difference triggers are disabled when `img_pre` is absent so single-timestamp neural logits and post-event spectral guardrails route hazards without false temporal alarms, while the frontend automatically uses `post_image` as the base map and flags the pre-disaster baseline as `Not Provided (Post-Only Fallback)`.
   - *Future Work:* Extending the encoder to a 7-channel availability-masked architecture (`[Pre-RGB | Post-RGB | Pre-Valid-Mask]`) trained with stochastic modality dropout on pre-event channels to further improve single-timestamp structural damage calibration.

---

## Project Structure

```text
disaster-damage-assessment/
├── backend/
│   ├── main.py                  # FastAPI server, post-only fallback, multi-res alignment & Base64 masks
│   ├── requirements.txt         # Audited Python dependencies with minimum compatible versions
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── dataset.py           # Unified xBD, SpaceNet 8, and NASA HLS Zarr loader
│   │   ├── model.py             # Shared 6-channel Encoder + 3-Head Siamese U-Net
│   │   └── train.py             # Deterministic multi-task training loop & Dynamic Masked Loss
│   └── eval/
│       ├── __init__.py
│       └── evaluate.py          # Deterministic multi-dataset checkpoint evaluation suite
├── frontend/
│   ├── index.html               # Dashboard markup, optional pre-image input & 4-panel matrix
│   ├── css/style.css            # Dark glassmorphic UI & metadata badge styling
│   └── js/
│       ├── map.js               # Leaflet.js map & aligned image overlay projection
│       └── api.js               # Inference API client, post-only fallback & PNG exports
├── samples/
│   ├── sample_pre.jpg           # Lightweight pre-disaster satellite tile for instant grading (~57 KB)
│   └── sample_post.jpg          # Lightweight post-disaster satellite tile for instant grading (~54 KB)
├── artifacts/
│   ├── multi_task_weights.pth   # Trained 6-channel model weights (download from GitHub Releases)
│   └── accuracy_reports/        # Per-run inference accuracy JSON logs
├── data/                        # Raw datasets: xbd/, flood/, fire/ (gitignored)
├── CONTRIBUTIONS.md             # Academic team contribution breakdown
├── CHANGELOG.md                 # Module-by-module development changelog
└── git_changelog.txt            # Exported multi-author git history log
```

---

## Reproducible Setup & Execution Guide

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com/MohsinJilani/Disaster-Management-System.git
cd Disaster-Management-System

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
```

### 2. Install Audited Dependencies
```bash
pip install -r backend/requirements.txt
```
*(Requires Python `3.10+`; verified on Python `3.14.5` with PyTorch `2.11.0+cu128`. For GPU acceleration on CUDA systems, install the matching CUDA wheel from https://pytorch.org if not already present.)*

### 3. Download Trained Model Weights (`multi_task_weights.pth`)
Because the trained checkpoint exceeds GitHub's 50 MB repository file recommendation (~52.5 MB), it is distributed via **GitHub Releases**:
1. Download **`multi_task_weights.pth`** from:
   https://github.com/MohsinJilani/Disaster-Management-System/releases
2. Place the file at:
   ```text
   artifacts/multi_task_weights.pth
   ```
*(If `artifacts/multi_task_weights.pth` is absent on a fresh clone, `backend/main.py` logs an actionable warning with the download link and starts gracefully with uninitialized weights rather than crashing.)*

### 4. Launch the Application (Single Terminal Command)
`backend/main.py` serves both the FastAPI inference API and the `frontend/` dashboard directly. Run from the repository root:
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Then Ctrl+Click **`http://127.0.0.1:8000`** directly in your terminal to open the web dashboard:
- **Frontend Dashboard:** `http://127.0.0.1:8000`
- **Inference Endpoint:** `http://127.0.0.1:8000/api/predict`
- **Interactive Swagger UI:** `http://127.0.0.1:8000/docs`

*(Optional — Separate Static Server)*: If you prefer running the frontend on a separate port, pass `--bind 127.0.0.1` so Windows terminals print a clickable `http://127.0.0.1:5500/` URL instead of `http://[::]:5500/`:
```bash
python -m http.server 5500 --bind 127.0.0.1 --directory frontend
```

### 5. Quick-Test Instructions (Instant Grading with `samples/`)
No 100 GB dataset download is needed to test the system. Use the bundled Hurricane Florence satellite pair in `samples/` (`111 KB` total):
1. **Bi-Temporal Mode Test:**
   - Upload `samples/sample_pre.jpg` into **Pre-Disaster Tile (Optional)**.
   - Upload `samples/sample_post.jpg` into **Post-Disaster Tile (Required)**.
   - Keep **Analysis Focus Mode** on `Auto-Detect All Hazards` (or `Flood` / `Structural Damage`) and click **Analyze Region**.
   - Verify the sidebar shows `Inference Mode: Bi-Temporal (6-Ch)`, resolution metadata (`512 × 512 px`), pixel analytics, and the 4-panel non-overlapping assessment grid. Click **Download Executive Report (2x2 Matrix)** to export the composite PNG report.
2. **Post-Only Fallback Mode Test:**
   - Click **Clear**, then upload **only** `samples/sample_post.jpg` into **Post-Disaster Tile (Required)** (leave Pre-Disaster empty).
   - Click **Analyze Region** and verify the sidebar switches to `Inference Mode: Post-Only Fallback` with `Pre-Disaster: Not Provided (Post-Only Fallback)`.

### 6. Optional: Deterministic Training & Evaluation (Requires Full Datasets)
If raw datasets are placed under `data/xbd/raw`, `data/flood/raw`, and `data/fire/raw`, both scripts use `pathlib` and `set_seed(42)` and can be invoked from any directory:
```bash
# Run deterministic multi-task training
python backend/ml/train.py

# Run deterministic multi-dataset checkpoint evaluation
python backend/eval/evaluate.py
```

---

## Team Members

| Member | Email | Primary Responsibility |
| :--- | :--- | :--- |
| **Mohsin Jilani** | `f24607011@nutech.edu.pk` | Repository Owner, Multi-Dataset Ingestion, Reproducibility & Packaging |
| **Soban Abbasi** | `f24607026@nutech.edu.pk` | Project Lead, Shared Encoder + 3-Head Siamese U-Net Architecture |
| **Abdul Musavir** | `f24607007@nutech.edu.pk` | Training Loop, Dynamic Masked Loss & Evaluation Suite |
| **Hayyan Khurram** | `f24607001@nutech.edu.pk` | FastAPI Backend, Multi-Resolution Alignment & Mask Serialization |
| **Ahmad** | `kingahmad7274@gmail.com` | Leaflet.js Frontend UI, Post-Only Fallback UX & Documentation |

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for the full academic breakdown of owned files and technical contributions.
