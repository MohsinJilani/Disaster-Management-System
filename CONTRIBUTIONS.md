# Team Contributions — Multi-Hazard Disaster Damage Assessment

This document details the division of responsibilities, owned modules, and technical contributions for all five members of the **Multi-Hazard Disaster Damage Assessment (Multi-Task Siamese U-Net)** project.

---

## Contribution Matrix

| Team Member | Email | Role | Owned Files & Modules | Specific Technical Contributions |
| :--- | :--- | :--- | :--- | :--- |
| **Mohsin Jilani** | `f24607011@nutech.edu.pk` | Repository Owner, Multi-Dataset Ingestion & Preprocessing | `.gitignore`, `backend/ml/dataset.py`, initial `README.md` setup, branch merge integration (`--no-ff`) | Initialized repository governance and `.gitignore` (excluding raw datasets, model checkpoints `>50 MB`, and environment caches). Built the unified PyTorch `MultiDisasterDataset` pipeline handling xBD pre/post RGB building pairs, SpaceNet 8 GeoTIFF tiles with Shapely WKT polygon rasterization via OpenCV, NASA HLS Zarr wildfire archives, and legacy single-image formats with $256 \times 256$ standardization (bilinear RGB, nearest-neighbor masks), ImageNet normalization, and corrupted-tile fallback. Managed feature-branch merges into `main`. |
| **Soban Abbasi** | `f24607026@nutech.edu.pk` | Project Lead, Shared Encoder + 3-Head Siamese U-Net Architecture | `backend/ml/model.py`, `README.md` (multi-resolution & fallback architecture specification), `CONTRIBUTIONS.md`, `CHANGELOG.md`, `git_changelog.txt` | Led system architecture and designed `MultiHeadDisasterUNet` with reusable `ConvBlock` (Conv2d + BatchNorm + ReLU + `Dropout2d`) and `DecoderBlock` modules. Engineered a 6-channel bi-temporal shared encoder (`in_channels=6`, `64 → 128 → 256 → 512`) feeding three specialized U-Net decoders (`damage_head` for 4-class ordinal building damage, `flood_head` for binary inundation, and `fire_head` for binary wildfire burn scars), maintaining checkpoint compatibility across bi-temporal and single-timestamp fallback modes. Authored release governance documentation and changelogs. |
| **Abdul Musavir** | `f24607007@nutech.edu.pk` | Training Loop, Dynamic Masked Loss & Evaluation | `backend/ml/train.py`, `backend/eval/__init__.py`, `backend/eval/evaluate.py`, `artifacts/accuracy_reports/*.json` | Implemented the unified multi-dataset `ConcatDataset` training loop with `AdamW`, cuDNN benchmarking, and CUDA Automatic Mixed Precision (`autocast` + `GradScaler`). Formulated the **Dynamic Masked Loss** applying class-weighted `CrossEntropyLoss` (`[1.0, 15.0, 20.0, 25.0]`) for severe structural damage, positive-pixel-weighted `BCEWithLogitsLoss` (`8x` flood, `10x` fire) with `3x` task scaling, and gentle negative supervision (`0.02`–`0.05`) to suppress cross-hazard false positives. Consolidated the multi-dataset evaluation suite under `backend/eval/evaluate.py` and curated per-run accuracy evaluation reports. |
| **Hayyan Khurram** | `f24607001@nutech.edu.pk` | FastAPI Backend & Mask Serialization | `backend/main.py`, `backend/requirements.txt` | Built the production FastAPI inference service with CORS middleware, automatic CUDA/CPU device selection, and safe model checkpoint loading (`weights_only=True`). Upgraded `POST /api/predict` to support optional `pre_image` (`post_only_fallback` via `torch.zeros_like(tensor_post)` with temporal-diff safeguarding) and multi-resolution harmonization (bilinear RGB resampling to $256 \times 256$ and `Image.NEAREST` mask projection onto `img_post.size`), returning `inference_mode` and resolution alignment metadata alongside Base64 RGBA PNG masks and JSON accuracy logs. |
| **Ahmad** | `kingahmad7274@gmail.com` | Leaflet.js Frontend UI & Documentation | `frontend/index.html`, `frontend/css/style.css`, `frontend/js/map.js`, `frontend/js/api.js`, `README.md` | Designed and built the dark glassmorphic Disaster Damage Assessment web dashboard. Enabled optional pre-disaster uploads (`Analyze Region` requiring only `post_image`), automatic `post_image` base-map fallback in Leaflet (`L.CRS.Simple`) and the 4-panel multi-hazard matrix gallery, and live sidebar metadata badges for `inference_mode` and pre/post/aligned pixel dimensions. Delivered Base64-to-Blob decoding, pixel damage analytics, high-resolution 2x2 Executive Report PNG export, individual mask downloads, and `README.md` documentation. |

---

## Feature Branch & Release Workflow Summary

Each team member developed and committed their assigned module on dedicated branches merged into `main` via `--no-ff`, followed by v1.1 cleanup, multi-resolution alignment, and post-only fallback upgrades:

- `feature/data-pipeline` — **Mohsin Jilani** (`backend/ml/dataset.py`)
- `feature/model-architecture` — **Soban Abbasi** (`backend/ml/model.py`)
- `feature/training-loop` & `eval` refactor — **Abdul Musavir** (`backend/ml/train.py`, `backend/eval/evaluate.py`, `artifacts/accuracy_reports/`)
- `feature/fastapi-backend` & multi-res/fallback API upgrade — **Hayyan Khurram** (`backend/main.py`, `backend/requirements.txt`)
- `feature/leaflet-ui` & post-only UI upgrade — **Ahmad** (`frontend/*`, `README.md`)
