# Changelog — Multi-Hazard Disaster Damage Assessment

All notable module milestones and multi-author commits for the **Disaster Management System** are documented below in chronological order. For the raw git commit graph and per-file diff statistics, see [git_changelog.txt](git_changelog.txt).

---

## [1.2.0] — 2026-12-23

### Technical Docstrings & Reproducible Setup Guide — Soban Abbasi (`main`)
- **2026-12-23** — `docs(code): add technical docstrings, inline comments, and reproducible setup guide`
  - Added module, class, and function docstrings (with tensor shapes and algorithm notes) across `backend/ml/model.py`, `backend/ml/dataset.py`, `backend/ml/train.py`, `backend/eval/evaluate.py`, `backend/main.py`, `frontend/js/api.js`, and `frontend/js/map.js`.
  - Updated [README.md](README.md) with step-by-step reproducible setup, GitHub Releases checkpoint download instructions, and instant-grading tests using `samples/sample_pre.jpg` and `samples/sample_post.jpg`.
  - Updated [CONTRIBUTIONS.md](CONTRIBUTIONS.md), [CHANGELOG.md](CHANGELOG.md), and [git_changelog.txt](git_changelog.txt).

### Dependency Audit, Static UI Serving & Graceful Missing-Weights Guidance — Hayyan Khurram (`main`)
- **2026-12-23** — `feat(backend): mount frontend dashboard directly on FastAPI for single-command launch`
  - Mounted `frontend/` via FastAPI `StaticFiles` at `/` (after `/api/predict` and `/docs`) so `http://127.0.0.1:8000` serves both the UI and backend from a single terminal, and updated `README.md` with `--host 127.0.0.1` / `--bind 127.0.0.1` clickable URLs.
- **2026-12-23** (`c1b389b`) — `fix(api): align post-only fallback tensor stacking with single-timestamp training`
  - Matched `post_only_fallback` pre-channel stacking (`tensor_post.clone()`) to single-timestamp training in `dataset.py`.
- **2026-12-23** (`36b4a37`) — `fix(backend): audit requirements.txt and add graceful weights-missing guidance`
  - Audited all third-party imports across `backend/` and pinned minimum compatible package versions in `backend/requirements.txt` (including `httpx` for `TestClient` smoke tests).
  - Refactored `backend/main.py` paths to `pathlib.Path(__file__).resolve()` and added `load_checkpoint_safely()` so missing `artifacts/multi_task_weights.pth` logs actionable GitHub Releases download instructions instead of crashing.

### Deterministic Seeding, Cross-Platform Paths & Grading Samples — Mohsin Jilani (`main`)
- **2026-12-23** (`9293331`) — `chore(repro): add deterministic seeding, cross-platform paths, and sample test tiles`
  - Added `set_seed(seed: int = 42)` (`random`, `numpy`, `torch`, `cudnn.deterministic = True`) to `backend/ml/train.py` and `backend/eval/evaluate.py`, refactored all relative path lookups to `pathlib.Path(__file__).resolve()`, and added `backend/ml/__init__.py`.
  - Added lightweight Hurricane Florence test imagery (`samples/sample_pre.jpg` and `samples/sample_post.jpg`, `111 KB` total) for instant bi-temporal and post-only grading without 100 GB dataset downloads.

---

## [1.1.0] — 2026-12-23

### Architecture & Release Documentation — Soban Abbasi (`main`)
- **2026-12-23** — `docs: document multi-resolution harmonization, post-only fallback, and updated changelog`
  - Documented training-time patch standardization ($256 \times 256$), inference-time mask projection onto `img_post.size`, and single-timestamp post-only fallback in [README.md](README.md).
  - Updated [CONTRIBUTIONS.md](CONTRIBUTIONS.md), [CHANGELOG.md](CHANGELOG.md), and [git_changelog.txt](git_changelog.txt) to reflect `backend/eval/evaluate.py` and the upgraded API/UI modules.

### Post-Only Fallback UX & Resolution Metadata — Ahmad (`feature/multi-res-fallback`)
- **2026-12-23** (`cd8a56a`) — `feat(ui): allow post-only analysis and display resolution/mode metadata`
  - Updated `frontend/index.html`, `frontend/css/style.css`, `frontend/js/map.js`, and `frontend/js/api.js` so `pre_image` is optional, `post_image` serves as the base map when `pre_image` is omitted, and sidebar metadata badges display `inference_mode` and pre/post/aligned pixel resolutions.
- **2026-12-23** (`b7d5361`) — Merged `feature/multi-res-fallback` into `main` (Mohsin Jilani).

### Multi-Resolution Alignment & Optional Pre-Image API — Hayyan Khurram (`feature/multi-res-fallback`)
- **2026-12-22** (`b23c5e4`) — `feat(api): support optional pre-disaster fallback and multi-resolution mask alignment`
  - Upgraded `POST /api/predict` in `backend/main.py` to accept `Optional[UploadFile]` for `pre_image`, run `post_only_fallback` via `tensor_post.clone()` (matching single-timestamp training) with temporal-diff safeguarding, project all RGBA masks onto `img_post.size` using `Image.NEAREST`, and return `inference_mode`, `pre_resolution`, `post_resolution`, and `aligned_output_resolution`.

### Evaluation Suite Consolidation — Abdul Musavir (`feature/multi-res-fallback`)
- **2026-12-22** (`d0ee1bf`) — `refactor(eval): remove temporary debug scripts and organize evaluation suite`
  - Removed 18 temporary unimported scratch/debug scripts from `backend/` and consolidated checkpoint evaluation into `backend/eval/evaluate.py` (with `backend/eval/__init__.py`) while retaining `artifacts/accuracy_reports/`.

---

## [1.0.0] — 2026-12-21

### Project Governance & Release Documentation — Soban Abbasi (`main`)
- **2026-12-21** — `docs: add team contributions matrix, project changelog, and git history log`
  - Added [CONTRIBUTIONS.md](CONTRIBUTIONS.md), [CHANGELOG.md](CHANGELOG.md), and [git_changelog.txt](git_changelog.txt) summarizing all team responsibilities and branch history.

### Leaflet.js Frontend UI & Documentation — Ahmad (`feature/leaflet-ui`)
- **2026-12-17** (`8320ad4`) — `feat(ui): build Leaflet.js multi-hazard dashboard, 4-panel matrix view, and report exporter`
  - Added `frontend/index.html`, `frontend/css/style.css`, `frontend/js/map.js`, and `frontend/js/api.js`.
  - Delivered drag-and-drop pre/post uploaders, hazard focus routing selector, Leaflet `CRS.Simple` map overlay viewer, 4-panel canvas matrix gallery, live pixel analytics widget, and 2x2 Executive Report / single-layer PNG exporters.
- **2026-12-19** (`cce5ed5`) — `docs(readme): write comprehensive architecture, setup guide, and team documentation`
  - Replaced initial skeleton `README.md` with full system architecture, project structure, environment setup commands, and team table.
- **2026-12-20** (`faba77c`) — Merged `feature/leaflet-ui` into `main` (Mohsin Jilani).

### FastAPI Backend & Mask Serialization — Hayyan Khurram (`feature/fastapi-backend`)
- **2026-12-10** (`f29ce82`) — `chore(backend): define FastAPI and PyTorch runtime dependencies`
  - Added `backend/requirements.txt` covering FastAPI, Uvicorn, PyTorch, Torchvision, Pillow, NumPy, Tifffile, Zarr, Shapely, Pandas, and OpenCV.
- **2026-12-13** (`a535b6e`) — `feat(api): build FastAPI inference endpoint with radiometric routing and Base64 mask serialization`
  - Added `backend/main.py` implementing `POST /api/predict`, radiometric burn/thermal/water guardrails, hazard domain routing, RGBA mask generation, `tensor_to_base64` PNG serialization, and run accuracy JSON logging.
- **2026-12-14** (`aed1c83`) — Merged `feature/fastapi-backend` into `main` (Mohsin Jilani).

### Training Loop, Dynamic Masked Loss & Evaluation — Abdul Musavir (`feature/training-loop`)
- **2026-12-02** (`9515fdc`) — `feat(train): implement multi-task training loop with dynamic masked loss and AMP`
  - Added `backend/ml/train.py` with `ConcatDataset` joint training, `AdamW`, CUDA AMP (`autocast` + `GradScaler`), weighted CrossEntropy / BCEWithLogits Dynamic Masked Loss, and epoch checkpointing.
- **2026-12-06** (`137ed22`) — `feat(eval): add hazard sensitivity benchmarks, radiometric guardrails, and accuracy reports`
  - Added 11 evaluation, sensitivity, and physical guardrail test scripts (`backend/test_eval.py`, `test_comp.py`, `inspect_burn_vs_trees.py`, `test_fire_optimization.py`, `test_fire_sensitivity.py`, `test_flood_algo.py`, `test_flood_extract.py`, `test_guardrail.py`, `test_perfect_radiometry.py`, `test_perfect_separation.py`, `test_physics_guardrails.py`) plus 50 run evaluation reports under `artifacts/accuracy_reports/`.
- **2026-12-07** (`cb556c8`) — Merged `feature/training-loop` into `main` (Mohsin Jilani).

### Shared Encoder + 3-Head Siamese U-Net — Soban Abbasi (`feature/model-architecture`)
- **2026-11-22** (`8823d71`) — `feat(ml): implement multi-head Siamese U-Net with shared encoder and 3 decoders`
  - Added `backend/ml/model.py` implementing `ConvBlock`, `DecoderBlock`, and `MultiHeadDisasterUNet` (6-channel shared encoder + `damage_head`, `flood_head`, `fire_head`).
- **2026-11-26** (`7104c8f`) — `test(ml): add multi-head domain separation and hazard gating validation scripts`
  - Added `backend/analyze_true_separation.py`, `find_100pct_discriminator.py`, `find_100pct_gating_signature.py`, `test_domain_guardian.py`, `test_domain_id.py`, and `test_hazard_id.py`.
- **2026-11-27** (`267a7dc`) — Merged `feature/model-architecture` into `main` (Mohsin Jilani).

### Multi-Dataset Ingestion & Preprocessing — Mohsin Jilani (`feature/data-pipeline`)
- **2026-11-10** (`be45ec2`) — `chore: initialize Disaster-Management-System repository and gitignore`
  - Initialized repository with `.gitignore` (ignoring `data/`, `artifacts/*.pth`, `*.pt`, `*.ckpt`, caches, virtual environments, `.env`, `.DS_Store`) and skeleton `README.md`.
- **2026-11-14** (`a3a02d3`) — `feat(data): implement multi-hazard dataset loader for xBD, SpaceNet 8, and NASA HLS Zarr`
  - Added `backend/ml/dataset.py` implementing `MultiDisasterDataset` for xBD building damage, SpaceNet 8 WKT flood polygons, NASA HLS Zarr wildfire archives, and legacy formats.
- **2026-11-17** (`c399c9c`) — `test(data): add SpaceNet 8 CSV alignment and radiometric dataset inspection scripts`
  - Added `backend/test_logits.py` and `backend/test_flood_perfect.py`.
- **2026-11-18** (`9dc1080`) — Merged `feature/data-pipeline` into `main` (Mohsin Jilani).
