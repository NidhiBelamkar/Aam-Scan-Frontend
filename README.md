# 🥭 AI Based Mango Classification System

**AI Based Mango Classification System** is an end-to-end computer vision web application that identifies **6 major Indian mango varieties** from uploaded photos.

---

## 🌟 Supported Mango Varieties
1. **Alphonso (Hapus)** — Ratnagiri / Devgad, Maharashtra & Karnataka
2. **Banganapalli (Baneshan)** — Andhra Pradesh & Telangana
3. **Kesar (Gir Kesar)** — Junagadh, Gujarat
4. **Malgoa (Malgova)** — Tamil Nadu & Karnataka
5. **Mallika** — Hybrid (*Neelum × Dasheri*)
6. **Totapuri (Bangalora)** — South India

---

## Inference Architecture

- **Stage 1:** `Backend/mango_presence.onnx`, a MobileNetV3-Small binary classifier trained to distinguish mango from non-mango images. Its acceptance threshold maximizes validation recall subject to a 1% maximum validation false-acceptance rate, then is stored with calibration metrics in ONNX metadata.
- **Stage 2:** `best_v2.onnx`, the existing six-variety YOLOv11m classifier. It runs only when the presence gate accepts the image; both models receive the original image, with model-specific preprocessing.
- **Runtime:** Native ONNX Runtime using the CPU execution provider. PyTorch and TorchVision are training-only dependencies and are not imported by the production API.
- **Input processing:** Both models use fixed 224×224 tensors. The variety classifier retains its existing RGB, shortest-edge resize, center-crop and `[0, 1]` scaling behavior. The presence model uses MobileNetV3 ImageNet normalization.
- **Request safety:** prediction work is serialized in the single Uvicorn worker; each upload is limited to 10 MB, 20 megapixels, 8192 pixels per side, and a 32:1 aspect ratio. Contending requests wait up to 15 seconds, then receive 503 with `Retry-After`.
- **API response:** Accepted images retain the existing top-three variety response. Rejected or uncertain images return `detected: false`, an empty `predictions` array, a null `annotated_image` and a user-facing message. `/health` reports both required models.
- **Frontend:** React/Vite supports image upload and consumes the existing `POST /predict` API. Camera capture and camera permission access are not part of the site.

---

## 📂 Repository Structure

```text
├── Aam-Scan-Frontend/          # React + Vite frontend (image upload UI)
├── Backend/
│   ├── app.py                  # FastAPI server exposing POST /predict
│   ├── mango_presence_model.py # Lightweight preprocessing and training model definition
│   ├── prepare_mango_presence_data.py # Licensed negatives, synthetic samples and clean splits
│   ├── train_mango_presence.py # Training-only MobileNetV3-Small trainer
│   ├── prepare_mango_hard_negatives.py # Licensed hard negatives and separate challenge set
│   ├── export_mango_presence_onnx.py # ONNX export and validation-threshold calibration
│   ├── evaluate_mango_presence.py # Held-out gate and variety-classifier evaluation
│   ├── compare_mango_presence_models.py # Baseline/candidate and challenge-set comparison
│   ├── benchmark_mango_presence.py # Concurrent upload and local RSS stress measurement
│   ├── mango_presence.onnx     # Calibrated binary validator (generated locally)
│   ├── best_v2.onnx            # ONNX model used by the production API
│   ├── best7.onnx               # ONNX fallback model
│   ├── convert_to_onnx.py      # CPU export and prediction comparison script
│   ├── requirements-convert.txt # Local conversion dependencies
│   ├── download_more_mangoes.py# Automated multi-query web image scraper
│   ├── prepare_v3_data.py      # Dataset merging, auto-cropping & balancing script
│   ├── retrain_model.py        # Model training & hyperparameter configuration
│   └── generate_paper_metrics.py# Evaluation script generating graphs & CSV metrics
├── Paper_Results/              # Confusion matrix, accuracy/loss curves & metrics summary
├── requirements.txt            # Python backend dependencies
├── requirements-training.txt   # Separate training, evaluation and test dependencies
├── README.md
└── .gitignore
```

---

## 🚀 How to Run Locally

### 1. Prepare the required presence model

The backend now intentionally fails closed unless `Backend/mango_presence.onnx` has been prepared, calibrated and exported. Follow the dataset/training steps in [Prepare data, train and export the presence model](#prepare-data-train-and-export-the-presence-model-local-only) before starting the API.

### 2. Start the FastAPI Backend (`Port 8000`)
Open a terminal in the root project folder:
```bash
# Activate virtual environment (Windows)
.\.venv\Scripts\Activate.ps1

# Install production runtime dependencies
pip install -r requirements.txt

# Launch FastAPI server
python -m uvicorn Backend.app:app --reload --host 0.0.0.0 --port 8000
```
The API will be live at `http://127.0.0.1:8000`; health and interactive docs are at `/health` and `/docs`.

### Prepare, fine-tune and compare the presence model (local only)

The training environment downloads licensed fruit images and official Open Images V7 challenge metadata. The current MobileNetV3-Small checkpoint is fine-tuned; the existing YOLO variety classifier is not changed. This does not use a paid API or hosted inference service.

```bash
pip install -r requirements.txt -r requirements-training.txt
python Backend/prepare_mango_hard_negatives.py --workers 8
python Backend/train_mango_presence.py --dataset Datasets/mango_presence_hard_v1 --initial-checkpoint Backend/runs/mango_presence/best.pt --checkpoint-output Backend/runs/mango_presence/hard_v1/best.pt --epochs 10 --learning-rate 0.0001
python Backend/export_mango_presence_onnx.py --checkpoint Backend/runs/mango_presence/hard_v1/best.pt --dataset Datasets/mango_presence_hard_v1 --output Backend/runs/mango_presence/hard_v1/candidate.onnx
python Backend/compare_mango_presence_models.py --candidate Backend/runs/mango_presence/hard_v1/candidate.onnx
```

The hard-negative preparation script leaves `Datasets/mango_presence_v2/test` untouched and does not copy it into the new training or validation splits. It adds licensed peach, papaya, nectarine, apricot, apple, avocado, lemon and other similar fruits from [Fruits-360](https://github.com/fruits-360/fruits-360-100x100) (CC BY-SA 4.0; preserve attribution and share-alike terms), adds generated coloured sheets/artificial mango-shaped objects, and selects real-image challenge negatives from the separate Open Images V7 test split (CC BY 2.0). `manifest.csv`, source attribution CSVs and `preparation_report.json` record provenance, labels and deduplication. The Fruits-360 images are small, isolated 100×100 fruit images on pale backgrounds; they supplement rather than replace realistic mobile photographs. Open Images category labels are human-verified positive labels, but missing a Mango-positive label does not prove that a photo contains no mango, so challenge-set results are reported with this caveat. Official sources: [Open Images V7 downloads and annotations](https://storage.googleapis.com/openimages/web/download_v7.html), [Open Images V7 license](https://docs.voxel51.com/dataset_zoo/datasets/open_images_v7.html), and [Fruits-360 license](https://github.com/fruits-360/fruits-360-100x100/blob/main/LICENSE).

Training augments for low light, brightness/contrast/color shifts, shadows, moderate blur, sharpness and geometry. The data-preparation pass scores newly collected training negatives with the current ONNX validator and marks accepted/high-scoring samples for extra sampling during fine-tuning. The new validation split is used for threshold calibration only. The original held-out set and separate challenge set are used only for evaluation. Keep `Datasets/mango_presence_hard_v1/` local; dataset and checkpoints are excluded from Git.

The original prepared split contains train 2,488 mango + 2,488 non-mango; validation 439 + 439; and the untouched held-out test 680 + 680. The hard-negative dataset has its own new training/validation additions and independent challenge images; actual final counts are in its preparation report.

The default test set combines the existing six-variety mango test images with a held-out, balanced negative set. The evaluator reports the confusion matrix, precision, recall, F1, false acceptance/rejection rates, category-level false accepts, unchanged variety-classifier accuracy, inference latency, process RSS and model sizes. The stress script exercises concurrent requests containing a 20-megapixel image at the maximum permitted upload size. Measurements from this Windows host are not a substitute for measuring a deployed Render container.

`Backend/mango_presence.onnx` is required at runtime. Export candidate models into ignored `Backend/runs/` paths first. Do not replace the current validator unless the untouched test and independent challenge comparison shows no overall regression; preserve the current model in `Backend/runs/` before promotion. Do not deploy unless the ONNX artifact exists, `/health` reports both models ready, evaluation has completed and memory is acceptable.

### Regenerate the existing variety classifier (optional, local only)

The binary presence gate does not modify `best_v2.onnx` or `best7.onnx`. To export those classifiers, use the existing conversion requirements and script:

```bash
pip install -r Backend/requirements-convert.txt
python Backend/convert_to_onnx.py
```

### 3. Start the React Frontend (`Port 5173`)
Open a **second terminal** and run:
```bash
cd Aam-Scan-Frontend
npm install
npm run dev -- --host 127.0.0.1
```
Open **`http://127.0.0.1:5173`** in your browser to upload a mango image.

---

## 📊 Evaluation & Results (`Paper_Results/`)
All training curves (`training_line_graph.png`, `accuracy_line_graph.png`, `loss_line_graph.png`), the multi-class **`confusion_matrix.png`**, and detailed per-class metrics (`metrics_summary.csv`) are included in the **`Paper_Results/`** directory for academic and research reference.

## Free Deployment

Run the backend tests and the local evaluation/memory scripts first. The training dataset and source photographs are ignored by Git; the exported presence model and its attribution/evaluation reports must be retained for reproducibility. Do not deploy until the ONNX file exists and the measured peak RAM is below the available Render limit.

### GitHub

1. Review the source changes and retained `Backend/mango_presence.onnx` locally.
2. Keep `Backend/best7.pt` and `Backend/best_v2.pt` tracked and unchanged. They are original project artifacts; the production inference path uses ONNX and does not load these checkpoints.
3. Keep datasets, candidate checkpoints, caches, virtual environments and backups out of commits. The `.gitignore` rules exclude those generated/local-only files.
4. Use `mango-validation-testing` for the controlled Linux verification. Its GitHub Actions workflow runs on a push to that branch and can also be started manually. Do not merge it into `main` or deploy without explicit approval.

### Render backend

1. Create or update the existing Render Web Service from this repository; keep its current service URL and use the repository root as its root directory.
2. Set:

- **Build command:** `pip install -r requirements.txt`
- **Start command:** `uvicorn Backend.app:app --host 0.0.0.0 --port $PORT`
3. Ensure `Backend/mango_presence.onnx` and `Backend/best_v2.onnx` (or its existing `best7.onnx` fallback) are in the deployed source. PyTorch checkpoints and training dependencies are not used by the runtime.
4. Deploy only after explicit approval, then verify `/health` lists both `mango_presence` and `variety_classifier` as ready. If the gate artifact is missing or invalid, readiness returns 503 and predictions fail closed.

After deployment, check `https://ai-based-mango-classification-system.onrender.com/health` and `/docs`.

### Vercel frontend

1. Keep the existing `Aam-Scan-Frontend` project root and Vercel domain.
2. In Vercel project settings, set the build environment variable `VITE_API_URL` to `https://ai-based-mango-classification-system.onrender.com` (no trailing path).
3. Deploy only after explicit approval, then test image upload against the deployed API. The backend allows cross-origin requests.

### Presence-model evaluation status

The existing variety-only model can produce a six-class result for any image because its output layer has no non-mango class. The new stage blocks variety inference unless the binary model's validation-calibrated mango score reaches its threshold. Its operating point is selected using a 1% validation false-acceptance constraint; the held-out test false-acceptance rate must still be reviewed and can be higher. Dataset and evaluation results must be generated locally with the commands above; do not infer performance from the existing variety-classification metrics.

### Hard-negative fine-tuning comparison

The original held-out set (680 mango, 680 non-mango) was not used for training or threshold calibration. The added data used 526 Fruits-360 train and 145 validation images after SHA-256/pHash filtering, plus generated coloured-sheet/artificial-fruit negatives. Baseline mining scored 552 new training negatives and marked 249 high-scoring samples for extra sampling. The separate challenge set contains 276 Open Images V7 test images and 100 generated images. Only 18 of the 276 Open Images challenge images have an explicit human-verified Mango-absent label; the remaining category-labelled images are hard-negative candidates, not proven mango-free.

| Held-out result | Current baseline (retained) | Fine-tuned candidate |
|---|---:|---:|
| Calibrated threshold | 0.94217807 | 0.73661721 |
| Confusion matrix (rows=true, columns=predicted) | `[[647, 33], [5, 675]]` | `[[671, 9], [10, 670]]` |
| Precision | 99.23% | 98.53% |
| Recall | 95.15% | 98.68% |
| F1 | 97.15% | 98.60% |
| Non-mango false acceptance | 0.74% (5/680) | 1.47% (10/680) |
| Real Open Images validation-source FAR | 1.23% (5/408) | 2.45% (10/408) |
| Valid-mango false rejection | 4.85% | 1.32% |

On the 1,023-sample validation split, the candidate reached 98.90% precision, 97.19% recall, 98.04% F1 and 0.89% false acceptance (5/560). It meets the validation recall/FAR targets but misses the 99% precision target. The candidate improved mango recall/F1 and low-light/blur rejection (from 14.85% to 2.35%, and 8.38% to 3.68%), but increased held-out false acceptance and did not reduce challenge-set false accepts of real Open Images images (11/276 baseline vs 36/276 candidate; only 18 labels explicitly verify mango absence). This safety tradeoff is not an overall improvement for the intended mango-only gate, so the candidate was not promoted. `Backend/mango_presence.onnx` remains the original validator; a hash-verified copy and candidate files are local-only under ignored `Backend/runs/`.

The unchanged variety classifier was correct on 536/680 mango test images (78.82%). With the retained gate, it classified 525/647 accepted mango images correctly (81.14%); counting rejected mangoes as end-to-end misses gives 525/680 (77.21%). On the same Windows CPU comparison, gate inference p50/p95 was 2.94/4.10 ms for the baseline and 3.02/4.03 ms for the candidate (ONNX execution time only). Existing baseline full two-stage p50/p95 was 51.04/54.48 ms for accepted images.

The baseline presence model was 6,090,102 bytes when evaluated; its current artifact is 6,090,052 bytes after replacing a machine-specific calibration-data path in ONNX metadata. Its graph, weights, threshold, calibration metrics and sample inference output were verified unchanged. The unpromoted candidate was 6,090,107 bytes; the existing variety model is 41,456,132 bytes. After the upload-memory change, a Windows stress run loaded both runtime models and sent three concurrent 10 MiB uploads (20 megapixels each): all returned HTTP 200, with 147.2 MiB RSS after model load and a 210.4 MiB sampled peak. This Windows result is supplementary; the Linux container measurement below is the deployment verification.

#### Linux memory verification

`.github/workflows/mango-validation-linux.yml` runs on every push to `mango-validation-testing` (so the first branch push triggers it without relying on `workflow_dispatch`) and supports manual runs. The `ubuntu-latest` runner first runs the complete backend tests and frontend lint/build. It then builds `Backend/Dockerfile.linux-verification`, which installs only the production requirements. The runner-side HTTP load generator uses `httpx`, NumPy and Pillow to send traffic from outside the constrained container; training dependencies and datasets are not included in that container.

The Docker test starts one Uvicorn worker, confirms `/health` reports both ONNX models ready, verifies a tracked mango fixture and a yellow-sheet rejection, then sends three concurrent uploads at the 10 MiB / 20-megapixel limits from the runner. The harness reads cgroup v2 `memory.max`, `memory.current`, and `memory.peak` from the backend container. Docker is configured with `--memory=512m --memory-swap=512m`; verification fails if that limit is not present, any tested response is invalid, or peak container memory reaches 400 MiB. The checkout is mounted read-only and the JSON measurement is written to the runner's temporary directory. This is a Linux Docker measurement, not a guarantee of identical memory use on Render.

The first Linux attempt was OOM-killed during the maximum-upload burst. A second attempt completed every request but peaked at 405.67 MiB, slightly above target. To address this, high-resolution images are reduced to a 512-pixel working side before RGB conversion, and `/predict` requests are serialized before multipart parsing while the existing inference lock remains in place. The final successful run, [GitHub Actions run 3](https://github.com/NidhiBelamkar/Aam-Scan-Frontend/actions/runs/48032018302), measured a cgroup limit of 512 MiB, swap limit 0, current memory 162.78 MiB and peak memory 207.06 MiB. Health, valid mango, rejection, and all three concurrent maximum uploads returned HTTP 200. The valid mango request took 76.48 ms; the yellow-sheet rejection took 5.95 ms; maximum-upload latencies were 50.30, 98.79, and 153.77 ms (p50 98.79 ms, p95 148.27 ms). Render-specific memory remains unmeasured.

The backend tests cover inference ordering/rejection, readiness for both models, corrupt/oversized uploads, contention, large-image downsampling and hard-negative sampling/deduplication. The frontend rejection flow was browser-tested after a previous prediction and cleared both the prior variety/confidence and showed the required warning. Camera access has been removed. Multi-mango and comprehensive real low-light/mobile-photo coverage remain limitations. Detailed model-comparison outputs are in `Paper_Results/mango_presence_hardnegative_comparison.json` and `Paper_Results/mango_presence_hardnegative_stress.json`. Only the `mango-validation-testing` branch was pushed for verification; it was not merged, and no Render or Vercel deployment or production configuration change was made.
