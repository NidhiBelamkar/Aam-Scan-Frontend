# 🥭 AI Based Mango Classification System

**AI Based Mango Classification System** is an end-to-end computer vision web application that identifies **6 major Indian mango varieties** from uploaded photos or live webcam scans.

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

- **Classifier:** `best_v2.onnx`, exported from the trained YOLOv11m classification checkpoint, with six classes and a fixed 224×224 input.
- **Runtime:** Native ONNX Runtime using its CPU execution provider; the Render backend does not load PyTorch or Ultralytics.
- **Input processing:** RGB conversion, resize the shortest edge to 224 pixels, center crop to 224×224, then scale pixels to `[0, 1]`.
- **Request safety:** prediction work is serialized in the single Uvicorn worker; each upload is limited to 10 MB, 20 megapixels, 8192 pixels per side, and a 32:1 aspect ratio. Contending requests wait up to 15 seconds, then receive 503 with `Retry-After`.
- **API response:** Top-three variety probabilities. Because this checkpoint is an image classifier rather than an object detector, `annotated_image` is `null`.
- **Frontend:** React/Vite supports image upload and live camera capture and consumes the existing `POST /predict` API.

---

## 📂 Repository Structure

```text
├── Aam-Scan-Frontend/          # React + Vite frontend (Upload & Live Camera Scan UI)
├── Backend/
│   ├── app.py                  # FastAPI server exposing POST /predict
│   ├── best_v2.onnx            # ONNX model used by the production API
│   ├── best7.onnx               # ONNX fallback model
│   ├── best7.pt                # Trained YOLOv11m-cls model weights
│   ├── best_v2.pt              # Auto-cropped domain-adapted model weights
│   ├── convert_to_onnx.py      # CPU export and prediction comparison script
│   ├── requirements-convert.txt # Local conversion dependencies
│   ├── download_more_mangoes.py# Automated multi-query web image scraper
│   ├── prepare_v3_data.py      # Dataset merging, auto-cropping & balancing script
│   ├── retrain_model.py        # Model training & hyperparameter configuration
│   └── generate_paper_metrics.py# Evaluation script generating graphs & CSV metrics
├── Paper_Results/              # Confusion matrix, accuracy/loss curves & metrics summary
├── requirements.txt            # Python backend dependencies
├── README.md
└── .gitignore
```

---

## 🚀 How to Run Locally

### 1. Start the FastAPI Backend (`Port 8000`)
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

### Convert or regenerate the models (optional, local only)

The production backend does not need the conversion packages. If either ONNX model is missing or needs regeneration:

```bash
pip install -r Backend/requirements-convert.txt
python Backend/convert_to_onnx.py
```

### 2. Start the React Frontend (`Port 5173`)
Open a **second terminal** and run:
```bash
cd Aam-Scan-Frontend
npm install
npm run dev -- --host 127.0.0.1
```
Open **`http://127.0.0.1:5173`** in your browser to upload or scan a mango!

---

## 📊 Evaluation & Results (`Paper_Results/`)
All training curves (`training_line_graph.png`, `accuracy_line_graph.png`, `loss_line_graph.png`), the multi-class **`confusion_matrix.png`**, and detailed per-class metrics (`metrics_summary.csv`) are included in the **`Paper_Results/`** directory for academic and research reference.

## Free Deployment

### Render backend

Create a free Web Service from this repository with the repository root as its root directory:

- **Build command:** `pip install -r requirements.txt`
- **Start command:** `uvicorn Backend.app:app --host 0.0.0.0 --port $PORT`
- Ensure `Backend/best_v2.onnx` and `Backend/best7.onnx` are included in the deployed repository. The original `.pt` files are not used by the runtime.

After deployment, check `https://<your-render-service>.onrender.com/health` and `/docs`.

### Vercel frontend

In the Vercel project settings, set the build environment variable `VITE_API_URL` to the backend origin, for example `https://<your-render-service>.onrender.com` (without a trailing path), then redeploy the frontend. The backend allows cross-origin requests for the existing frontend.
