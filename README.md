# 🥭 AI Based Mango Classification System

**AI Based Mango Classification System** is an end-to-end computer vision web application that identifies **6 major Indian mango varieties** from uploaded photos or live webcam scans using a **two-stage deep learning pipeline**.

---

## 🌟 Supported Mango Varieties
1. **Alphonso (Hapus)** — Ratnagiri / Devgad, Maharashtra & Karnataka
2. **Banganapalli (Baneshan)** — Andhra Pradesh & Telangana
3. **Kesar (Gir Kesar)** — Junagadh, Gujarat
4. **Malgoa (Malgova)** — Tamil Nadu & Karnataka
5. **Mallika** — Hybrid (*Neelum × Dasheri*)
6. **Totapuri (Bangalora)** — South India

---

## 🧠 System Architecture (Two-Stage Pipeline)

1. **Stage 1 — Zero-Shot Region of Interest (ROI) Extraction (`YOLOv8s-Worldv2`):**
   - Automatically detects and crops the mango from cluttered real-world backgrounds (trees, hands, baskets, or web photos) before classification.
2. **Stage 2 — Fine-Grained Variety Classification (`YOLOv11m-cls`):**
   - Custom-trained using **Transfer Learning**, **Domain Adaptation** (combining studio datasets with auto-cropped real-world web images), and **Oversampling with Data Augmentation** (`96.3%` Top-1 validation accuracy).
3. **Full-Stack Web Interface (`FastAPI` + `React / Vite`):**
   - Supports both **Drag-and-Drop Image Upload** and **Real-Time Live Camera Scanning**, displaying the Stage 1 bounding box alongside Top-3 confidence probabilities and variety profiles.

---

## 📂 Repository Structure

```text
├── Aam-Scan-Frontend/          # React + Vite frontend (Upload & Live Camera Scan UI)
├── Backend/
│   ├── app.py                  # FastAPI server exposing POST /predict
│   ├── best7.pt                # Trained YOLOv11m-cls model weights
│   ├── best_v2.pt              # Auto-cropped domain-adapted model weights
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

# Install dependencies (if not already installed)
pip install -r requirements.txt

# Launch FastAPI server
python -m uvicorn Backend.app:app --reload --port 8000
```
The API will be live at `http://127.0.0.1:8000` (interactive docs at `http://127.0.0`).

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
