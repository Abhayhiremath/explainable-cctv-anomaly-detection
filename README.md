# Explainable Real-Time CCTV Anomaly Detection

An end-to-end, explainable, and uncertainty-aware deep learning framework for real-time abnormal human activity detection in CCTV surveillance videos, trained and evaluated on the **UCF-Crime** dataset.

## Key Features
- **Spatio-Temporal Multimodal Architecture:** Combines **MobileNetV3-Large** (`timm`) dual-stream feature extraction (RGB appearance + Motion temporal difference) with an **Adaptive Temporal Transformer** and attention-based frame localization.
- **Multi-Method Explainable AI (XAI):**
  - **Real-Time:** Dual-stream **RGB Grad-CAM**, **Motion Grad-CAM**, **Temporal Importance** curves, and automated plain-English operator reasoning.
  - **On-Demand Deep XAI:** **LIME** superpixel spatial explanations on the peak activity frame and **SHAP** temporal frame-level contributions.
- **Uncertainty-Aware False Alarm Reduction:** Uses **Monte Carlo (MC) Dropout** to quantify prediction uncertainty (std), filtering out low-confidence false alarms and routing borderline clips to Operator Review.
- **Real-Time Edge Inference:** Exported to **ONNX** (`anomaly_model.onnx`), achieving **161.9 FPS** effective throughput (**98.85 ms** per 16-frame clip on CPU).
- **Interactive Streamlit Dashboard:** Supports both **UCF-Crime Test Clips** and live **`.mp4` / `.avi` video uploads**.

## Evaluation Results (UCF-Crime Test Set — 1,339 Clips)

| Metric | Result |
| :--- | :--- |
| **AUC-ROC** | **81.49%** |
| **Accuracy** | **73.71%** |
| **Precision** | **84.04%** |
| **F1-Score** | **68.29%** |
| **False Alarm Rate (FAR)** | **Reduced from 10.59% to 9.71%** (49 borderline clips routed to Operator Review) |
| **CPU Inference Speed (ONNX)** | **161.9 FPS** (98.85 ms / 16-frame clip) |

## Project Structure
```text
explainable-cctv-anomaly-detection/
├── app/
│   └── dashboard.py            # Streamlit live dashboard (Grad-CAM, LIME, SHAP, MC Dropout)
├── configs/                    # Model & training configurations
├── data/
│   └── dataloaders/            # UCFCrimeClipDataset & clip transforms
├── outputs/
│   ├── checkpoints/            # best_model.pt & anomaly_model.onnx
│   ├── demo_videos/            # Clean .mp4 demo clips (Normal & Anomaly)
│   └── logs/                   # ROC curve, confusion matrix, FAR comparison, LIME/SHAP plots
├── src/
│   ├── explainability/         # Grad-CAM & automated reasoning engine
│   └── models/                 # ExplainableAnomalyFramework & AdaptiveTemporalModel
├── training/                   # Training & evaluation scripts
├── generate_lime_shap.py       # Standalone LIME + SHAP report figure generator
├── requirements.txt
└── README.md