---
title: VisionCaption AI
emoji: ✨
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.20.0
app_file: app.py
pinned: false
license: mit
---

# ✨ VisionCaption AI

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-4.30+-FFD21E.svg?style=for-the-badge)](https://huggingface.co/models)
[![Gradio UI](https://img.shields.io/badge/Gradio-6.0+-FF5500.svg?style=for-the-badge&logo=gradio&logoColor=white)](https://gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

> **VisionCaption AI** is a state-of-the-art multimodal vision-language application developed by **Mr. Vatsalya Verma**. It converts local image uploads or web image URLs into detailed scene descriptions, ready-to-post LinkedIn social captions with hashtags, web accessibility (ALT) tags, and dominant color palette analysis.

---

## 🌟 Key Features

- 🧠 **Dual Vision Transformer Models**: Powered by `Salesforce/blip-image-captioning-large` (rich detail & high accuracy) with fallback to `blip-image-captioning-base` (ultra-fast mode).
- 🖼️ **Multi-Source Image Input**: Supports direct file upload, drag-and-drop, clipboard paste, preset sample gallery, and **direct image web URL links**.
- 🎨 **Multi-Style Output Generation**:
  - **📝 Detailed Scene Description**: Rich, descriptive captions with beam search & repetition penalties.
  - **📱 LinkedIn & Social Media Generator**: Formats captions into engaging post layouts with automated hashtags.
  - **♿ Web Accessibility ALT Text**: WCAG-compliant HTML `alt` attribute generator.
  - **📊 Image Metadata & Dominant Palette**: Extracts resolution, aspect ratio, color mode, and hex color swatches.
- 🌠 **Cosmic Starry UI with Meteor Shower**: Dark space aesthetic with dynamic shooting star CSS keyframe animations, glassmorphic card overlays, custom navigation bar, and footer links.
- ⚡ **CPU Optimization**: Downscaled vision encoder processing and `torch.no_grad()` inference mode.

---

## 📁 Repository Structure

```
.
├── app.py                    # Main Gradio Web Application & Inference Pipeline
├── requirements.txt          # Production PyPI Dependencies
├── Dockerfile                # Docker Containerization Setup
├── README.md                 # Project Documentation & HF Spaces Metadata
└── samples/                  # Built-in Preset Test Images
    ├── mountain_lake.png
    └── tech_workspace.png
```

---

## 🚀 Quick Start (Local Setup)

### 1. Clone Repository & Create Virtual Environment
```bash
git clone https://github.com/vatsalyaverma04/VisionCaption-AI.git
cd VisionCaption-AI

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Web Application
```bash
python app.py
```
Open your browser at `http://localhost:7860` to access the interactive studio.

---

## 🌐 Live Hosting on Hugging Face Spaces (Free 24/7 Hosting)

1. Go to [Hugging Face Spaces](https://huggingface.co/spaces) and click **Create new Space**.
2. Name your space (e.g., `vision-caption-ai`).
3. Select **Gradio** as the SDK.
4. Upload `app.py`, `requirements.txt`, `README.md`, and the `samples/` directory.
5. Hugging Face will automatically build and host your app with a public shareable URL!

---

## 👨‍💻 Creator & Links

Designed & Developed by **Mr. Vatsalya Verma**.

- 💼 **LinkedIn**: [connect/vatsalya-verma](https://linkedin.com/in/vatsalya-verma)
- 💻 **GitHub**: [github.com/vatsalyaverma04](https://github.com/vatsalyaverma04)


