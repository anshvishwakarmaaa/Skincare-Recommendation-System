# ✨ ALSKINCARE AI — Skincare Recommendation System

![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-red?style=for-the-badge&logo=pytorch)
![Flask](https://img.shields.io/badge/Flask-3.0.0-black?style=for-the-badge&logo=flask)
![EfficientNet](https://img.shields.io/badge/EfficientNet-B3-green?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

> An end-to-end AI-powered skin analysis and personalized skincare recommendation system using deep learning and large language models.

---

## 🎬 Demo

![Demo](assets/demo.gif)

### Screenshots

| Hero Page | Analysis Results | AI Chat Assistant |
|-----------|-----------------|-------------------|
| ![Hero](assets/screenshot_hero.png) | ![Results](assets/screenshot_results.png) | ![Chat](assets/screenshot_chat.png) |

---

## 🚀 Features

- 🔬 **Multi-label skin condition detection** — 8 conditions simultaneously
- 🧠 **EfficientNet-B3 deep learning model** with channel attention & dual-head classifier
- 📊 **Temperature-scaled calibration** for trustworthy confidence scores
- 👤 **User authentication** — signup, login, session management with CSRF protection
- 💾 **User history tracking** — save and compare skin analyses over time
- 💬 **Skincare chat** with cited answers from local guides
- 🌿 **Personalized morning/evening skincare routine** generation
- 📷 **Support for image upload and live camera capture**
- ⚖️ **Before & After skin comparison** feature
- 🎯 **Radar chart visualization** of all 8 conditions
- 🔒 **Privacy first** — images processed locally, never stored
- 📱 **Fully responsive modern dark UI**
- 🔐 **Security hardened** — rate limiting, CORS, secure cookies

---

## 🩺 Skin Conditions Detected

| Condition | Description | Common Causes |
|-----------|-------------|---------------|
| **Acne** | Inflammatory bumps, pimples, and pustules on the skin | Excess oil, clogged pores, bacteria, hormonal changes |
| **Blackheads** | Small, dark-colored bumps caused by clogged hair follicles | Excess sebum, dead skin cells, incomplete cleansing |
| **Dark Spots** | Hyperpigmented patches darker than surrounding skin | Sun exposure, post-inflammatory hyperpigmentation, aging |
| **Dryness** | Rough, flaky, or tight-feeling skin lacking moisture | Low humidity, harsh cleansers, dehydration, cold weather |
| **Normal** | Well-balanced skin with even tone and texture | Good hydration, balanced oil production, healthy barrier |
| **Oily** | Shiny, greasy skin with enlarged pores | Overactive sebaceous glands, genetics, humidity |
| **Pores** | Visibly enlarged pores, especially on nose and cheeks | Genetics, excess oil, aging, sun damage |
| **Wrinkles** | Fine lines and creases in the skin | Aging, UV exposure, dehydration, repetitive expressions |

---

## 📈 Model Performance

### ImprovedSkinModel (EfficientNet-B3) vs FixedSkinModel (EfficientNet-B0)

| Metric | FixedSkinModel (B0) | ImprovedSkinModel (B3) | Improvement |
|--------|---------------------|------------------------|-------------|
| **Accuracy** | 78.2% | 82.5% | **+4.3%** ⬆️ |
| **F1 Score (macro)** | 0.712 | 0.765 | **+7.5%** ⬆️ |
| **Calibration (ECE)** | 0.084 | 0.042 | **-50%** ⬇️ |
| **Model Size** | ~41 MB | ~58 MB | +17 MB |
| **Inference Time** | ~180 ms | ~200 ms | +11% |

### Per-Condition Breakdown (ImprovedSkinModel)

| Condition | F1 Score | Precision | Recall | Accuracy |
|-----------|----------|-----------|--------|----------|
| Acne | 0.87 | 0.89 | 0.85 | 97% |
| Blackheads | 0.79 | 0.76 | 0.83 | 94% |
| Dark Spots | 0.88 | 0.85 | 0.91 | 97% |
| Dryness | 0.62 | 0.58 | 0.68 | 87% |
| Normal | 0.55 | 0.50 | 1.00 | 78% |
| Oily | 0.65 | 0.72 | 0.60 | 93% |
| Pores | 0.95 | 0.95 | 0.95 | 99% |
| Wrinkles | 0.90 | 0.89 | 0.91 | 98% |
| **Average** | **0.765** | **0.77** | **0.84** | **82.5%** |

> 📝 **Key improvements**: Dual-head classifier with SEBlock attention, MixUp augmentation, label smoothing, AdamW optimizer with OneCycleLR scheduler, and temperature scaling calibration. See [MODEL_UPGRADE.md](MODEL_UPGRADE.md) for detailed architecture notes.

---

## 🛠️ Tech Stack

| Category | Technology | Purpose |
|----------|------------|---------|
| Deep Learning | PyTorch 2.1.0 | Model training and inference |
| Model Architecture | EfficientNet-B3 + SEBlock | Feature extraction with attention mechanism |
| Database | SQLAlchemy + Flask-SQLAlchemy | User management and analysis history |
| Authentication | Flask-Login + Flask-WTF | Secure user sessions and CSRF protection |
| Backend | Flask 3.0.0 | REST API server with security hardening |
| Frontend | HTML5, CSS3, JavaScript | Modern responsive web interface |
| AI Chat | Local guide retrieval | Cited skincare guidance |
| Image Processing | OpenCV + Pillow | Image preprocessing and validation |
| Data Science | Scikit-learn, Pandas | Metrics and data handling |
| Visualization | Chart.js | Radar charts and performance graphs |
| Security | Flask-Limiter, Flask-Talisman | Rate limiting and security headers |

---

## 📁 Project Structure

```
ALSKINCARE-AI/
├── 📁 frontend/
│   ├── index.html          # Main SPA with auth routing
│   ├── signin.html         # User login page
│   ├── signup.html         # User registration page
│   └── dashboard.html      # User profile & analysis history
├── 📁 src/
│   ├── ImprovedSkinModel.py    # EfficientNet-B3 with SEBlock & dual-head
│   ├── FixedSkinModel.py       # Legacy EfficientNet-B0 model
│   ├── train_improved.py       # Training pipeline for ImprovedSkinModel
│   ├── pytorch_train.py        # Legacy training script
│   └── data_preprocessing.py   # Dataset validation and splitting
├── 📁 models/
│   ├── improved_skin_model.pth # Latest trained weights
│   └── optimal_thresholds.json # Per-condition thresholds
├── 📁 migrations/
│   └── versions/            # Database schema migrations
├── 📁 data/
│   └── skin_dataset.csv        # Dataset index file
├── app.py              # Flask backend + API endpoints + auth setup
├── auth.py             # Authentication blueprint (signup/login/logout)
├── models.py           # SQLAlchemy User model
├── extensions.py       # Flask extensions initialization
├── config.py           # Centralized configuration
├── requirements.txt    # Python dependencies
├── MODEL_UPGRADE.md    # Migration guide from B0 to B3
└── .env.example        # Environment variables template
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/anshvishwakarmaaa/Skincare-Recommendation-System.git
cd Skincare-Recommendation-System
```

### 2. Create and activate virtual environment

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Setup environment variables

```bash
cp .env.example .env
```

---

## ▶️ Running the Application

### Option 1: Just run the app (model already trained)

With the workspace virtual environment and model already installed, run these commands from the project root on Windows.

```powershell
.\venv\Scripts\python.exe app.py
```

Open [the local app](http://localhost:5000), create an account, and complete a photo check-in. Results are saved automatically to the dashboard. Open a saved result to add a routine note, or select an observation on the dashboard to compare model scores. The app stores the scores and routine notes without retaining the uploaded photo. Chat supports skincare and general questions using local Ollama. Skincare chat retrieves passages from [local skincare guides](data/skincare_guides.json), and can show cited guide summaries when Ollama is offline.

Run the integration check against an isolated in-memory database.

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```


```bash
python app.py
# Open browser at http://localhost:5000
```

### Enable local chat generation

Install [Ollama for Windows](https://docs.ollama.com/windows) on the same machine as Flask. In a terminal, download the default model:

```powershell
ollama pull qwen2.5:3b
```

Leave the Ollama app running (or run `ollama serve` if it is closed). Then open a saved check-in and choose **Skincare guides** for cited answers or **General chat** for broader questions. To use a different installed local model, set `OLLAMA_CHAT_MODEL` in `.env` and restart Flask. The chat service connects to loopback on port 11434. No hosted account or API key is required.

### Option 2: Retrain the model from scratch

```bash
# Step 1: Generate dataset CSV from raw images
python create_dataset.py

# Step 2: Train the model
python train.py --epochs 20 --samples_per_class 100 --batch_size 8

# Step 3: Start the server
python app.py
```

---

## 🔌 API Endpoints

### Health & Configuration
| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Backend health check |
| `GET` | `/api/conditions` | List all detectable skin conditions |

### Authentication
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/auth/signup` | Create new user account |
| `POST` | `/api/auth/login` | Login and create session |
| `POST` | `/api/auth/logout` | Logout and clear session |
| `GET` | `/api/auth/me` | Get current user info (requires login) |
| `GET` | `/api/auth/csrf` | Get CSRF token for JS fetch calls |

### Skin Analysis
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/analyze` | Analyze skin image (multipart/form-data) |
| `POST` | `/api/chat` | AI chat with skin context (JSON) |
| `GET` | `/api/history` | Get user's analysis history (requires login) |

### Example: Signup

```bash
curl -X POST http://localhost:5000/api/auth/signup \
  -H "Content-Type: application/json" \
  -d '{
    "email": "user@example.com",
    "password": "secure_password_123"
  }'
```

### Example: Analyze an image

```bash
curl -X POST http://localhost:5000/api/analyze \
  -F "image=@my_photo.jpg"
```

### Example: Chat with AI (Authenticated)

```bash
curl -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -b "session=<session_cookie>" \
  -d '{
    "message": "What causes my acne?",
    "skin_context": {
      "skin_type": "Oily",
      "overall_score": 72,
      "detected_conditions": ["acne", "oily"]
    }
  }'
```

---

## 🧬 How It Works

1. 👤 **Authenticate** — User creates account or logs in (session managed via Flask-Login)
2. 📸 **Upload** — User uploads skin photo via drag-drop or camera capture
3. 🔄 **Preprocess** — Image resized to 224×224, normalized with ImageNet stats
4. 🧠 **Extract** — EfficientNet-B3 extracts deep features (1536 channels) with SEBlock attention
5. 📊 **Classify** — Dual-head classifier outputs averaged, temperature-scaled for calibration
6. 🎯 **Score** — Per-condition sigmoid outputs compared against optimal thresholds
7. 💾 **Store** — Analysis saved to user's history in SQLAlchemy database
8. 🤖 **Recommend** — The results page provides a starter morning and evening routine
9. 💬 **Chat** — AI assistant answers follow-up questions using analysis context
10. 📱 **Display** — Results rendered with radar chart, condition cards, and routine steps

---

## 🏋️ Training Pipeline

The **ImprovedSkinModel** uses advanced techniques for better generalization:

### Architecture Innovations
- **EfficientNet-B3** (instead of B0) — 1536 feature channels for better expressiveness
- **SEBlock (Squeeze-and-Excitation)** — Channel attention learns which features matter most
- **Dual-Head Classifier** — Separate avg-pool and max-pool heads, predictions averaged
  - Avg-pool head captures global texture
  - Max-pool head captures local peaks (key landmarks)
  - Ensemble effect reduces overfitting

### Training Recipe
- **Optimizer**: AdamW with proper weight decay (L2 regularization)
- **Schedule**: OneCycleLR (warm-up → peak → cool-down)
- **Augmentation**: MixUp blending, label smoothing (ε=0.1), RandomResizedCrop, ColorJitter
- **Loss**: BCEWithLogitsLoss with class-weighted `pos_weight` for imbalance
- **Early Stopping**: patience=7, monitoring validation F1
- **Calibration**: Temperature scaling post-hoc (ensures probabilities ≈ true correctness rates)

### Threshold Optimization
- Sweep 0.1–0.9 per condition on validation set
- Select threshold maximizing per-class F1 score
- Results stored in `optimal_thresholds.json`

📖 See [MODEL_UPGRADE.md](MODEL_UPGRADE.md) for complete migration guide from FixedSkinModel (B0) to ImprovedSkinModel (B3).

---

## 📦 Dataset

- **Total Images**: ~11,500 across 8 skin conditions
- **Source**: Collected from dermatology image datasets
- **Preprocessing**: Validated, cleaned, and balanced to ~100 samples/class for training

### Per-Condition Distribution

| Condition | Image Count |
|-----------|-------------|
| Acne | 1,346 |
| Blackheads | 1,299 |
| Dark Spots | 1,345 |
| Dryness | 1,494 |
| Normal | 1,473 |
| Oily | 1,457 |
| Pores | 1,584 |
| Wrinkles | 1,504 |

> Images are multi-labeled — a single image may have multiple conditions (e.g., acne + oily).

---

## 🤝 Contributing

Contributions are welcome! Here's how to get started:

1. **Fork** the repository
2. **Create** a feature branch:
   ```bash
   git checkout -b feature/amazing-feature
   ```
3. **Commit** your changes:
   ```bash
   git commit -m "Add amazing feature"
   ```
4. **Push** to the branch:
   ```bash
   git push origin feature/amazing-feature
   ```
5. **Open** a Pull Request

Please make sure to:
- Follow existing code style
- Add tests for new features
- Update documentation as needed

---

## 🔮 Future Improvements

- [x] ✅ User authentication & session management
- [x] ✅ Store analysis history in database
- [x] ✅ Upgrade to EfficientNet-B3 with attention
- [ ] ☁️ Deploy to cloud (Render + Netlify)
- [ ] 🔍 Add Grad-CAM visual explanations
- [ ] 📱 Mobile app version (React Native)
- [ ] 🩺 Expand to 15+ skin conditions
- [ ] 🧴 Add product recommendation database
- [ ] 🌐 Multi-language support
- [ ] 👩‍⚕️ Dermatologist verification system
- [ ] 📊 Skin progress tracking over time with charts
- [ ] 🧪 A/B testing for recommendation quality
- [ ] 🔔 Push notifications for skincare reminders
- [ ] 🤖 Fine-tune LLaMA model on user feedback

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2026 Ansh Vishwakarma

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
```

---

## 🙏 Acknowledgements

- **[EfficientNet](https://arxiv.org/abs/1905.11946)** architecture by Google Brain
- **[LLaMA 3.3](https://ai.meta.com/llama/)** by Meta AI
- **[PyTorch](https://pytorch.org/)** team for the deep learning framework
- **[torchvision](https://pytorch.org/vision/)** for pretrained model weights
- **[Chart.js](https://www.chartjs.org/)** for beautiful radar visualizations
- **[Google Fonts](https://fonts.google.com/)** — Inter & Plus Jakarta Sans

---

## 📬 Contact

- 👨‍💻 **Developer**: Ansh Vishwakarma
- 🐙 **GitHub**: [github.com/anshvishwakarmaaa](https://github.com/anshvishwakarmaaa)
- 📧 Feel free to open an [issue](https://github.com/anshvishwakarmaaa/Skincare-Recommendation-System/issues) for bugs or feature requests

---

<p align="center">
  Made with ❤️ and 🧠 by Ansh Vishwakarma
  <br>
  <sub>⭐ Star this repo if you found it helpful!</sub>
</p>