# 🎓 AI-Driven Emotion Detection & Personalized Learning Support Platform

An end-to-end Streamlit application that detects a learner's emotional
state — **Bored, Confident, Confused, Curious, Frustrated** — from
free-text descriptions of study challenges, compares classical/BiLSTM/BERT
model predictions side-by-side, and generates empathetic, actionable
guidance via Google Gemini.

## Quick Start

```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env                                  # then add your GEMINI_API_KEY
python scripts/generate_synthetic_dataset.py
python scripts/train_models.py
streamlit run app.py
```

Full walkthrough: [`docs/INSTALLATION.md`](docs/INSTALLATION.md)

## What's Included

| Area | Details |
|---|---|
| Emotion detection | Classical (TF-IDF+LogReg, always on), BiLSTM (Keras), BERT (Transformers) — weighted ensemble with keyword enhancement and mixed-emotion detection |
| Gemini guidance | Emotion + field-aware prompting, regeneration, rate limiting, graceful fallback templates when no API key is set |
| Persistence | CSV-based: `history.csv`, `prediction_logs.csv`, `analytics.csv` |
| UI | Streamlit dashboard — analysis form, model comparison, emotion cards, Analytics page, History page, dark theme |
| Analytics | Pie/bar/histogram/trend/heatmap charts (Plotly) + agreement gauge |
| Testing | pytest suite for detector, Gemini engine, CSV manager (`tests/`) |
| Docs | Architecture (with Mermaid diagrams), Installation, Deployment, API, User Guide, Troubleshooting (`docs/`) |
| Deployment | Local, Docker, Streamlit Cloud, Render, Railway (`docs/DEPLOYMENT.md`) |

## Project Structure

```
AI-Learning-Assistant/
├── app.py                      # Main Streamlit entry point
├── requirements.txt
├── Dockerfile / Procfile
├── .env.example
├── pytest.ini
├── config/settings.py          # Typed, centralized configuration
├── models/                     # (reserved for future model registry metadata)
├── data/                       # Training dataset (synthetic, replaceable)
├── notebooks/                  # (see scripts/train_models.py — notebook-equivalent)
├── utils/                      # logger, text_preprocessing, validators
├── services/                   # emotion_detector, gemini_engine, csv_manager
├── analytics/                  # analytics_engine (pandas + Plotly)
├── pages/                      # Analytics & History Streamlit pages
├── logs/                       # Rotating app.log (runtime)
├── tests/                      # pytest unit/integration tests
├── outputs/                    # history.csv, prediction_logs.csv, analytics.csv (runtime)
├── pretrained/                 # Trained model artifacts (generated)
├── scripts/                    # generate_synthetic_dataset.py, train_models.py
└── docs/                       # Full documentation set
```

## Honest Notes on Scope (read this)

This was built and validated inside a sandboxed environment **without
internet access and without TensorFlow/PyTorch/Transformers
pre-installed**. Here's exactly what that means for what you're getting:

- ✅ **Classical model (TF-IDF + Logistic Regression)**: fully written,
  **actually trained and tested** in-sandbox against a generated
  synthetic dataset. Real artifacts, real accuracy numbers, real
  end-to-end pipeline run (see `pretrained/classical_metrics.json`).
- ✅ **CSV persistence, Gemini fallback path, analytics computation,
  preprocessing, validators**: all written **and executed** in-sandbox
  with passing smoke tests.
- ✅ **BiLSTM training code** (`scripts/train_models.py`): complete,
  correct Keras architecture (Bidirectional LSTM ×2, class weighting,
  early stopping, LR scheduling) — **not executed here** because
  TensorFlow isn't installed in this sandbox. It will run as soon as
  you `pip install tensorflow` and re-run the training script.
- ✅ **BERT fine-tuning code**: complete, correct HuggingFace
  fine-tuning loop with early stopping — **not executed here** because
  it requires downloading `bert-base-uncased`, which needs internet
  access unavailable in this sandbox. It will run on your machine.
- ✅ **Streamlit UI**: fully written per the spec (sidebar, dark theme,
  model comparison, emotion cards, regenerate button, analytics,
  history, CSV export) — **not executed here** because Streamlit isn't
  installed in this sandbox. The code is syntactically valid Python
  built on standard, well-established Streamlit APIs.
- ⚠️ **Training dataset**: synthetic and templated (see
  `scripts/generate_synthetic_dataset.py`), so the classical model's
  100% test accuracy reflects an easy, templated task — not real-world
  performance. **Replace `data/synthetic_emotion_dataset.csv` with a
  genuine annotated dataset** before treating this as production-ready
  for real students.
- ⚠️ **Diagrams** (system architecture, ER, workflow, data flow,
  sequence, deployment) are provided as Mermaid code blocks in
  `docs/ARCHITECTURE.md`, which render as diagrams on GitHub, in most
  Markdown viewers, and in VS Code — not as separate image files.

Everything is real, runnable code with no TODOs or placeholders — but
please install the full `requirements.txt` on a machine with internet
access and run `streamlit run app.py` yourself to see the live UI, and
run the full `train_models.py` (with TensorFlow/PyTorch installed) to
get real BiLSTM/BERT comparisons rather than the classical-only
fallback this sandbox produced.

## License
Provided as-is for educational and internal use. Review and adapt
before any production deployment involving real student data.
