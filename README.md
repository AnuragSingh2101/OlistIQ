# 🛒 OlistIQ AI — Brazilian E-Commerce Analytics & Delivery Intelligence Copilot

[![Streamlit App](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://share.streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

---

## 🎯 Problem & Solution

E-commerce operations teams face two core challenges:
1. **Delayed Delivery Risk**: Identifying orders likely to arrive late *at purchase time* (before carrier handoff) so operations can intervene early.
2. **Fragmented Operational Context**: Combining historical order data, ML risk scores, SHAP feature explanations, and internal shipping/refund policies in one place.

**OlistIQ AI** solves this by combining:
- **End-to-End Analytics**: Transforms 9 raw Kaggle Olist CSVs (~99,441 orders, 2016–2018) into a clean master dataset (`data/clean/orders_master.csv`).
- **Leakage-Safe ML Risk Prediction**: `HistGradientBoostingClassifier` trained with a chronological split (`< 2017-10-01` train, `>= 2017-10-01` test) using 14 purchase-time features.
- **Explainable AI (SHAP)**: Local feature-contribution explanations for every order risk prediction.
- **RAG Policy Knowledge Base**: TF-IDF + cosine similarity retrieval over 5 structured policy documents (`knowledge_base/`, 115 indexed chunks).
- **AI Operations Copilot**: Tool-calling agent (`src/olist_ai/agent/`) orchestrating 6 validated tools via Ollama (`qwen2.5:3b`), with graceful fallback when Ollama is offline.
- **FastAPI REST API + 8-Tab Streamlit Dashboard**: Production-style backend (`http://127.0.0.1:8000`) and interactive dashboard (`http://localhost:8501`).

---

## 🏗️ System Architecture

```text
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────────┐
│   DATA SOURCE   │     │  ETL PIPELINE    │     │   ANALYTICS LAYER   │
│  (Kaggle Olist) │────▶│  src/clean_data  │────▶│  data/clean/        │
│  9 CSV files    │     │                  │     │  orders_master.csv  │
└─────────────────┘     └──────────────────┘     └──────────┬──────────┘
                                                            │
         ┌──────────────────────────────────────────────────┼──────────────────────┐
         ▼                                                  ▼                      ▼
┌─────────────────────┐                        ┌─────────────────────┐  ┌──────────────────┐
│  AI / ML / RAG      │                        │   FASTAPI BACKEND   │  │  PYTEST & EVAL   │
│  src/olist_ai/      │◀──────────────────────▶│  src/olist_ai/api/  │  │  tests/          │
│  • ML + SHAP        │                        │  • 7+ REST endpoints│  │  evaluation/     │
│  • TF-IDF RAG       │                        │  • Swagger /docs    │  │                  │
│  • 6-Tool Agent     │                        └──────────┬──────────┘  └──────────────────┘
└─────────────────────┘                                   │
                                                          ▼
                                               ┌─────────────────────┐
                                               │ STREAMLIT DASHBOARD │
                                               │ app.py (8 Tabs)     │
                                               └─────────────────────┘
```

---

## 📁 Repository Structure

```text
OlistIQ/
├── app.py                          # Main Streamlit dashboard (5 analytics + 3 AI tabs)
├── requirements.txt                # Python dependencies
├── .env.example                    # Optional environment variables template
├── setup.ps1                       # Windows setup script
├── run_backend.ps1                 # FastAPI launcher
├── run_dashboard.ps1               # Streamlit launcher
├── README.md                       # Project documentation
│
├── src/
│   ├── clean_data.py               # ETL pipeline (raw CSVs -> orders_master.csv)
│   ├── load_data.py                # Data verification helper
│   └── olist_ai/
│       ├── config.py               # Centralized paths, thresholds, model config
│       ├── ml/                     # features.py, train.py, predict.py, explain.py
│       ├── rag/                    # schemas.py, ingestion.py, chunking.py, retriever.py
│       ├── agent/                  # tools.py, prompts.py, orchestrator.py
│       └── api/                    # main.py, routes.py, schemas.py
│
├── knowledge_base/                 # 5 markdown policy documents for RAG
├── artifacts/                      # Saved model, metrics, feature schema, TF-IDF index
├── data/
│   ├── raw/                        # 9 Kaggle Olist CSVs
│   └── clean/                      # orders_master.csv, category_summary.csv
├── evaluation/                     # ML, RAG, and Agent evaluation scripts
├── sql/                            # Analytical SQL queries
└── tests/
    ├── test_pipeline_and_metrics.py
    └── test_ai/                    # Unit & integration tests for ML, SHAP, RAG, Agent, API
```

---

## 🚀 Quickstart (Windows PowerShell)

> **Note for OneDrive users:** If your project is inside `OneDrive`, Windows/OneDrive file-locking can cause `pip` to hang inside `.venv`. Creating the virtual environment outside OneDrive (e.g., `C:\venvs\OlistIQ`) avoids this completely.

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv C:\venvs\OlistIQ
C:\venvs\OlistIQ\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
C:\venvs\OlistIQ\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. (Optional) Generate Data, Train Model, & Build RAG Index
Pre-built data and artifacts are already included in `data/clean/` and `artifacts/`. To regenerate them:
```powershell
C:\venvs\OlistIQ\Scripts\python.exe src\clean_data.py
C:\venvs\OlistIQ\Scripts\python.exe -m src.olist_ai.ml.train
C:\venvs\OlistIQ\Scripts\python.exe -m src.olist_ai.rag.ingestion
```

### 3. (Optional) Start Ollama for AI Copilot Chat
The ML predictions, SHAP explanations, RAG policy search, and analytics dashboard work without Ollama. For full conversational AI Copilot responses:
```powershell
ollama serve
ollama pull qwen2.5:3b
```

### 4. Run Backend & Dashboard
**Terminal 1 — FastAPI Backend:**
```powershell
C:\venvs\OlistIQ\Scripts\python.exe -m uvicorn src.olist_ai.api.main:app --reload --host 127.0.0.1 --port 8000
```

**Terminal 2 — Streamlit Dashboard:**
```powershell
C:\venvs\OlistIQ\Scripts\python.exe -m streamlit run app.py
```

**Access:**
- **Streamlit Dashboard**: `http://localhost:8501`
- **FastAPI Swagger Docs**: `http://127.0.0.1:8000/docs`
- **API Health Check**: `http://127.0.0.1:8000/api/v1/health`

---

## 🧪 Testing & Evaluation

```powershell
# Run full test suite
C:\venvs\OlistIQ\Scripts\python.exe -m pytest tests/ -v

# Run evaluation scripts
C:\venvs\OlistIQ\Scripts\python.exe -m evaluation.ml_evaluation
C:\venvs\OlistIQ\Scripts\python.exe -m evaluation.rag_evaluation
C:\venvs\OlistIQ\Scripts\python.exe -m evaluation.agent_evaluation
```
