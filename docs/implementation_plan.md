# OlistIQ AI — Implementation Plan

**Project**: Upgrade OlistIQ into an AI-powered Delivery Intelligence Copilot  
**Author**: Senior Applied AI Engineer  
**Date**: 2025  
**Repository**: https://github.com/AnuragSingh2101/OlistIQ  

---

## 1. Existing Project Summary

### 1.1 Current Architecture

```
OlistIQ/
├── app.py                              # Streamlit dashboard (5 tabs, 3 choropleth maps)
├── requirements.txt                    # Core dependencies (pandas, streamlit, plotly, pytest)
├── src/
│   ├── load_data.py                    # Raw file verification utility
│   └── clean_data.py                   # ETL: 9 CSVs → orders_master.csv (99,441 rows × 25 cols)
├── sql/
│   ├── 01_monthly_revenue_and_growth.sql
│   ├── 02_delivery_sla_by_state.sql
│   └── 03_rfm_customer_segmentation.sql
├── tests/
│   └── test_pipeline_and_metrics.py    # 19 tests (raw files, cleaning, KPIs, categories, quality, structure)
├── data/
│   ├── raw/                            # 9 Kaggle CSVs (gitignored, currently MISSING)
│   └── clean/                          # orders_master.csv, category_summary.csv (gitignored, MISSING)
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb
└── dashboard/
    └── README.md + screenshots/
```

### 1.2 Data Schema: `orders_master.csv` (25 columns)

| Column | Type | Description |
|--------|------|-------------|
| `order_id` | string | Primary key |
| `customer_id` | string | Customer FK |
| `order_status` | string | delivered, shipped, cancelled, etc. |
| `order_purchase_timestamp` | datetime | Purchase moment |
| `order_approved_at` | datetime | Payment approval |
| `order_delivered_carrier_date` | datetime | Carrier pickup |
| `order_delivered_customer_date` | datetime | Actual delivery |
| `order_estimated_delivery_date` | datetime | Promised delivery |
| `delivery_days` | float | Actual transit (calendar days) |
| `estimated_days` | float | Promised transit (calendar days) |
| `is_delayed` | bool | `delivered > estimated` |
| `customer_state` | string | Customer UF (27 states) |
| `customer_city` | string | Customer city |
| `items_count` | int | Number of items in order |
| `total_items_price` | float | Sum of item prices |
| `total_freight_value` | float | Sum of freight costs |
| `primary_category` | string | Dominant product category (English) |
| `total_payment_value` | float | Total paid (GMV basis) |
| `payment_type` | string | Credit Card, Boleto, Voucher, etc. |
| `payment_installments_max` | int | Max installments used |
| `review_score` | float | Mean review score (1–5) |
| `order_year` | int | Purchase year |
| `order_year_month` | string | Purchase year-month |
| `order_date` | date | Purchase date |
| `customer_unique_id` | string | Deduplicated customer ID |

### 1.3 Existing Dashboard Tabs (Preserve All)

1. **📈 Revenue Trajectory** — Dual-axis revenue/orders, MoM growth, AOV trend
2. **🏷️ Category & Catalog** — Top 12 revenue & volume horizontal bars
3. **🚚 Logistics & Delivery SLA** — 3 choropleths (transit, delay %, freight/price) + bar rankings
4. **💳 Payment Economics** — Revenue share donut, AOV by method
5. **📋 Data Explorer** — Filtered table (500 rows), CSV export

### 1.4 Test Suite Status

- **19 tests** across 6 categories
- **Currently failing**: Raw data files missing from `data/raw/`
- **All tests will pass** once Kaggle CSVs are downloaded and `src/clean_data.py` is run

---

## 2. Target Architecture: OlistIQ AI

```
OlistIQ/
├── app.py                              # Enhanced: 5 original tabs + 3 new AI tabs
├── requirements.txt                    # Extended: +scikit-learn, shap, fastapi, ollama, pydantic
├── src/
│   ├── load_data.py                    # Unchanged
│   ├── clean_data.py                   # Unchanged
│   └── olist_ai/                       # NEW: AI modules
│       ├── __init__.py
│       ├── config.py                   # Settings, paths, thresholds
│       ├── ml/
│       │   ├── __init__.py
│       │   ├── features.py             # Feature engineering (leakage-safe)
│       │   ├── train.py                # Model training & comparison
│       │   ├── predict.py              # Inference pipeline
│       │   └── explain.py              # SHAP global + local explanations
│       ├── rag/
│       │   ├── __init__.py
│       │   ├── schemas.py              # Pydantic models for chunks/retrieval
│       │   ├── ingestion.py            # Document loading & cleaning
│       │   ├── chunking.py             # Text splitting
│       │   └── retriever.py            # TF-IDF + cosine similarity
│       ├── agent/
│       │   ├── __init__.py
│       │   ├── tools.py                # 6 tool implementations
│       │   ├── prompts.py              # System prompts
│       │   └── orchestrator.py         # LLM → tool loop
│       └── api/
│           ├── __init__.py
│           ├── main.py                 # FastAPI app + lifespan
│           ├── routes.py               # 7 endpoints
│           └── schemas.py              # Request/Response models
├── knowledge_base/                     # NEW: 5 policy documents
│   ├── delivery_policy.md
│   ├── shipping_guidelines.md
│   ├── refund_policy.md
│   ├── seller_performance.md
│   └── logistics_faq.md
├── artifacts/                          # NEW: Model artifacts (gitignored)
│   ├── delivery_risk_model.joblib
│   ├── model_metrics.json
│   └── feature_schema.json
├── evaluation/                         # NEW: Evaluation scripts
│   ├── ml_evaluation.py
│   ├── rag_evaluation.py
│   └── agent_evaluation.py
├── tests/
│   ├── test_pipeline_and_metrics.py    # Original 19 tests
│   └── test_ai/                        # NEW: AI module tests
│       ├── test_features.py
│       ├── test_model.py
│       ├── test_shap.py
│       ├── test_rag.py
│       ├── test_tools.py
│       ├── test_agent.py
│       └── test_api.py
├── sql/                                # Unchanged
├── data/                               # Unchanged
├── Dockerfile                          # NEW
├── docker-compose.yml                  # NEW
├── .env.example                        # NEW
├── .gitignore                          # Updated
├── docs/
│   ├── implementation_plan.md          # This file
│   ├── architecture.md                 # NEW
│   └── methodology.md                  # NEW
└── README.md                           # Updated
```

---

## 3. Phase-by-Phase Implementation

### Phase 0: Repository Inspection ✅ COMPLETE
- [x] Inspected all source files, schemas, tests, SQL, dashboard
- [x] Documented existing data schema (25 columns)
- [x] Identified reusable functions (clean_data.py, load_and_prepare_data in app.py)
- [x] Identified data leakage risks: `delivery_days`, `is_delayed`, `review_score`, `order_delivered_customer_date` must NOT be used as features
- [x] Created this implementation plan

### Phase 1: Delivery Risk Prediction (P0)

#### 1.1 Target Definition
```python
late_delivery = (order_delivered_customer_date > order_estimated_delivery_date)
```
**Only use orders where both timestamps are non-null and status == 'delivered'**.

#### 1.2 Feature Engineering (`src/olist_ai/ml/features.py`)

| Feature | Source | Available at Prediction Time? |
|---------|--------|-------------------------------|
| `purchase_hour` | `order_purchase_timestamp` | ✅ Yes |
| `purchase_weekday` | `order_purchase_timestamp` | ✅ Yes |
| `purchase_month` | `order_purchase_timestamp` | ✅ Yes |
| `estimated_days` | `order_estimated_delivery_date - order_purchase_timestamp` | ✅ Yes |
| `items_count` | `order_items` aggregation | ✅ Yes |
| `num_sellers` | `order_items.seller_id` nunique | ✅ Yes |
| `total_items_price` | `order_items.price` sum | ✅ Yes |
| `total_freight_value` | `order_items.freight_value` sum | ✅ Yes |
| `total_payment_value` | `order_payments.payment_value` sum | ⚠️ Only if payment approved before prediction |
| `payment_installments_max` | `order_payments.payment_installments` max | ⚠️ Same as above |
| `primary_category` | `products.category` mode | ✅ Yes |
| `customer_state` | `customers.customer_state` | ✅ Yes |
| `seller_states` | `sellers.seller_state` unique list | ✅ Yes |
| `freight_to_price_ratio` | `total_freight / total_items_price` | ✅ Yes |

**Leakage Prevention Rules**:
- ❌ NEVER use: `delivery_days`, `is_delayed`, `order_delivered_customer_date`, `order_delivered_carrier_date`, `review_score`, `order_status`
- ✅ ONLY use features computable at `order_purchase_timestamp` (or `order_approved_at` for payment features)
- 📅 **Chronological split**: Train on orders before 2017-10-01, test on orders 2017-10-01 onward (approx 80/20 temporal)

#### 1.3 Models to Train (`src/olist_ai/ml/train.py`)
1. **DummyClassifier** (stratified) — Baseline
2. **LogisticRegression** (with StandardScaler + OneHotEncoder) — Interpretable baseline
3. **HistGradientBoostingClassifier** — Non-linear, handles missing, fast

**Preprocessing Pipeline**:
- Numeric: `SimpleImputer(strategy='median')` → `StandardScaler` (LogReg only)
- Categoric: `SimpleImputer(strategy='most_frequent')` → `OneHotEncoder(handle_unknown='ignore')`

**Evaluation Metrics**: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix

#### 1.4 SHAP Explanations (`src/olist_ai/ml/explain.py`)
- **Global**: Mean |SHAP| bar plot (top 15 features)
- **Local**: Waterfall plot for single order
- **Force plot**: Positive/negative risk contributors

#### 1.5 Artifacts to Save
- `artifacts/delivery_risk_model.joblib` — Best model + preprocessing pipeline
- `artifacts/model_metrics.json` — All metrics for all 3 models
- `artifacts/feature_schema.json` — Feature names, types, categories for validation

### Phase 2: RAG Knowledge Base (P1)

#### 2.1 Documents (Project-Created, Illustrative)
All documents in `knowledge_base/` must include header:
> **⚠️ NOTE: This is an illustrative project-created policy document for the OlistIQ AI demo. It does not represent official Olist policies.**

| Document | Sections (example) |
|----------|-------------------|
| `delivery_policy.md` | Standard SLA, Express SLA, Remote Areas, Carrier Handoff, Delay Compensation |
| `shipping_guidelines.md` | Packaging, Labeling, Restricted Items, Freight Calculation, Tracking |
| `refund_policy.md` | Eligibility, Process, Timelines, Partial Refunds, Dispute Resolution |
| `seller_performance.md` | Metrics, Thresholds, Improvement Plans, Suspension Criteria |
| `logistics_faq.md` | 15-20 Q&A pairs on common shipping questions |

#### 2.2 Implementation (`src/olist_ai/rag/`)
- **ingestion.py**: Load .md files, extract section headers (##), clean markdown
- **chunking.py**: Split by section + sliding window (500 chars, 100 overlap)
- **retriever.py**: TF-IDF vectorizer (sklearn), cosine similarity, top-K retrieval
- **schemas.py**: Pydantic models for `Chunk`, `RetrievalResult`

**Retrieval Function Signature**:
```python
def retrieve(query: str, top_k: int = 3) -> list[RetrievalResult]:
    # Returns: text, doc_name, section, chunk_id, similarity_score
```

### Phase 3: AI Agent Orchestrator (P1)

#### 3.1 Tools (`src/olist_ai/agent/tools.py`)
| Tool | Description | Input | Output |
|------|-------------|-------|--------|
| `predict_delivery_risk` | ML model inference | `order_id` | `risk_probability`, `risk_category`, `key_factors` |
| `explain_order_risk` | SHAP local explanation | `order_id` | `shap_values`, `feature_contributions`, `base_value` |
| `get_order_details` | SQL lookup | `order_id` | Full order record (all 25 cols) |
| `get_delivery_statistics` | Aggregated SQL | `state?`, `category?`, `date_range?` | Aggregated metrics |
| `retrieve_shipping_policy` | RAG retrieval | `query` | Top-K passages with citations |
| `get_high_risk_orders` | ML batch + filter | `threshold`, `limit`, `state?` | List of high-risk orders |

**Tool Rules**:
- Pydantic input/output validation
- Read-only parameterized SQL (no dynamic SQL)
- Structured JSON-compatible returns
- Graceful error handling (order not found, model not loaded)

#### 3.2 Orchestrator (`src/olist_ai/agent/orchestrator.py`)
- **LLM**: Ollama + Qwen2.5:3b (local)
- **Flow**: User query → LLM selects tool(s) → Validate → Execute → LLM synthesizes answer
- **Max tool calls**: 3 per query
- **Fallback**: If Ollama unavailable → deterministic template response + clear error
- **Never**: Invent order IDs, statistics, predictions, or citations

#### 3.3 Prompts (`src/olist_ai/agent/prompts.py`)
- System prompt: Role, tool descriptions, behavior rules
- Few-shot examples for tool selection
- Response format: Answer + Sources + Evidence

### Phase 4: FastAPI Service (P2)

#### 4.1 Endpoints (`src/olist_ai/api/routes.py`)
| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Service + model status |
| POST | `/predict` | Batch prediction: `order_ids[]` → predictions |
| GET | `/orders/{order_id}` | Order details |
| GET | `/orders/high-risk` | Filtered high-risk list |
| POST | `/explain/{order_id}` | SHAP explanation |
| POST | `/copilot/chat` | Agent chat endpoint |
| GET | `/metrics` | Model performance metrics |

#### 4.2 Requirements
- Pydantic validation on all endpoints
- Model loaded at startup (lifespan)
- Proper HTTP codes (200, 404, 422, 500, 503)
- Swagger UI at `/docs`
- Read-only DB access for analytics tools

### Phase 5: Streamlit Dashboard Enhancement (P2)

**Preserve all 5 existing tabs exactly as-is.**

Add 3 new tabs (appended):

#### 5.1 Tab 6: 🎯 Delivery Risk Overview
- KPI cards: Total Analyzed, Predicted High-Risk, High-Risk %, Historical Late Rate
- Risk distribution histogram (probability bins)
- Regional risk choropleth (model predictions by state)
- Model performance metrics (from `model_metrics.json`)

#### 5.2 Tab 7: 🔍 Order Risk Explorer
- Order ID search/input
- Order details panel
- Risk gauge: probability + category (Low/Medium/High/Critical)
- SHAP waterfall explanation (static image or interactive)
- Threshold config sidebar (e.g., High ≥ 0.7, Critical ≥ 0.9)

#### 5.3 Tab 8: 🤖 AI Operations Copilot
- Chat interface (st.chat_input + st.chat_message)
- Streaming responses from `/copilot/chat`
- Source citations displayed alongside answers
- Numerical evidence (metrics, counts) in formatted blocks
- Example prompts as quick-action buttons

### Phase 6: Evaluation Framework (P3)

#### 6.1 ML Evaluation (`evaluation/ml_evaluation.py`)
- Load test set predictions
- Report: Precision, Recall, F1, ROC-AUC, Confusion Matrix
- Baseline comparison (DummyClassifier)
- Save: `evaluation/ml_results.json`

#### 6.2 RAG Evaluation (`evaluation/rag_evaluation.py`)
- **20 test questions** with expected source document + section
- Metrics: Recall@3, MRR (Mean Reciprocal Rank), Source Attribution Correctness
- Save: `evaluation/rag_results.json`

#### 6.3 Agent Evaluation (`evaluation/agent_evaluation.py`)
- **20 test questions** covering all 6 tools + multi-tool
- Metrics: Tool Selection Accuracy, Execution Success, Answer Correctness, Citation Correctness, Unsupported Claim Rate
- Save: `evaluation/agent_results.json`

### Phase 7: Testing (P0/P1)

#### 7.1 Preserve Original 19 Tests ✅
#### 7.2 New AI Tests (`tests/test_ai/`)
| Test File | Coverage |
|-----------|----------|
| `test_features.py` | Feature engineering, leakage check, schema validation |
| `test_model.py` | Prediction shape, serialization, probability range |
| `test_shap.py` | Explanation shape, values sum to prediction diff |
| `test_rag.py` | Retrieval returns correct doc, chunk tracking, top-K |
| `test_tools.py` | Each tool: valid input, invalid input, missing order |
| `test_agent.py` | Tool selection, multi-tool, fallback behavior |
| `test_api.py` | All 7 endpoints: 200, 404, 422, schema validation |

### Phase 8: Documentation & Deployment (P3)

#### 8.1 README.md Updates
- Project overview + problem statement
- Architecture diagram (Mermaid)
- Feature list (ML, RAG, Agent, API, Dashboard)
- Installation (pip, Docker)
- Execution commands
- Screenshots (dashboard tabs, API docs, copilot chat)
- Limitations & Future Work

#### 8.2 New Documentation Files
- `docs/architecture.md` — Component diagram, data flows, interfaces
- `docs/methodology.md` — Feature engineering, leakage prevention, model selection, RAG design, agent patterns

#### 8.3 Deployment Files
- `Dockerfile` — Multi-stage: builder → runtime (Python 3.11 slim)
- `docker-compose.yml` — API + Streamlit + Ollama services
- `.env.example` — All configurable settings
- Updated `.gitignore` — artifacts/, __pycache__/, .env, *.joblib, ollama models

---

## 4. Key Technical Decisions

| Decision | Rationale |
|----------|-----------|
| **Chronological train/test split** | Prevents temporal leakage; simulates real deployment |
| **HistGradientBoostingClassifier** | Handles missing values natively, fast, strong baseline |
| **TF-IDF + Cosine for RAG** | Zero-cost, no embeddings model needed, interpretable |
| **Ollama + Qwen2.5:3b** | Local, free, 3B params sufficient for tool-calling |
| **Parameterized read-only SQL** | Security: no SQL injection; performance: plan reuse |
| **Pydantic everywhere** | Validation, serialization, OpenAPI schema generation |
| **Artifacts in `artifacts/` (gitignored)** | Models are large; regenerate via `python -m src.olist_ai.ml.train` |
| **Thresholds configurable** | Business may adjust risk appetite without code change |

---

## 5. Data Leakage Prevention Checklist

- [ ] **Target**: Only `is_delayed` computed from delivered orders with both dates
- [ ] **Features**: No `delivery_days`, `is_delayed`, `order_delivered_*`, `review_score`, `order_status`
- [ ] **Payment features**: Only use if `order_approved_at` ≤ prediction time (conservative: exclude or use only `payment_installments_max` from items)
- [ ] **Split**: Chronological by `order_purchase_timestamp` (cutoff: 2017-10-01)
- [ ] **Preprocessing**: Fit scalers/encoders ONLY on training data
- [ ] **SHAP**: Explain on test set only; never on training data for "performance"

---

## 6. PowerShell Commands Reference

### Setup & Data
```powershell
# Install dependencies
pip install -r requirements.txt

# Download Kaggle data (manual): Place 9 CSVs in data/raw/
# kaggle datasets download -d olistbr/brazilian-ecommerce

# Generate clean data
python src/clean_data.py

# Run original tests
pytest tests/test_pipeline_and_metrics.py -v
```

### Phase 1: ML
```powershell
# Train models
python -m src.olist_ai.ml.train

# Evaluate
python evaluation/ml_evaluation.py

# Test prediction
python -m src.olist_ai.ml.predict --order-id <ID>
```

### Phase 2: RAG
```powershell
# Build knowledge base index
python -m src.olist_ai.rag.ingestion

# Test retrieval
python -m src.olist_ai.rag.retriever --query "delayed delivery compensation"
```

### Phase 3: Agent
```powershell
# Start Ollama (separate terminal)
ollama serve
ollama pull qwen2.5:3b

# Test agent
python -m src.olist_ai.agent.orchestrator --query "Why is order 12345 delayed?"
```

### Phase 4: API
```powershell
# Start FastAPI
uvicorn src.olist_ai.api.main:app --reload --port 8000

# Test endpoints
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"order_ids": ["..."]}'
```

### Phase 5: Dashboard
```powershell
# Run enhanced dashboard
streamlit run app.py
```

### Full Test Suite
```powershell
# All tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=src --cov-report=term-missing
```

### Docker
```powershell
# Build
docker compose build

# Run all services
docker compose up -d

# View logs
docker compose logs -f api
docker compose logs -f streamlit
```

---

## 7. Risk Assessment & Mitigation

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Raw data not available | High | Blocks all phases | Document download steps; provide synthetic fallback for CI |
| Ollama/Qwen2.5 not working on Windows | Medium | Blocks Agent/API | Provide deterministic fallback; document manual install |
| Model performance poor (<0.7 AUC) | Medium | Weak predictions | Feature engineering iteration; try LightGBM/XGBoost if time |
| SHAP slow on large datasets | Medium | UX lag | Sample 1000 rows for global; cache explainer |
| RAG retrieval irrelevant | Low | Bad citations | Tune chunk size; add section-aware scoring |
| Dashboard performance | Low | Slow tabs | `@st.cache_data` on all heavy computations |

---

## 8. Success Criteria (Acceptance)

| Criterion | Verification |
|-----------|--------------|
| Original 5 dashboard tabs work | `streamlit run app.py` → manual check |
| Original 19 tests pass | `pytest tests/test_pipeline_and_metrics.py -v` |
| ML model trains & saves artifacts | `artifacts/delivery_risk_model.joblib` exists |
| Model AUC > DummyClassifier | `evaluation/ml_results.json` |
| SHAP explains single prediction | `python -m src.olist_ai.ml.explain --order-id <ID>` |
| RAG retrieves correct doc | `evaluation/rag_results.json` Recall@3 > 0.7 |
| Agent calls all 6 tools | `evaluation/agent_results.json` Tool Selection > 0.8 |
| FastAPI `/docs` loads | `uvicorn ...` → browser `localhost:8000/docs` |
| 3 new dashboard tabs render | `streamlit run app.py` → tabs 6-8 |
| Docker compose up works | `docker compose up -d` → all services healthy |
| README complete | Manual review |

---

## 9. Next Immediate Steps

1. **Download Kaggle data** → `data/raw/` (manual, required for all downstream work)
2. **Run `src/clean_data.py`** → generates `orders_master.csv`
3. **Verify original tests pass** → `pytest tests/ -v`
4. **Create directory structure** for `src/olist_ai/`, `knowledge_base/`, `artifacts/`, `evaluation/`
5. **Implement Phase 1** (features.py → train.py → predict.py → explain.py)
6. **Run ML evaluation** → confirm AUC baseline

---

*End of Implementation Plan*