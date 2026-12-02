"""
FastAPI Main Application for OlistIQ AI

Provides REST API for delivery risk prediction, explanations,
order lookup, statistics, policy retrieval, and AI copilot chat.
"""
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.olist_ai.api.routes import router
from src.olist_ai.config import API_CONFIG, PATHS
from src.olist_ai.ml.predict import clear_cache, get_model
from src.olist_ai.rag.retriever import get_retriever

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("Starting OlistIQ AI API...")
    
    # Ensure directories exist
    PATHS.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    PATHS.KNOWLEDGE_BASE.mkdir(parents=True, exist_ok=True)
    
    # Try to load model at startup (warm up)
    try:
        model = get_model()
        logger.info(f"Model loaded: {type(model.named_steps['classifier']).__name__}")
    except Exception as e:
        logger.warning(f"Model not loaded at startup: {e}")
        logger.warning("Run training first: python -m src.olist_ai.ml.train")
    
    # Try to load RAG retriever
    try:
        from src.olist_ai.rag.retriever import get_retriever
        retriever = get_retriever()
        logger.info(f"RAG retriever loaded: {len(retriever.chunks)} chunks")
    except Exception as e:
        logger.warning(f"RAG retriever not loaded: {e}")
        logger.warning("Build with: python -m src.olist_ai.rag.ingestion")
    
    yield
    
    # Shutdown
    logger.info("Shutting down OlistIQ AI API...")
    clear_cache()


# Create FastAPI app
app = FastAPI(
    title="OlistIQ AI API",
    description="Delivery Intelligence Copilot API - ML predictions, SHAP explanations, RAG policy retrieval, and AI agent chat",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(router, prefix="/api/v1")

# Exception handlers
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from src.olist_ai.api.schemas import ErrorResponse
import json
from datetime import datetime

class CustomJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        return super().default(obj)

def custom_json_response(content, status_code=200):
    """Create JSONResponse with custom encoder for datetime."""
    return JSONResponse(
        status_code=status_code,
        content=json.loads(json.dumps(content, cls=CustomJSONEncoder))
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return custom_json_response(
        status_code=exc.status_code,
        content=ErrorResponse(error=exc.detail, detail=str(exc)).model_dump()
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled error: {exc}")
    return custom_json_response(
        status_code=500,
        content=ErrorResponse(error="Internal server error", detail=str(exc)).model_dump()
    )

# Root endpoint
@app.get("/", tags=["Root"])
async def root():
    return {
        "service": "OlistIQ AI API",
        "version": "0.1.0",
        "description": "Delivery Intelligence Copilot",
        "docs": "/docs",
        "health": "/api/v1/health"
    }


# Model warmup endpoint
@app.post("/api/v1/admin/warmup", tags=["Admin"])
async def warmup():
    """Warm up model and retriever."""
    results = {}
    
    # Warm up ML model
    try:
        model = get_model()
        results["model"] = "loaded"
    except Exception as e:
        results["model"] = f"error: {e}"
    
    # Warm up RAG
    try:
        retriever = get_retriever()
        results["rag"] = f"loaded ({len(retriever.chunks)} chunks)"
    except Exception as e:
        results["rag"] = f"error: {e}"
    
    return results


# Clear cache endpoint
@app.post("/api/v1/admin/clear-cache", tags=["Admin"])
async def clear_caches():
    """Clear all model caches."""
    clear_cache()
    
    # Clear explain cache
    try:
        from src.olist_ai.ml.explain import clear_cache as clear_explain_cache
        clear_explain_cache()
        results = {"ml_cache": "cleared", "explain_cache": "cleared"}
    except Exception:
        results = {"ml_cache": "cleared", "explain_cache": "error"}
    
    return results


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.olist_ai.api.main:app",
        host=API_CONFIG.HOST,
        port=API_CONFIG.PORT,
        reload=API_CONFIG.RELOAD
    )