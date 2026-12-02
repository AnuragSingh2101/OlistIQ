"""
OlistIQ AI Configuration
Centralized settings for paths, thresholds, and model parameters.
"""
from pathlib import Path
from dataclasses import dataclass
from typing import List


@dataclass
class Paths:
    """Filesystem paths."""
    ROOT: Path = Path(__file__).parent.parent.parent
    RAW_DATA: Path = ROOT / "data" / "raw"
    CLEAN_DATA: Path = ROOT / "data" / "clean"
    MASTER_CSV: Path = CLEAN_DATA / "orders_master.csv"
    CATEGORY_CSV: Path = CLEAN_DATA / "category_summary.csv"
    KNOWLEDGE_BASE: Path = ROOT / "knowledge_base"
    ARTIFACTS: Path = ROOT / "artifacts"
    MODEL_PATH: Path = ARTIFACTS / "delivery_risk_model.joblib"
    METRICS_PATH: Path = ARTIFACTS / "model_metrics.json"
    FEATURE_SCHEMA_PATH: Path = ARTIFACTS / "feature_schema.json"


@dataclass
class ModelConfig:
    """Model training configuration."""
    # Chronological split: train on orders before this date
    TRAIN_CUTOFF_DATE: str = "2017-10-01"
    # Target column
    TARGET_COLUMN: str = "is_delayed"
    # Random state for reproducibility
    RANDOM_STATE: int = 42
    # Test size (not used with chronological split, but kept for reference)
    TEST_SIZE: float = 0.2

    # Models to train
    MODELS: List[str] = None  # Will be set in __post_init__

    def __post_init__(self):
        if self.MODELS is None:
            self.MODELS = ["dummy", "logistic_regression", "hist_gradient_boosting"]


@dataclass
class FeatureConfig:
    """Feature engineering configuration."""
    # Numeric features (available at prediction time)
    NUMERIC_FEATURES: List[str] = None
    # Categorical features (available at prediction time)
    CATEGORICAL_FEATURES: List[str] = None
    # Features to exclude (leakage prevention)
    EXCLUDED_FEATURES: List[str] = None

    def __post_init__(self):
        if self.NUMERIC_FEATURES is None:
            self.NUMERIC_FEATURES = [
                "purchase_hour",
                "purchase_weekday",
                "purchase_month",
                "estimated_days",
                "items_count",
                "num_sellers",
                "total_items_price",
                "total_freight_value",
                "total_payment_value",
                "payment_installments_max",
                "freight_to_price_ratio",
            ]
        if self.CATEGORICAL_FEATURES is None:
            self.CATEGORICAL_FEATURES = [
                "primary_category",
                "customer_state",
                "payment_type",
            ]
        if self.EXCLUDED_FEATURES is None:
            self.EXCLUDED_FEATURES = [
                "delivery_days",
                "is_delayed",
                "order_delivered_customer_date",
                "order_delivered_carrier_date",
                "review_score",
                "order_status",
                "order_approved_at",  # May not be available at prediction time
            ]


@dataclass
class RiskThresholds:
    """Risk category thresholds (probability of late delivery)."""
    LOW_MAX: float = 0.3
    MEDIUM_MAX: float = 0.7
    HIGH_MAX: float = 0.9
    # Categories: Low [0, 0.3), Medium [0.3, 0.7), High [0.7, 0.9), Critical [0.9, 1.0]


@dataclass
class RAGConfig:
    """RAG configuration."""
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 100
    TOP_K: int = 3
    TFIDF_MAX_FEATURES: int = 5000
    TFIDF_NGRAM_RANGE: tuple = (1, 2)


@dataclass
class AgentConfig:
    """Agent configuration."""
    MAX_TOOL_CALLS: int = 3
    OLLAMA_MODEL: str = "qwen2.5:3b"
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    FALLBACK_ENABLED: bool = True


@dataclass
class APIConfig:
    """API configuration."""
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    RELOAD: bool = True


# Global instances
PATHS = Paths()
MODEL_CONFIG = ModelConfig()
FEATURE_CONFIG = FeatureConfig()
RISK_THRESHOLDS = RiskThresholds()
RAG_CONFIG = RAGConfig()
AGENT_CONFIG = AgentConfig()
API_CONFIG = APIConfig()


def ensure_directories():
    """Create necessary directories if they don't exist."""
    PATHS.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    PATHS.KNOWLEDGE_BASE.mkdir(parents=True, exist_ok=True)
    PATHS.CLEAN_DATA.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    ensure_directories()
    print("Directories created:")
    print(f"  ARTIFACTS: {PATHS.ARTIFACTS}")
    print(f"  KNOWLEDGE_BASE: {PATHS.KNOWLEDGE_BASE}")