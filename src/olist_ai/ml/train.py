"""
Model Training for Delivery Risk Prediction

Trains and compares multiple models with proper preprocessing pipelines.
Saves the best model and evaluation metrics.
"""
import json
import logging
from pathlib import Path
from typing import Dict, Any, Tuple, List
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from src.olist_ai.config import PATHS, MODEL_CONFIG, FEATURE_CONFIG
from src.olist_ai.ml.features import (
    prepare_train_test_data,
    get_feature_schema,
    validate_features,
)

logger = logging.getLogger(__name__)


def create_preprocessing_pipeline() -> ColumnTransformer:
    """
    Create preprocessing pipeline for numeric and categorical features.
    
    Returns:
        ColumnTransformer with appropriate transformers
    """
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, FEATURE_CONFIG.NUMERIC_FEATURES),
            ("cat", categorical_transformer, FEATURE_CONFIG.CATEGORICAL_FEATURES),
        ],
        remainder="drop",  # Drop any columns not specified
        verbose_feature_names_out=False,
    )
    
    return preprocessor


def create_model_pipelines(preprocessor: ColumnTransformer) -> Dict[str, Pipeline]:
    """
    Create model pipelines with shared preprocessing.
    
    Args:
        preprocessor: Fitted or unfitted ColumnTransformer
        
    Returns:
        Dictionary of model name -> Pipeline
    """
    pipelines = {}
    
    # 1. DummyClassifier (baseline)
    pipelines["dummy"] = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", DummyClassifier(strategy="stratified", random_state=MODEL_CONFIG.RANDOM_STATE)),
    ])
    
    # 2. Logistic Regression
    pipelines["logistic_regression"] = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            random_state=MODEL_CONFIG.RANDOM_STATE,
            max_iter=1000,
            class_weight="balanced",
            C=1.0,
        )),
    ])
    
    # 3. HistGradientBoostingClassifier (handles missing values natively)
    # Note: HGB handles missing values, but we still use preprocessing for consistency
    # and for categorical encoding
    pipelines["hist_gradient_boosting"] = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", HistGradientBoostingClassifier(
            random_state=MODEL_CONFIG.RANDOM_STATE,
            max_iter=200,
            learning_rate=0.1,
            max_depth=10,
            min_samples_leaf=20,
            class_weight="balanced",
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
        )),
    ])
    
    return pipelines


def evaluate_model(
    model: BaseEstimator,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str
) -> Dict[str, Any]:
    """
    Evaluate a trained model on test data.
    
    Args:
        model: Fitted pipeline
        X_test: Test features
        y_test: Test targets
        model_name: Name for logging
        
    Returns:
        Dictionary of metrics
    """
    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    
    # Metrics
    metrics = {
        "model": model_name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)) if y_proba is not None else None,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
    }
    
    logger.info(f"{model_name} Metrics:")
    logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
    logger.info(f"  Precision: {metrics['precision']:.4f}")
    logger.info(f"  Recall:    {metrics['recall']:.4f}")
    logger.info(f"  F1:        {metrics['f1']:.4f}")
    logger.info(f"  ROC-AUC:   {metrics['roc_auc']:.4f}" if metrics['roc_auc'] else "  ROC-AUC:   N/A")
    logger.info(f"  Confusion Matrix:\n{np.array(metrics['confusion_matrix'])}")
    
    return metrics


def train_models() -> Tuple[Pipeline, Dict[str, Any], dict]:
    """
    Train all models, evaluate, and return the best one.
    
    Returns:
        Tuple of (best_model, all_metrics, feature_schema)
    """
    logger.info("Loading and preparing data...")
    X_train, y_train, X_test, y_test, schema = prepare_train_test_data()
    
    logger.info("Creating preprocessing pipeline...")
    preprocessor = create_preprocessing_pipeline()
    
    logger.info("Creating model pipelines...")
    pipelines = create_model_pipelines(preprocessor)
    
    # Train and evaluate each model
    all_metrics = {}
    trained_models = {}
    
    for name in MODEL_CONFIG.MODELS:
        if name not in pipelines:
            logger.warning(f"Model {name} not found in pipelines, skipping")
            continue
            
        logger.info(f"\n{'='*50}")
        logger.info(f"Training {name}...")
        logger.info(f"{'='*50}")
        
        pipeline = pipelines[name]
        pipeline.fit(X_train, y_train)
        trained_models[name] = pipeline
        
        metrics = evaluate_model(pipeline, X_test, y_test, name)
        all_metrics[name] = metrics
    
    # Select best model by ROC-AUC (fallback to F1)
    best_model_name = max(
        all_metrics.keys(),
        key=lambda m: all_metrics[m].get("roc_auc", 0) or all_metrics[m]["f1"]
    )
    
    best_model = trained_models[best_model_name]
    best_metrics = all_metrics[best_model_name]
    
    logger.info(f"\n{'='*50}")
    logger.info(f"BEST MODEL: {best_model_name}")
    logger.info(f"{'='*50}")
    logger.info(f"ROC-AUC: {best_metrics.get('roc_auc', 'N/A')}")
    logger.info(f"F1:      {best_metrics['f1']:.4f}")
    
    # Save best model
    PATHS.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, PATHS.MODEL_PATH)
    logger.info(f"Saved best model to {PATHS.MODEL_PATH}")
    
    # Save metrics
    metrics_output = {
        "best_model": best_model_name,
        "all_metrics": all_metrics,
        "feature_schema": schema,
        "train_cutoff": MODEL_CONFIG.TRAIN_CUTOFF_DATE,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "target_distribution_train": y_train.value_counts().to_dict(),
        "target_distribution_test": y_test.value_counts().to_dict(),
    }
    
    with open(PATHS.METRICS_PATH, "w") as f:
        json.dump(metrics_output, f, indent=2)
    logger.info(f"Saved metrics to {PATHS.METRICS_PATH}")
    
    # Save feature schema
    with open(PATHS.FEATURE_SCHEMA_PATH, "w") as f:
        json.dump(schema, f, indent=2)
    logger.info(f"Saved feature schema to {PATHS.FEATURE_SCHEMA_PATH}")
    
    return best_model, all_metrics, schema


def load_model(model_path: Path = None) -> Pipeline:
    """
    Load a saved model pipeline.
    
    Args:
        model_path: Path to model file (default: configured path)
        
    Returns:
        Fitted Pipeline
    """
    if model_path is None:
        model_path = PATHS.MODEL_PATH
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Run train_models() first.")
    
    model = joblib.load(model_path)
    logger.info(f"Loaded model from {model_path}")
    return model


def load_metrics(metrics_path: Path = None) -> dict:
    """Load saved metrics."""
    if metrics_path is None:
        metrics_path = PATHS.METRICS_PATH
    
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics not found at {metrics_path}")
    
    with open(metrics_path, "r") as f:
        return json.load(f)


def load_feature_schema(schema_path: Path = None) -> dict:
    """Load saved feature schema."""
    if schema_path is None:
        schema_path = PATHS.FEATURE_SCHEMA_PATH
    
    if not schema_path.exists():
        raise FileNotFoundError(f"Feature schema not found at {schema_path}")
    
    with open(schema_path, "r") as f:
        return json.load(f)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    try:
        best_model, all_metrics, schema = train_models()
        print(f"\n✅ Training complete!")
        print(f"Best model: {best_model}")
        print(f"Metrics saved to {PATHS.METRICS_PATH}")
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("Please run `python src/clean_data.py` first to generate the master dataset.")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()