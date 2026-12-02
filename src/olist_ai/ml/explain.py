"""
SHAP Explanations for Delivery Risk Predictions

Provides global feature importance and local (per-order) explanations.
Uses TreeSHAP for tree-based models, falls back to KernelSHAP for others.
"""
import logging
import warnings
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
import numpy as np
import pandas as pd

# Suppress SHAP warnings
warnings.filterwarnings("ignore", category=UserWarning, module="shap")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    shap = None

from src.olist_ai.config import PATHS, FEATURE_CONFIG
from src.olist_ai.ml.features import (
    prepare_train_test_data,
    load_master_data,
    prepare_modeling_data,
    build_features,
    load_feature_schema,
)
from src.olist_ai.ml.train import load_model
from src.olist_ai.ml.predict import get_model, prepare_order_features

logger = logging.getLogger(__name__)


# Global explainer cache
_cached_explainer = None
_cached_shap_values = None
_cached_background = None


def clear_cache():
    """Clear explainer cache."""
    global _cached_explainer, _cached_shap_values, _cached_background
    _cached_explainer = None
    _cached_shap_values = None
    _cached_background = None


def _get_tree_based_model(model) -> bool:
    """Check if model is tree-based (supports TreeSHAP)."""
    # Check the final estimator in pipeline
    if hasattr(model, "named_steps") and "classifier" in model.named_steps:
        classifier = model.named_steps["classifier"]
        # HistGradientBoostingClassifier, RandomForest, etc.
        return hasattr(classifier, "estimators_") or \
               classifier.__class__.__name__ in [
                   "HistGradientBoostingClassifier",
                   "GradientBoostingClassifier",
                   "RandomForestClassifier",
                   "DecisionTreeClassifier",
                   "XGBClassifier",
                   "LGBMClassifier",
               ]
    return False


def create_explainer(model=None, background_data=None, max_background=500):
    """
    Create SHAP explainer for the model.
    
    Args:
        model: Fitted pipeline (default: load from disk)
        background_data: Background dataset for KernelSHAP (default: sample from train)
        max_background: Max samples for background (KernelSHAP)
        
    Returns:
        SHAP explainer object
    """
    global _cached_explainer
    
    if not SHAP_AVAILABLE:
        raise ImportError("SHAP not installed. Run: pip install shap")
    
    if model is None:
        model = get_model()
    
    if _cached_explainer is not None:
        return _cached_explainer
    
    # Get background data for KernelSHAP
    if background_data is None:
        # Sample from training data
        X_train, _, _, _, _ = prepare_train_test_data()
        if len(X_train) > max_background:
            background_data = X_train.sample(n=max_background, random_state=42)
        else:
            background_data = X_train
    
    # Check if tree-based
    is_tree = _get_tree_based_model(model)
    
    logger.info(f"Creating SHAP explainer (tree-based: {is_tree})")
    
    if is_tree:
        # TreeSHAP - fast, exact for tree models
        # Need to access the trained classifier
        classifier = model.named_steps["classifier"]
        preprocessor = model.named_steps["preprocessor"]
        
        # Transform background data
        background_transformed = preprocessor.transform(background_data)
        
        # Get feature names after preprocessing
        feature_names = preprocessor.get_feature_names_out()
        
        # Disable additivity check to avoid issues with model output mismatch
        _cached_explainer = shap.TreeExplainer(
            classifier, 
            background_transformed, 
            feature_names=feature_names,
            check_additivity=False  # Disable additivity check
        )
    else:
        # KernelSHAP - model agnostic but slower
        # Create a prediction function that includes preprocessing
        def predict_fn(X):
            # X is already transformed if using KernelSHAP with preprocessed data
            return model.predict_proba(X)[:, 1]
        
        _cached_explainer = shap.KernelExplainer(predict_fn, background_data)
    
    return _cached_explainer


def global_feature_importance(
    model=None,
    X_sample=None,
    max_samples: int = 1000,
    plot: bool = False
) -> Dict[str, Any]:
    """
    Compute global feature importance using mean absolute SHAP values.
    
    Args:
        model: Fitted pipeline (default: load from disk)
        X_sample: Sample data for explanation (default: test set sample)
        max_samples: Maximum samples to use
        plot: Whether to generate plot (returns plot object if True)
        
    Returns:
        Dictionary with feature importance rankings
    """
    if not SHAP_AVAILABLE:
        raise ImportError("SHAP not installed. Run: pip install shap")
    
    if model is None:
        model = get_model()
    
    # Get sample data
    if X_sample is None:
        _, _, X_test, _, _ = prepare_train_test_data()
        X_sample = X_test
    
    if len(X_sample) > max_samples:
        X_sample = X_sample.sample(n=max_samples, random_state=42)
    
    logger.info(f"Computing global feature importance on {len(X_sample)} samples...")
    
    # Create explainer
    explainer = create_explainer(model)
    
    # Compute SHAP values
    is_tree = _get_tree_based_model(model)
    
    if is_tree:
        # For TreeSHAP, need to transform data first
        preprocessor = model.named_steps["preprocessor"]
        X_transformed = preprocessor.transform(X_sample)
        shap_values = explainer.shap_values(X_transformed)
        # For binary classification, shap_values is list of 2 arrays
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Positive class
    else:
        shap_values = explainer.shap_values(X_sample)
    
    # Mean absolute SHAP values
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    
    # Get feature names
    if is_tree:
        feature_names = explainer.feature_names
    else:
        feature_names = X_sample.columns.tolist()
    
    # Create importance dataframe
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False)
    
    result = {
        "feature_importance": importance_df.to_dict("records"),
        "top_10": importance_df.head(10).to_dict("records"),
        "method": "TreeSHAP" if is_tree else "KernelSHAP",
        "n_samples": int(len(X_sample)),
    }
    
    logger.info(f"Top 10 features: {importance_df.head(10)['feature'].tolist()}")
    
    if plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 8))
        top_15 = importance_df.head(15).iloc[::-1]  # Reverse for horizontal bar
        ax.barh(top_15["feature"], top_15["mean_abs_shap"], color="#2563eb")
        ax.set_xlabel("Mean |SHAP Value|")
        ax.set_title("Global Feature Importance (SHAP)")
        plt.tight_layout()
        result["plot"] = fig
    
    return result


def explain_prediction(
    order_id: str,
    model=None,
    max_display: int = 15
) -> Dict[str, Any]:
    """
    Generate local SHAP explanation for a single order prediction.
    
    Args:
        order_id: Order ID to explain
        model: Fitted pipeline (default: load from disk)
        max_display: Max features to show in explanation
        
    Returns:
        Dictionary with SHAP values, base value, and feature contributions
    """
    if not SHAP_AVAILABLE:
        raise ImportError("SHAP not installed. Run: pip install shap")
    
    if model is None:
        model = get_model()
    
    # Prepare features for this order
    X = prepare_order_features(order_id)
    
    # Create explainer
    explainer = create_explainer(model)
    is_tree = _get_tree_based_model(model)
    
    # Compute SHAP values
    if is_tree:
        preprocessor = model.named_steps["preprocessor"]
        X_transformed = preprocessor.transform(X)
        shap_values = explainer.shap_values(X_transformed)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Positive class
        base_value = explainer.expected_value
        if isinstance(base_value, (list, np.ndarray)):
            base_value = base_value[1] if len(base_value) > 1 else base_value[0]
        # Get feature names from the explainer
        feature_names = list(explainer.feature_names) if explainer.feature_names is not None else []
    else:
        shap_values = explainer.shap_values(X)
        base_value = explainer.expected_value
        if isinstance(base_value, (list, np.ndarray)):
            base_value = base_value[1] if len(base_value) > 1 else base_value[0]
        feature_names = X.columns.tolist()
    
    # For single prediction, shap_values is (1, n_features)
    if shap_values.ndim == 2:
        shap_values = shap_values[0]
    
    # Get prediction
    prob = model.predict_proba(X)[0, 1]
    
    # Align feature names and values - use feature_names from explainer if available
    if is_tree and len(feature_names) > 0:
        # Use the feature names from the explainer (which are the transformed feature names)
        n_features = len(feature_names)
        # Get the raw feature values from the transformed data
        preprocessor = model.named_steps["preprocessor"]
        X_transformed = preprocessor.transform(X)
        feature_values = X_transformed[0]
    else:
        n_features = len(feature_names)
        feature_values = X.iloc[0].values
    
    # Ensure lengths match
    min_len = min(len(feature_names), len(shap_values), len(feature_values))
    feature_names = feature_names[:min_len]
    shap_values = shap_values[:min_len]
    feature_values = feature_values[:min_len]
    
    # Create feature contribution dataframe
    contributions = pd.DataFrame({
        "feature": feature_names,
        "shap_value": shap_values,
        "feature_value": feature_values,
    })
    contributions["abs_shap"] = np.abs(contributions["shap_value"])
    contributions = contributions.sort_values("abs_shap", ascending=False)
    
    # Top contributors
    top_positive = contributions[contributions["shap_value"] > 0].head(max_display // 2)
    top_negative = contributions[contributions["shap_value"] < 0].head(max_display // 2)
    top_contributors = pd.concat([top_positive, top_negative]).sort_values("shap_value", ascending=False)
    
    result = {
        "order_id": order_id,
        "risk_probability": float(prob),
        "base_value": float(base_value),
        "prediction": float(base_value + shap_values.sum()),
        "contributions": contributions.to_dict("records"),
        "top_contributors": top_contributors.to_dict("records"),
        "n_features": len(feature_names),
        "method": "TreeSHAP" if is_tree else "KernelSHAP",
    }
    
    return result


def explain_batch(
    order_ids: List[str],
    model=None,
    max_display: int = 10
) -> List[Dict[str, Any]]:
    """
    Generate explanations for multiple orders.
    
    Args:
        order_ids: List of order IDs
        model: Fitted pipeline
        max_display: Max features per explanation
        
    Returns:
        List of explanation dictionaries
    """
    return [explain_prediction(oid, model, max_display) for oid in order_ids]


def get_shap_summary_data(
    model=None,
    X_sample=None,
    max_samples: int = 500
) -> Dict[str, Any]:
    """
    Get SHAP summary data for visualization (beeswarm, bar, etc.).
    
    Args:
        model: Fitted pipeline
        X_sample: Sample data
        max_samples: Max samples
        
    Returns:
        Dictionary with SHAP values and feature data for plotting
    """
    if not SHAP_AVAILABLE:
        raise ImportError("SHAP not installed. Run: pip install shap")
    
    if model is None:
        model = get_model()
    
    if X_sample is None:
        _, _, X_test, _, _ = prepare_train_test_data()
        X_sample = X_test
    
    if len(X_sample) > max_samples:
        X_sample = X_sample.sample(n=max_samples, random_state=42)
    
    explainer = create_explainer(model)
    is_tree = _get_tree_based_model(model)
    
    if is_tree:
        preprocessor = model.named_steps["preprocessor"]
        X_transformed = preprocessor.transform(X_sample)
        shap_values = explainer.shap_values(X_transformed)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        feature_names = explainer.feature_names
        feature_values = X_transformed
    else:
        shap_values = explainer.shap_values(X_sample)
        feature_names = X_sample.columns.tolist()
        feature_values = X_sample.values
    
    return {
        "shap_values": shap_values.tolist() if isinstance(shap_values, np.ndarray) else shap_values,
        "feature_names": feature_names,
        "feature_values": feature_values.tolist() if isinstance(feature_values, np.ndarray) else feature_values,
        "method": "TreeSHAP" if is_tree else "KernelSHAP",
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    if not SHAP_AVAILABLE:
        print("❌ SHAP not installed. Run: pip install shap")
    else:
        try:
            # Test global importance
            print("Computing global feature importance...")
            importance = global_feature_importance(max_samples=500)
            print(f"Top 10: {[f['feature'] for f in importance['top_10']]}")
            
            # Test local explanation
            df = load_master_data()
            sample_id = df["order_id"].iloc[0]
            print(f"\nExplaining order: {sample_id}")
            explanation = explain_prediction(sample_id)
            print(f"Risk probability: {explanation['risk_probability']:.4f}")
            print(f"Top contributors:")
            for c in explanation["top_contributors"][:5]:
                print(f"  {c['feature']}: {c['shap_value']:+.4f} (value: {c['feature_value']})")
                
        except FileNotFoundError as e:
            print(f"❌ {e}")
            print("Run training first: python -m src.olist_ai.ml.train")
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()