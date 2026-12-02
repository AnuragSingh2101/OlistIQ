"""
ML Model Evaluation for OlistIQ AI

Comprehensive evaluation of delivery risk prediction model.
"""
import json
import logging
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve, average_precision_score
)
import matplotlib.pyplot as plt

from src.olist_ai.config import PATHS, MODEL_CONFIG
from src.olist_ai.ml.features import prepare_train_test_data
from src.olist_ai.ml.train import load_model, load_metrics

logger = logging.getLogger(__name__)


def evaluate_model_comprehensive() -> Dict[str, Any]:
    """
    Run comprehensive evaluation on test set.
    
    Returns:
        Dictionary with all evaluation metrics
    """
    # Load test data
    X_train, y_train, X_test, y_test, schema = prepare_train_test_data()
    
    # Load model
    model = load_model()
    
    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # Basic metrics
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "average_precision": float(average_precision_score(y_test, y_proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
    }
    
    # Per-class metrics
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    metrics["true_negatives"] = int(tn)
    metrics["false_positives"] = int(fp)
    metrics["false_negatives"] = int(fn)
    metrics["true_positives"] = int(tp)
    metrics["specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    metrics["npv"] = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0  # Negative Predictive Value
    
    # Baseline comparison (DummyClassifier)
    from sklearn.dummy import DummyClassifier
    dummy = DummyClassifier(strategy="stratified", random_state=MODEL_CONFIG.RANDOM_STATE)
    dummy.fit(X_train, y_train)
    dummy_pred = dummy.predict(X_test)
    dummy_proba = dummy.predict_proba(X_test)[:, 1]
    
    metrics["baseline"] = {
        "accuracy": float(accuracy_score(y_test, dummy_pred)),
        "precision": float(precision_score(y_test, dummy_pred, zero_division=0)),
        "recall": float(recall_score(y_test, dummy_pred, zero_division=0)),
        "f1": float(f1_score(y_test, dummy_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, dummy_proba)),
    }
    
    # Improvement over baseline
    metrics["improvement"] = {
        "accuracy": metrics["accuracy"] - metrics["baseline"]["accuracy"],
        "f1": metrics["f1"] - metrics["baseline"]["f1"],
        "roc_auc": metrics["roc_auc"] - metrics["baseline"]["roc_auc"],
    }
    
    # Probability calibration (reliability)
    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(y_proba, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)
    
    calibration = []
    for i in range(n_bins):
        mask = bin_indices == i
        if mask.sum() > 0:
            calibration.append({
                "bin": f"{bin_edges[i]:.1f}-{bin_edges[i+1]:.1f}",
                "mean_predicted": float(y_proba[mask].mean()),
                "actual_rate": float(y_test[mask].mean()),
                "count": int(mask.sum())
            })
    
    metrics["calibration"] = calibration
    
    # Feature importance (from model if available)
    try:
        classifier = model.named_steps["classifier"]
        if hasattr(classifier, "feature_importances_"):
            preprocessor = model.named_steps["preprocessor"]
            feature_names = preprocessor.get_feature_names_out()
            importances = classifier.feature_importances_
            feat_imp = pd.DataFrame({
                "feature": feature_names,
                "importance": importances
            }).sort_values("importance", ascending=False)
            metrics["feature_importance"] = feat_imp.head(20).to_dict("records")
    except Exception:
        pass
    
    logger.info(f"Evaluation complete: ROC-AUC={metrics['roc_auc']:.4f}, F1={metrics['f1']:.4f}")
    
    return metrics


def generate_evaluation_plots(metrics: Dict[str, Any], output_dir: Path):
    """Generate evaluation visualizations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Confusion Matrix
    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=[0, 1], yticks=[0, 1],
           xticklabels=['On-Time', 'Late'], yticklabels=['On-Time', 'Late'],
           title='Confusion Matrix', ylabel='True Label', xlabel='Predicted Label')
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(2):
        for j in range(2):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black")
    
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()
    
    # Calibration Plot
    cal = metrics["calibration"]
    if cal:
        fig, ax = plt.subplots(figsize=(6, 5))
        bins = [c["bin"] for c in cal]
        mean_pred = [c["mean_predicted"] for c in cal]
        actual = [c["actual_rate"] for c in cal]
        counts = [c["count"] for c in cal]
        
        x = range(len(bins))
        ax.bar(x, mean_pred, alpha=0.5, label='Mean Predicted', width=0.4, align='edge')
        ax.bar(x, actual, alpha=0.5, label='Actual Rate', width=-0.4, align='edge')
        ax.plot([0, len(bins)-1], [0, 1], 'k--', label='Perfect Calibration')
        ax.set_xticks(x)
        ax.set_xticklabels(bins, rotation=45)
        ax.set_xlabel('Probability Bin')
        ax.set_ylabel('Rate')
        ax.set_title('Calibration Plot (Reliability Diagram)')
        ax.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "calibration.png", dpi=150)
        plt.close()
    
    # ROC Curve (need to compute)
    from sklearn.metrics import roc_curve
    X_train, y_train, X_test, y_test, _ = prepare_train_test_data()
    model = load_model()
    y_proba = model.predict_proba(X_test)[:, 1]
    
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f'Model (AUC = {metrics["roc_auc"]:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', label='Random')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve')
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=150)
    plt.close()
    
    # Precision-Recall Curve
    from sklearn.metrics import precision_recall_curve
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    avg_prec = metrics["average_precision"]
    
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, label=f'Model (AP = {avg_prec:.3f})')
    ax.axhline(y=y_test.mean(), color='k', linestyle='--', label=f'Baseline (AP = {y_test.mean():.3f})')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve')
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "pr_curve.png", dpi=150)
    plt.close()
    
    logger.info(f"Plots saved to {output_dir}")


def save_evaluation_results(metrics: Dict[str, Any], output_path: Path = None):
    """Save evaluation results to JSON."""
    if output_path is None:
        output_path = PATHS.ARTIFACTS / "ml_evaluation_results.json"
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"Evaluation results saved to {output_path}")


def main():
    """Run evaluation and save results."""
    logging.basicConfig(level=logging.INFO)
    
    try:
        metrics = evaluate_model_comprehensive()
        
        # Print summary
        print("\n" + "="*60)
        print("ML MODEL EVALUATION RESULTS")
        print("="*60)
        print(f"Accuracy:     {metrics['accuracy']:.4f}")
        print(f"Precision:    {metrics['precision']:.4f}")
        print(f"Recall:       {metrics['recall']:.4f}")
        print(f"F1 Score:     {metrics['f1']:.4f}")
        print(f"ROC-AUC:      {metrics['roc_auc']:.4f}")
        print(f"Avg Precision: {metrics['average_precision']:.4f}")
        print(f"\nBaseline Comparison:")
        print(f"  Baseline F1:     {metrics['baseline']['f1']:.4f}")
        print(f"  Model F1:        {metrics['f1']:.4f}")
        print(f"  Improvement:     {metrics['improvement']['f1']:+.4f}")
        print(f"\nConfusion Matrix:")
        cm = np.array(metrics['confusion_matrix'])
        print(f"  TN={cm[0,0]} FP={cm[0,1]}")
        print(f"  FN={cm[1,0]} TP={cm[1,1]}")
        
        # Save results
        save_evaluation_results(metrics)
        
        # Generate plots
        plots_dir = PATHS.ARTIFACTS / "evaluation_plots"
        generate_evaluation_plots(metrics, plots_dir)
        
        print(f"\n✅ Evaluation complete! Results saved to {PATHS.ARTIFACTS}")
        
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()