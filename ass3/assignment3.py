"""Assignment 3: Decision Tree Classification for Graduate Admission Prediction

Dataset: Admission_Predict.csv (place in the same folder). Typical columns include:
 GRE Score, TOEFL Score, University Rating, SOP, LOR , CGPA, Research, Chance of Admit

Target: Admitted (binary). We derive it from Chance of Admit column if no explicit 'Admitted' provided.
Assumption: If Chance of Admit >= threshold (default 0.75) => Admitted = 1 else 0.

Tasks:
 - Data Preprocessing (rename/clean columns, derive target, optional encoding)
 - Train/Test Split
 - Train Decision Tree Classifier (features: GRE Score, CGPA by default; option to extend)
 - Evaluate with Accuracy, Precision, Recall, F1, Confusion Matrix, Classification Report
 - Save artifacts: metrics.json, confusion_matrix.csv, feature_importances.csv, model.joblib

CLI Arguments:
 --threshold FLOAT (default 0.75)
 --test-size FLOAT (default 0.25)
 --max-depth INT (optional tree depth)
 --features MODE ('basic' => GRE+CGPA, 'all' => use all numeric predictors)

Usage:
  python assignment3.py --threshold 0.7 --features all --max-depth 5
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

try:
    from sklearn.tree import DecisionTreeClassifier, export_text
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        confusion_matrix, classification_report
    )
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False

DATA_FILE = Path(__file__).parent / 'Admission_Predict.csv'
OUTPUT_DIR = Path(__file__).parent / 'outputs'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42

# Potential column normalizations
COLUMN_RENAMES = {
    'Chance of Admit': 'ChanceOfAdmit',
    'Chance of Admit ': 'ChanceOfAdmit',  # sometimes trailing space
    'LOR ': 'LOR',
    'SOP ': 'SOP',
}

BASIC_FEATURES = ['GRE Score', 'CGPA']  # focusing on GRE and Academic Score (CGPA)
ALL_NUMERIC_EXCLUDE = {'ChanceOfAdmit', 'Admitted'}

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Decision Tree Admission Classifier')
    p.add_argument('--threshold', type=float, default=0.75, help='Probability threshold for positive class')
    p.add_argument('--test-size', type=float, default=0.25, help='Test set proportion (0-1)')
    p.add_argument('--max-depth', type=int, default=None, help='Max depth of the decision tree')
    p.add_argument('--features', type=str, default='basic', choices=['basic','all'], help='Feature set to use')
    return p.parse_args()


def load_and_preprocess(threshold: float) -> pd.DataFrame:
    if not DATA_FILE.exists():
        print(f"ERROR: Dataset not found at {DATA_FILE}", file=sys.stderr)
        sys.exit(1)
    df = pd.read_csv(DATA_FILE)

    # Normalize column names
    new_cols = {}
    for c in df.columns:
        if c in COLUMN_RENAMES:
            new_cols[c] = COLUMN_RENAMES[c]
    if new_cols:
        df = df.rename(columns=new_cols)

    # If Admitted column already exists (0/1), ensure dtype; else derive from ChanceOfAdmit
    if 'Admitted' in df.columns:
        df['Admitted'] = df['Admitted'].astype(int)
    else:
        if 'ChanceOfAdmit' not in df.columns:
            print("ERROR: Could not find 'Chance of Admit' or equivalent column.", file=sys.stderr)
            sys.exit(1)
        df['Admitted'] = (df['ChanceOfAdmit'] >= threshold).astype(int)

    return df


def select_features(df: pd.DataFrame, mode: str) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    if mode == 'basic':
        missing = [c for c in BASIC_FEATURES if c not in df.columns]
        if missing:
            print(f"ERROR: Missing basic features: {missing}", file=sys.stderr)
            sys.exit(1)
        X = df[BASIC_FEATURES].copy()
        feature_names = BASIC_FEATURES
    else:
        # Use all numeric except target & probability
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        feature_names = [c for c in numeric_cols if c not in ALL_NUMERIC_EXCLUDE]
        X = df[feature_names].copy()
    y = df['Admitted'].copy()
    return X, y, feature_names


def train_test_split_df(X: pd.DataFrame, y: pd.Series, test_size: float, seed: int = RANDOM_STATE):
    # Manual split to avoid requiring sklearn train_test_split explicitly (though sklearn is already a dependency)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X))
    rng.shuffle(idx)
    split = int(len(idx) * (1 - test_size))
    train_idx, test_idx = idx[:split], idx[split:]
    return (
        X.iloc[train_idx].reset_index(drop=True),
        X.iloc[test_idx].reset_index(drop=True),
        y.iloc[train_idx].reset_index(drop=True),
        y.iloc[test_idx].reset_index(drop=True),
    )


def train_decision_tree(X_train: pd.DataFrame, y_train: pd.Series, max_depth: int | None):
    if not SKLEARN_AVAILABLE:
        print("ERROR: scikit-learn is required for DecisionTreeClassifier. Please install scikit-learn.", file=sys.stderr)
        sys.exit(1)
    clf = DecisionTreeClassifier(max_depth=max_depth, random_state=RANDOM_STATE)
    clf.fit(X_train, y_train)
    return clf


def evaluate_model(clf, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = clf.predict(X_test)
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
    }
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)
    return metrics, cm, report, y_pred


def save_artifacts(metrics: dict, cm: np.ndarray, feature_names: List[str], clf, report: str):
    metrics_path = OUTPUT_DIR / 'metrics.json'
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    cm_path = OUTPUT_DIR / 'confusion_matrix.csv'
    pd.DataFrame(cm, index=['Actual_0','Actual_1'], columns=['Pred_0','Pred_1']).to_csv(cm_path)

    feat_imp_path = OUTPUT_DIR / 'feature_importances.csv'
    if hasattr(clf, 'feature_importances_'):
        pd.DataFrame({'feature': feature_names, 'importance': clf.feature_importances_}).sort_values('importance', ascending=False).to_csv(feat_imp_path, index=False)

    report_path = OUTPUT_DIR / 'classification_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)

    if JOBLIB_AVAILABLE:
        model_path = OUTPUT_DIR / 'decision_tree_model.joblib'
        joblib.dump(clf, model_path)

    # Optional textual tree
    if SKLEARN_AVAILABLE:
        tree_text = export_text(clf, feature_names=feature_names)
        with open(OUTPUT_DIR / 'tree_structure.txt', 'w', encoding='utf-8') as f:
            f.write(tree_text)

    print(f"Saved metrics to {metrics_path}")
    print(f"Saved confusion matrix to {cm_path}")
    if hasattr(clf, 'feature_importances_'):
        print(f"Saved feature importances to {feat_imp_path}")
    if JOBLIB_AVAILABLE:
        print("Saved model to decision_tree_model.joblib")
    print("Saved classification report and tree structure.")


def main():
    args = parse_args()
    print("=== Admission Decision Tree Classifier ===")
    print(f"Threshold: {args.threshold} | Test Size: {args.test_size} | Max Depth: {args.max_depth} | Feature Mode: {args.features}")

    if not SKLEARN_AVAILABLE:
        print("scikit-learn not installed. Install with: python -m pip install scikit-learn", file=sys.stderr)
        sys.exit(1)

    df = load_and_preprocess(args.threshold)
    print(f"Loaded dataset with shape {df.shape}")

    X, y, feature_names = select_features(df, args.features)
    print(f"Using features: {feature_names}")

    X_train, X_test, y_train, y_test = train_test_split_df(X, y, test_size=args.test_size)
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    clf = train_decision_tree(X_train, y_train, args.max_depth)

    metrics, cm, report, y_pred = evaluate_model(clf, X_test, y_test)
    print("\nEvaluation Metrics:")
    for k,v in metrics.items():
        print(f"  {k}: {v:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:\n", report)

    save_artifacts(metrics, cm, feature_names, clf, report)
    print("\nDone.")

if __name__ == '__main__':
    main()
