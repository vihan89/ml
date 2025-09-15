"""Assignment 1: Data Preparation & Basic Metrics

Dataset: Heart.csv (place in same folder as this script).
Tasks:
 a) Shape of data
 b) Missing values
 c) Data types per column
 d) Zero counts per numeric column
 e) Mean age of patients
 f) Extract subset [Age, Sex, ChestPain, RestBP, Chol] and split 75% train / 25% test
 g) From given COVID test scenario construct confusion matrix and compute Accuracy, Precision, Recall, F1

Confusion Matrix Scenario:
 Predicted Positive = 100
 True Positive (TP) = 45
 Actual Positive = 50
 Total Samples = 500
 Derived: FP=55, FN=5, TN=395

Outputs:
 - Prints summaries
 - Saves subset splits: train_subset.csv, test_subset.csv
 - Saves metrics JSON for confusion matrix scenario: covid_metrics.json
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import List, Dict
import sys

import pandas as pd
import numpy as np

DATA_FILE = Path(__file__).parent / 'Heart.csv'
RANDOM_STATE = 42

# Column canonical names mapping possibilities (lowercase variants)
CANONICAL_MAP = {
    'age': 'Age',
    'sex': 'Sex',
    'cp': 'ChestPain', 'chestpain':'ChestPain', 'chest_pain':'ChestPain',
    'trestbps': 'RestBP', 'restbp':'RestBP', 'restingbp':'RestBP',
    'chol': 'Chol', 'cholesterol':'Chol'
}
REQUIRED_SUBSET = ['Age','Sex','ChestPain','RestBP','Chol']


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"ERROR: Dataset not found at {path}", file=sys.stderr)
        sys.exit(1)
    df = pd.read_csv(path)
    # Normalize columns to canonical forms if possible
    new_cols = {}
    for c in df.columns:
        key = c.lower().strip()
        if key in CANONICAL_MAP:
            new_cols[c] = CANONICAL_MAP[key]
    if new_cols:
        df = df.rename(columns=new_cols)
    return df


def summarize_missing(df: pd.DataFrame) -> pd.DataFrame:
    missing = df.isna().sum()
    pct = (missing/len(df))*100
    return pd.DataFrame({'missing_count': missing, 'missing_percent': pct}).sort_values('missing_count', ascending=False)


def zero_counts(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    zero_data = []
    for c in numeric_cols:
        zero_count = int((df[c] == 0).sum())
        zero_data.append({'column': c, 'zero_count': zero_count})
    
    if not zero_data:
        return pd.DataFrame(columns=['column', 'zero_count'])
    
    result_df = pd.DataFrame(zero_data).set_index('column')
    return result_df.sort_values('zero_count', ascending=False)


def compute_confusion_metrics(tp:int, fp:int, fn:int, tn:int) -> Dict[str,float]:
    total = tp+fp+fn+tn
    accuracy = (tp+tn)/total if total else float('nan')
    precision = tp/(tp+fp) if (tp+fp) else float('nan')
    recall = tp/(tp+fn) if (tp+fn) else float('nan')
    f1 = (2*precision*recall)/(precision+recall) if (precision+recall) else float('nan')
    return {
        'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1)
    }


def train_test_split_dataframe(df: pd.DataFrame, test_size: float=0.25, seed: int=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(df))
    rng.shuffle(idx)
    split_point = int(len(idx)*(1-test_size))
    train_idx = idx[:split_point]
    test_idx = idx[split_point:]
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


def main():
    print("=== Assignment 1: Data Preparation ===")
    df = load_dataset(DATA_FILE)

    # a) Shape
    print(f"\n[a] Shape: {df.shape} (rows, columns)")

    # b) Missing values
    missing_df = summarize_missing(df)
    print("\n[b] Missing Values:")
    if missing_df['missing_count'].sum() > 0:
        print(missing_df[missing_df['missing_count'] > 0])
    else:
        print("No missing values found.")

    # c) Data types
    print("\n[c] Data Types:")
    print(df.dtypes)

    # d) Zero counts
    zeros_df = zero_counts(df)
    print("\n[d] Zero Counts (numeric columns):")
    if len(zeros_df) > 0:
        print(zeros_df)
    else:
        print("No numeric columns found.")

    # e) Mean age
    if 'Age' not in df.columns:
        print("\nColumn 'Age' not found after normalization.", file=sys.stderr)
    else:
        mean_age = df['Age'].dropna().mean()
        print(f"\n[e] Mean Age: {mean_age:.2f}")

    # f) Subset and split
    missing_subset = [c for c in REQUIRED_SUBSET if c not in df.columns]
    if missing_subset:
        print(f"\nMissing required subset columns: {missing_subset}", file=sys.stderr)
        print("Available columns:", list(df.columns))
    
    available_subset_cols = [c for c in REQUIRED_SUBSET if c in df.columns]
    if available_subset_cols:
        subset_df = df[available_subset_cols].copy()
        print(f"\n[f] Subset columns present: {list(subset_df.columns)}")
        train_df, test_df = train_test_split_dataframe(subset_df, test_size=0.25)
        print(f"Train shape: {train_df.shape}; Test shape: {test_df.shape}")

        # Save splits
        train_out = Path(__file__).parent / 'train_subset.csv'
        test_out = Path(__file__).parent / 'test_subset.csv'
        train_df.to_csv(train_out, index=False)
        test_df.to_csv(test_out, index=False)
        print(f"Saved train subset to {train_out.name}, test subset to {test_out.name}")
    else:
        print("\n[f] No required subset columns found. Cannot create train/test split.")

    # g) Confusion matrix scenario
    print("\n[g] Confusion Matrix Scenario Metrics:")
    print("Given:")
    print("  Predicted Positive = 100")
    print("  True Positive (TP) = 45")
    print("  Actual Positive = 50")
    print("  Total Samples = 500")
    
    tp = 45
    predicted_positive = 100
    actual_positive = 50
    total_samples = 500
    
    # Calculate derived values
    fp = predicted_positive - tp  # FP = 100 - 45 = 55
    fn = actual_positive - tp     # FN = 50 - 45 = 5
    actual_negative = total_samples - actual_positive  # 500 - 50 = 450
    tn = actual_negative - fp     # TN = 450 - 55 = 395
    
    print(f"\nDerived:")
    print(f"  False Positive (FP) = {fp}")
    print(f"  False Negative (FN) = {fn}")
    print(f"  True Negative (TN) = {tn}")
    
    # Verify calculations
    print(f"\nVerification:")
    print(f"  Predicted Positive (TP + FP) = {tp + fp} ✓")
    print(f"  Actual Positive (TP + FN) = {tp + fn} ✓")
    print(f"  Total Samples (TP + FP + FN + TN) = {tp + fp + fn + tn} ✓")
    
    metrics = compute_confusion_metrics(tp, fp, fn, tn)
    print("\nConfusion Matrix:")
    print("                 Predicted")
    print("               Pos    Neg")
    print(f"Actual Pos    {tp:3d}    {fn:3d}")
    print(f"       Neg    {fp:3d}   {tn:3d}")
    
    print(f"\nMetrics:")
    print(f"  Accuracy:  {metrics['accuracy']:.3f}")
    print(f"  Precision: {metrics['precision']:.3f}")
    print(f"  Recall:    {metrics['recall']:.3f}")
    print(f"  F1 Score:  {metrics['f1']:.3f}")

    # Save metrics JSON
    metrics_out = Path(__file__).parent / 'covid_metrics.json'
    with open(metrics_out, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved confusion matrix metrics to {metrics_out.name}")

    print("\n=== All tasks (a–g) completed ===")

if __name__ == '__main__':
    main()