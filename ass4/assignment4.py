"""Assignment 4: SMS Spam Filtering with Probabilistic and Linear Models

Dataset: SMSSpamCollection (each line: <label>\t<message>)
Labels: ham or spam (convert to 0/1)

Requirements:
 a. Data pre-processing (label encoding, transformations)
 b. Train-test split (stratified)
 c. Apply at least two ML algorithms (Multinomial Naive Bayes, Logistic Regression)
 d. Apply cross-validation and compare performance
 e. Hyperparameter tuning (alpha for NB, C for Logistic Regression) and evaluate

Artifacts produced in ./outputs/:
 - baseline_metrics.json
 - cv_results.json (fixed from cv_results.csv)
 - tuned_metrics.json
 - confusion_matrix_baseline_<model>.csv
 - confusion_matrix_tuned_<model>.csv
 - classification_report_<stage>_<model>.txt
 - best_params.json (fixed from grid_search_summary.json)
 - vocabulary_summary.csv (top tokens by mean tf-idf for spam vs ham)

CLI Examples:
 python assignment4.py --ngram-max 2 --perform-grid
 python assignment4.py --test-size 0.3 --no-clean

"""
from __future__ import annotations
import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Any

import numpy as np
import pandas as pd

try:
    from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
    )
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline
    from sklearn.base import BaseEstimator, TransformerMixin
    SKLEARN_AVAILABLE = True
except ImportError:
    # Create dummy base classes if sklearn is not available
    class BaseEstimator:
        pass
    class TransformerMixin:
        pass
    SKLEARN_AVAILABLE = False

OUTPUT_DIR = Path(__file__).parent / 'outputs'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_FILE = Path(__file__).parent / 'SMSSpamCollection'
RANDOM_STATE = 42

STOP_WORDS = {
    'a','the','and','or','to','of','in','for','on','at','is','it','this','that','be','are','with','as','an','your','you','i'
}

@dataclass
class CleanConfig:
    lower: bool = True
    remove_punct: bool = True
    remove_numbers: bool = True
    strip_stop: bool = True

class TextCleaner(BaseEstimator, TransformerMixin):
    def __init__(self, config: CleanConfig):
        self.config = config
    
    def fit(self, X, y=None):  # noqa: N802 (sklearn interface)
        # Accept and ignore parameters to comply with sklearn's transformer API
        return self
    
    def transform(self, X):  # noqa: N802
        return [self._clean(t) for t in X]
    
    def _clean(self, text: str) -> str:
        if self.config.lower:
            text = text.lower()
        if self.config.remove_punct:
            # Simplified punctuation removal (Python re does not support \p{Punct})
            text = re.sub(r"[^a-z0-9 ]+", " ", text)
        if self.config.remove_numbers:
            text = re.sub(r"\d+", " ", text)
        tokens = text.split()
        if self.config.strip_stop:
            tokens = [t for t in tokens if t not in STOP_WORDS]
        return " ".join(tokens)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='SMS Spam Filtering Assignment')
    ap.add_argument('--test-size', type=float, default=0.25, help='Test size proportion (0-1)')
    ap.add_argument('--threshold', type=float, default=0.5, help='Probability threshold for classification (logistic only)')
    ap.add_argument('--ngram-max', type=int, default=1, help='Max n-gram length for TF-IDF')
    ap.add_argument('--min-df', type=int, default=1, help='Minimum document frequency for TF-IDF')
    ap.add_argument('--perform-grid', action='store_true', help='Run hyperparameter tuning')
    ap.add_argument('--no-clean', action='store_true', help='Disable text cleaning (use raw text)')
    ap.add_argument('--cv-folds', type=int, default=5, help='Number of CV folds')
    return ap.parse_args()


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"ERROR: dataset not found at {path}", file=sys.stderr)
        sys.exit(1)
    rows = []
    with path.open('r', encoding='utf-8', errors='ignore') as f:  # Added error handling
        for line in f:
            parts = line.rstrip('\n').split('\t', 1)
            if len(parts) != 2:
                continue
            label, message = parts
            rows.append((label.strip(), message.strip()))
    df = pd.DataFrame(rows, columns=['label','message'])
    df['label_num'] = (df['label'].str.lower() == 'spam').astype(int)
    return df


def add_meta_features(df: pd.DataFrame) -> pd.DataFrame:
    df['char_len'] = df['message'].str.len()
    df['word_count'] = df['message'].str.split().apply(len)
    df['avg_word_len'] = df['message'].apply(lambda x: np.mean([len(w) for w in x.split()]) if x.split() else 0)
    return df


def build_pipelines(config: CleanConfig, ngram_max: int, min_df: int):
    cleaner = TextCleaner(config)
    vectorizer = TfidfVectorizer(ngram_range=(1, ngram_max), min_df=min_df)

    nb_pipeline = Pipeline([
        ('clean', cleaner),
        ('tfidf', vectorizer),
        ('clf', MultinomialNB()),
    ])

    lr_pipeline = Pipeline([
        ('clean', cleaner),
        ('tfidf', vectorizer),
        ('clf', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])

    return nb_pipeline, lr_pipeline


def evaluate_model(pipeline, X_train, X_test, y_train, y_test, threshold=0.5) -> Tuple[Dict[str, Any], np.ndarray, str, np.ndarray]:
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    
    # For logistic threshold override
    if hasattr(pipeline.named_steps['clf'], 'predict_proba') and threshold != 0.5:
        probs = pipeline.predict_proba(X_test)[:, 1]
        y_pred_final = (probs >= threshold).astype(int)
    else:
        y_pred_final = y_pred
    
    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred_final)),
        'precision': float(precision_score(y_test, y_pred_final, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred_final, zero_division=0)),
        'f1': float(f1_score(y_test, y_pred_final, zero_division=0)),
    }
    cm = confusion_matrix(y_test, y_pred_final)
    report = classification_report(y_test, y_pred_final, zero_division=0)
    return metrics, cm, report, y_pred_final


def cross_validate_model(pipeline, x_values, y, folds: int) -> Dict[str, float]:
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    accs, precs, recs, f1s = [], [], [], []
    
    for train_idx, test_idx in skf.split(x_values, y):
        x_train_fold = x_values[train_idx]
        x_test_fold = x_values[test_idx]
        y_train_fold = y[train_idx]
        y_test_fold = y[test_idx]
        
        pipeline.fit(x_train_fold, y_train_fold)
        preds = pipeline.predict(x_test_fold)
        
        accs.append(accuracy_score(y_test_fold, preds))
        precs.append(precision_score(y_test_fold, preds, zero_division=0))
        recs.append(recall_score(y_test_fold, preds, zero_division=0))
        f1s.append(f1_score(y_test_fold, preds, zero_division=0))
    
    return {
        'cv_accuracy_mean': float(np.mean(accs)), 
        'cv_accuracy_std': float(np.std(accs)),
        'cv_precision_mean': float(np.mean(precs)), 
        'cv_precision_std': float(np.std(precs)),
        'cv_recall_mean': float(np.mean(recs)), 
        'cv_recall_std': float(np.std(recs)),
        'cv_f1_mean': float(np.mean(f1s)),
        'cv_f1_std': float(np.std(f1s))
    }


def grid_search_models(nb_pipeline, lr_pipeline, X_train, y_train, folds: int):
    # Parameter grids
    nb_params = {
        'tfidf__ngram_range': [(1, 1), (1, 2)],
        'clf__alpha': [0.1, 0.5, 1.0]  # More reasonable alpha values
    }
    lr_params = {
        'tfidf__ngram_range': [(1, 1), (1, 2)],
        'clf__C': [0.1, 1.0, 10.0]  # More reasonable C values
    }
    
    nb_gs = GridSearchCV(nb_pipeline, nb_params, cv=folds, scoring='f1', n_jobs=-1, verbose=1)
    lr_gs = GridSearchCV(lr_pipeline, lr_params, cv=folds, scoring='f1', n_jobs=-1, verbose=1)
    
    print("Running grid search for Naive Bayes...")
    nb_gs.fit(X_train, y_train)
    print("Running grid search for Logistic Regression...")
    lr_gs.fit(X_train, y_train)
    
    return nb_gs, lr_gs


def save_confusion_matrix(cm, path: Path):
    df_cm = pd.DataFrame(cm, index=['Actual_HAM', 'Actual_SPAM'], columns=['Pred_HAM', 'Pred_SPAM'])
    df_cm.to_csv(path)


def save_report(text: str, path: Path):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)


def extract_token_stats(pipeline, texts: List[str], y: np.ndarray, path: Path):
    if 'tfidf' not in pipeline.named_steps:
        return
    
    # Create a fresh pipeline to avoid interference
    from copy import deepcopy
    temp_pipeline = deepcopy(pipeline)
    temp_pipeline.fit(texts, y)
    
    vectorizer = temp_pipeline.named_steps['tfidf']
    x_tfidf = vectorizer.transform(texts)
    vocab = vectorizer.get_feature_names_out()
    
    spam_mask = y == 1
    ham_mask = y == 0
    
    spam_mean = np.asarray(x_tfidf[spam_mask].mean(axis=0)).ravel()
    ham_mean = np.asarray(x_tfidf[ham_mask].mean(axis=0)).ravel()
    
    df_tok = pd.DataFrame({
        'token': vocab,
        'spam_mean_tfidf': spam_mean,
        'ham_mean_tfidf': ham_mean,
        'diff_spam_ham': spam_mean - ham_mean
    }).sort_values('diff_spam_ham', ascending=False)
    
    # Save top 100 tokens for each category
    df_tok_top = pd.concat([
        df_tok.head(50),  # Top spam indicators
        df_tok.tail(50)   # Top ham indicators
    ])
    df_tok_top.to_csv(path, index=False)


def main():
    if not SKLEARN_AVAILABLE:
        print("ERROR: scikit-learn required. Install with: python -m pip install scikit-learn", file=sys.stderr)
        sys.exit(1)
    
    args = parse_args()

    print("=== SMS Spam Filtering Assignment ===")
    print(f"Params: test_size={args.test_size} ngram_max={args.ngram_max} perform_grid={args.perform_grid} clean={not args.no_clean}")

    # Load and preprocess data
    df = load_dataset(DATA_FILE)
    df = add_meta_features(df)
    
    print(f"Dataset loaded: {len(df)} messages")
    print(f"Spam: {df['label_num'].sum()} ({df['label_num'].mean():.2%})")
    print(f"Ham: {(df['label_num'] == 0).sum()} ({(df['label_num'] == 0).mean():.2%})")

    # Extract raw texts & labels
    x_raw = df['message'].values
    y = df['label_num'].values

    # Build pipelines
    clean_config = CleanConfig(
        lower=not args.no_clean, 
        remove_punct=not args.no_clean, 
        remove_numbers=not args.no_clean, 
        strip_stop=not args.no_clean
    )
    nb_pipeline, lr_pipeline = build_pipelines(clean_config, args.ngram_max, args.min_df)

    # Train-test split
    x_train_raw, x_test_raw, y_train, y_test = train_test_split(
        x_raw, y, test_size=args.test_size, random_state=RANDOM_STATE, stratify=y
    )

    print(f"Train set: {len(x_train_raw)} messages")
    print(f"Test set: {len(x_test_raw)} messages")

    # Baseline evaluations
    print("\n=== Baseline Model Evaluation ===")
    nb_metrics, nb_cm, nb_report, _ = evaluate_model(nb_pipeline, x_train_raw, x_test_raw, y_train, y_test)
    lr_metrics, lr_cm, lr_report, _ = evaluate_model(lr_pipeline, x_train_raw, x_test_raw, y_train, y_test, threshold=args.threshold)

    baseline = {
        'naive_bayes': nb_metrics,
        'logistic_regression': lr_metrics
    }
    with open(OUTPUT_DIR / 'baseline_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(baseline, f, indent=2)

    save_confusion_matrix(nb_cm, OUTPUT_DIR / 'confusion_matrix_baseline_nb.csv')
    save_confusion_matrix(lr_cm, OUTPUT_DIR / 'confusion_matrix_baseline_lr.csv')
    save_report(nb_report, OUTPUT_DIR / 'classification_report_baseline_nb.txt')
    save_report(lr_report, OUTPUT_DIR / 'classification_report_baseline_lr.txt')

    # Cross-validation on full data
    print("\n=== Cross-Validation ===")
    nb_cv = cross_validate_model(nb_pipeline, x_raw, y, args.cv_folds)
    lr_cv = cross_validate_model(lr_pipeline, x_raw, y, args.cv_folds)
    cv_summary = {'naive_bayes': nb_cv, 'logistic_regression': lr_cv}
    
    # Fixed: save as JSON not CSV
    with open(OUTPUT_DIR / 'cv_results.json', 'w', encoding='utf-8') as f:
        json.dump(cv_summary, f, indent=2)

    # Hyperparameter tuning (optional)
    if args.perform_grid:
        print("\n=== Hyperparameter Tuning ===")
        nb_gs, lr_gs = grid_search_models(nb_pipeline, lr_pipeline, x_train_raw, y_train, args.cv_folds)
        
        best_params = {
            'naive_bayes': {
                'best_params': nb_gs.best_params_,
                'best_cv_f1': float(nb_gs.best_score_)
            },
            'logistic_regression': {
                'best_params': lr_gs.best_params_,
                'best_cv_f1': float(lr_gs.best_score_)
            }
        }
        
        # Fixed: save as best_params.json as mentioned in docstring
        with open(OUTPUT_DIR / 'best_params.json', 'w', encoding='utf-8') as f:
            json.dump(best_params, f, indent=2)

        # Evaluate tuned models on test set
        print("Evaluating tuned models on test set...")
        nb_best = nb_gs.best_estimator_
        lr_best = lr_gs.best_estimator_
        
        nb_tuned_metrics, nb_tuned_cm, nb_tuned_report, _ = evaluate_model(nb_best, x_train_raw, x_test_raw, y_train, y_test)
        lr_tuned_metrics, lr_tuned_cm, lr_tuned_report, _ = evaluate_model(lr_best, x_train_raw, x_test_raw, y_train, y_test, threshold=args.threshold)
        
        tuned_metrics = {
            'naive_bayes_tuned': nb_tuned_metrics,
            'logistic_regression_tuned': lr_tuned_metrics
        }
        with open(OUTPUT_DIR / 'tuned_metrics.json', 'w', encoding='utf-8') as f:
            json.dump(tuned_metrics, f, indent=2)
        
        save_confusion_matrix(nb_tuned_cm, OUTPUT_DIR / 'confusion_matrix_tuned_nb.csv')
        save_confusion_matrix(lr_tuned_cm, OUTPUT_DIR / 'confusion_matrix_tuned_lr.csv')
        save_report(nb_tuned_report, OUTPUT_DIR / 'classification_report_tuned_nb.txt')
        save_report(lr_tuned_report, OUTPUT_DIR / 'classification_report_tuned_lr.txt')

    # Token statistics (spam vs ham tf-idf means)
    print("\n=== Generating Token Statistics ===")
    extract_token_stats(nb_pipeline, list(x_raw), y, OUTPUT_DIR / 'vocabulary_summary.csv')

    print("\n=== Summary ===")
    print(f"Baseline NB F1: {nb_metrics['f1']:.3f}")
    print(f"Baseline LR F1: {lr_metrics['f1']:.3f}")
    print(f"CV NB F1: {nb_cv['cv_f1_mean']:.3f} ± {nb_cv.get('cv_f1_std', 0):.3f}")
    print(f"CV LR F1: {lr_cv['cv_f1_mean']:.3f} ± {lr_cv.get('cv_f1_std', 0):.3f}")
    
    if args.perform_grid:
        print(f"Best NB F1 (CV): {best_params['naive_bayes']['best_cv_f1']:.3f}")
        print(f"Best LR F1 (CV): {best_params['logistic_regression']['best_cv_f1']:.3f}")
        print(f"Tuned NB F1 (test): {tuned_metrics['naive_bayes_tuned']['f1']:.3f}")
        print(f"Tuned LR F1 (test): {tuned_metrics['logistic_regression_tuned']['f1']:.3f}")
    
    print(f"\nArtifacts saved in: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()