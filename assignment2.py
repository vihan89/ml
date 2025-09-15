"""Assignment 2: Linear Regression on Monthly Average Temperatures (India)
Standalone script version of the Jupyter notebook.
Generates (or loads) monthly temperature data, trains a linear regression model,
computes metrics (MSE, MAE, R2), visualizes regression line (if matplotlib available),
and saves model parameters JSON.
"""
from __future__ import annotations
import json
from pathlib import Path
import math

import numpy as np
import pandas as pd

try:
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    SKLEARN_AVAILABLE = True
except ImportError:  # graceful fallback
    SKLEARN_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    PLOT_AVAILABLE = True
except ImportError:
    PLOT_AVAILABLE = False

DATA_PATH = Path('./data/india_monthly_temps.csv')
OUTPUT_DIR = Path('./outputs')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_or_synthesize(path: Path) -> pd.DataFrame:
    if path.exists():
        df_local = pd.read_csv(path)
        print(f"Loaded data from {path} shape={df_local.shape}")
    else:
        months = np.arange(1, 13)
        base_temps = np.array([18.0, 20.0, 24.0, 28.0, 32.0, 31.0, 29.0, 28.0, 27.0, 25.0, 22.0, 19.0])
        rng = np.random.default_rng(7)
        noise = rng.normal(0, 0.6, size=12)
        temps = base_temps + noise
        df_local = pd.DataFrame({'Month': months, 'AvgTempC': temps})
        print("Data file not found. Generated synthetic monthly temperature dataset.")
    if 'Month' not in df_local.columns or 'AvgTempC' not in df_local.columns:
        raise ValueError("Dataset must contain 'Month' and 'AvgTempC' columns")
    return df_local


def manual_train_test_split(X, y, test_size=0.25, seed=42):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X))
    rng.shuffle(idx)
    split = int(len(idx) * (1 - test_size))
    tr, te = idx[:split], idx[split:]
    return X[tr], X[te], y[tr], y[te]


def train_linear_regression(X_in: np.ndarray, y_in: np.ndarray):
    if SKLEARN_AVAILABLE:
        model = LinearRegression()
        model.fit(X_in, y_in)
        return model, float(model.coef_[0]), float(model.intercept_)
    x = X_in.flatten(); y_local = y_in
    xm, ym = x.mean(), y_local.mean()
    slope_local = ((x - xm) * (y_local - ym)).sum() / ((x - xm) ** 2).sum()
    intercept_local = ym - slope_local * xm

    class ManualModel:
        def __init__(self, a, b):
            self.a = a; self.b = b
        def predict(self, Xl):
            return self.a * Xl.flatten() + self.b

    return ManualModel(slope_local, intercept_local), float(slope_local), float(intercept_local)


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    if SKLEARN_AVAILABLE:
        return {
            'MSE': mean_squared_error(y_true, y_pred),
            'MAE': mean_absolute_error(y_true, y_pred),
            'R2': r2_score(y_true, y_pred)
        }
    res = y_true - y_pred
    mse_local = np.mean(res ** 2)
    mae_local = np.mean(np.abs(res))
    ss_res = np.sum(res ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2_local = 1 - ss_res / ss_tot if ss_tot else float('nan')
    return {'MSE': mse_local, 'MAE': mae_local, 'R2': r2_local}


def main():
    print("scikit-learn available:", SKLEARN_AVAILABLE)
    print("matplotlib available:", PLOT_AVAILABLE)

    df = load_or_synthesize(DATA_PATH)
    df = df.sort_values('Month')
    X = df[['Month']].values
    y = df['AvgTempC'].values
    X_train, X_test, y_train, y_test = manual_train_test_split(X, y, test_size=0.25)

    model, slope, intercept = train_linear_regression(X_train, y_train)
    print(f"Trained model: slope={slope:.4f}, intercept={intercept:.4f}")

    y_pred = model.predict(X_test)
    metrics = evaluate_regression(y_test, y_pred)

    print("\nMetrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if not math.isnan(v) else f"  {k}: NaN")

    params = {'slope': slope, 'intercept': intercept}
    with open(OUTPUT_DIR / 'linear_model_params.json', 'w', encoding='utf-8') as f:
        json.dump(params, f, indent=2)
    print("Saved model parameters to outputs/linear_model_params.json")

    if PLOT_AVAILABLE:
        months_line = np.arange(1, 13).reshape(-1, 1)
        preds_line = model.predict(months_line)
        plt.figure(figsize=(8, 4))
        plt.scatter(X_train, y_train, color='blue', label='Train')
        plt.scatter(X_test, y_test, color='orange', label='Test')
        plt.plot(months_line, preds_line, color='red', linewidth=2, label='Regression Line')
        plt.title('Monthly Average Temperature - Linear Regression')
        plt.xlabel('Month')
        plt.ylabel('Average Temperature (°C)')
        plt.xticks(range(1, 13))
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'regression_plot.png', dpi=120)
        print("Saved plot to outputs/regression_plot.png")
    else:
        print("matplotlib not installed; skipping plot.")

    # Lightweight tests
    assert set(metrics.keys()) == {'MSE','MAE','R2'}
    r2 = metrics['R2']
    assert (-1 <= r2 <= 1) or math.isnan(r2)
    assert len(y_pred) == len(y_test)
    print("All sanity tests passed.")


if __name__ == '__main__':
    main()
