"""Assignment 2: Linear Regression on India Monthly Temperatures

Data: temperatures.csv (wide format: YEAR,JAN,FEB,...,DEC,...)
Requirements:
 a. Apply Linear Regression to predict month-wise temperature (mean temperature per month across years).
 b. Assess performance using MSE, MAE, R2.
 c. Visualize regression (scatter + regression line).

Process:
 1. Load wide CSV.
 2. Melt to long format (Year, MonthIndex, TempC).
 3. Aggregate mean TempC per MonthIndex across all years.
 4. Split months into train/test (e.g., 75/25) for demonstration.
 5. Train linear regression model (sklearn if available, else manual OLS).
 6. Evaluate MSE, MAE, R2.
 7. Save metrics JSON and regression plot.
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
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    PLOT_AVAILABLE = True
except ImportError:
    PLOT_AVAILABLE = False

DATA_FILE = Path(__file__).parent / 'temperatures.csv'
OUTPUT_DIR = Path(__file__).parent / 'outputs'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42

MONTH_COLS = ['JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC']


def load_wide(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_csv(path)
    missing = [m for m in MONTH_COLS if m not in df.columns]
    if missing:
        raise ValueError(f"Missing month columns: {missing}")
    return df


def wide_to_monthly_mean(df: pd.DataFrame) -> pd.DataFrame:
    long_df = df.melt(id_vars=[c for c in df.columns if c not in MONTH_COLS],
                      value_vars=MONTH_COLS,
                      var_name='MonthAbbrev', value_name='TempC')
    month_index_map = {m:i+1 for i,m in enumerate(MONTH_COLS)}
    long_df['Month'] = long_df['MonthAbbrev'].map(month_index_map)
    monthly_mean = long_df.groupby('Month', as_index=False)['TempC'].mean().sort_values('Month')
    return monthly_mean  # columns: Month, TempC


def manual_train_test_split(X: np.ndarray, y: np.ndarray, test_size: float=0.25, seed: int=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X))
    rng.shuffle(idx)
    split = int(len(idx)*(1-test_size))
    tr_idx, te_idx = idx[:split], idx[split:]
    return X[tr_idx], X[te_idx], y[tr_idx], y[te_idx]


def train_linear(X: np.ndarray, y: np.ndarray):
    if SKLEARN_AVAILABLE:
        model = LinearRegression()
        model.fit(X, y)
        return model, float(model.coef_[0]), float(model.intercept_)
    # Manual OLS for single feature
    x = X.flatten(); yv = y
    xm, ym = x.mean(), yv.mean()
    num = ((x - xm)*(yv - ym)).sum()
    den = ((x - xm)**2).sum()
    slope = num/den
    intercept = ym - slope*xm
    class ManualModel:
        def __init__(self,a,b): self.a=a; self.b=b
        def predict(self, Xin): return self.a*Xin.flatten() + self.b
    return ManualModel(slope, intercept), float(slope), float(intercept)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    if SKLEARN_AVAILABLE:
        return {
            'MSE': mean_squared_error(y_true, y_pred),
            'MAE': mean_absolute_error(y_true, y_pred),
            'R2': r2_score(y_true, y_pred)
        }
    resid = y_true - y_pred
    mse = np.mean(resid**2)
    mae = np.mean(np.abs(resid))
    ss_res = np.sum(resid**2)
    ss_tot = np.sum((y_true - y_true.mean())**2)
    r2 = 1 - ss_res/ss_tot if ss_tot else float('nan')
    return {'MSE': mse, 'MAE': mae, 'R2': r2}


def save_metrics(metrics: dict, path: Path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)


def main():
    print("=== Assignment 2: Linear Regression on Monthly Temperatures ===")
    print(f"scikit-learn available: {SKLEARN_AVAILABLE}")
    print(f"matplotlib available: {PLOT_AVAILABLE}")

    wide_df = load_wide(DATA_FILE)
    monthly = wide_to_monthly_mean(wide_df)
    print("Monthly mean dataset (first rows):")
    print(monthly.head())

    X = monthly[['Month']].values  # (12,1)
    y = monthly['TempC'].values    # (12,)

    X_train, X_test, y_train, y_test = manual_train_test_split(X, y, test_size=0.25)
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    model, slope, intercept = train_linear(X_train, y_train)
    print(f"Model slope={slope:.4f}, intercept={intercept:.4f}")

    y_pred = model.predict(X_test)
    metrics = evaluate(y_test, y_pred)

    print("\nMetrics:")
    for k,v in metrics.items():
        if math.isnan(v):
            print(f"  {k}: NaN")
        else:
            print(f"  {k}: {v:.4f}")

    save_metrics(metrics, OUTPUT_DIR / 'regression_metrics.json')
    print("Saved metrics to outputs/regression_metrics.json")

    # Visualization
    if PLOT_AVAILABLE:
        months_line = np.arange(1,13).reshape(-1,1)
        line_pred = model.predict(months_line)
        plt.figure(figsize=(8,4))
        plt.scatter(X_train, y_train, label='Train', color='blue')
        plt.scatter(X_test, y_test, label='Test', color='orange')
        plt.plot(months_line, line_pred, color='red', linewidth=2, label='Regression line')
        plt.title('India Monthly Mean Temperature - Linear Regression')
        plt.xlabel('Month (1-12)')
        plt.ylabel('Temperature (°C)')
        plt.xticks(range(1,13))
        plt.legend()
        plt.tight_layout()
        plot_path = OUTPUT_DIR / 'regression_line.png'
        plt.savefig(plot_path, dpi=120)
        print(f"Saved plot to {plot_path}")
    else:
        print("matplotlib not installed; skipping plot.")

    # Sanity tests
    assert set(metrics.keys()) == {'MSE','MAE','R2'}
    assert len(y_pred) == len(y_test)
    r2_val = metrics['R2']
    assert (-1 <= r2_val <= 1) or math.isnan(r2_val)
    print("Sanity checks passed.")

    print("\nExecution complete.")

if __name__ == '__main__':
    main()
