"""Core ML allocator. Costs are illustrative and are not live cloud-provider prices."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

FEATURES = ["cpu_now", "memory_now", "requests", "hour", "trend"]
TARGETS = ["future_cpu", "future_memory"]
CPU_RATE = 0.035       # illustrative units per vCPU-hour
MEMORY_RATE = 0.012    # illustrative units per GB-hour

def make_dataset(rows=1600, seed=42):
    """Create reproducible synthetic workload history for a classroom demo."""
    if not isinstance(rows, int) or rows < 100:
        raise ValueError("rows must be an integer of at least 100")
    rng = np.random.default_rng(seed)
    hour = rng.integers(0, 24, rows)
    cpu = np.clip(25 + 18*np.sin((hour-7)*np.pi/12) + rng.normal(0, 12, rows), 2, 95)
    memory = np.clip(30 + 0.48*cpu + rng.normal(0, 8, rows), 5, 98)
    requests = np.clip((cpu*22 + rng.normal(0, 180, rows)), 0, 5000)
    trend = rng.choice([-1, 0, 1], rows, p=[0.2, 0.55, 0.25])
    future_cpu = np.clip(cpu + trend*8 + requests/1800 + rng.normal(0, 5, rows), 0, 100)
    future_memory = np.clip(memory + trend*5 + requests/2500 + rng.normal(0, 4, rows), 0, 100)
    return pd.DataFrame({
        "cpu_now": cpu, "memory_now": memory, "requests": requests,
        "hour": hour, "trend": trend,
        "future_cpu": future_cpu, "future_memory": future_memory
    })

def train_and_evaluate(data):
    """Train on a held-out split and report prediction quality."""
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("Training data must be a non-empty pandas DataFrame")
    missing = [c for c in FEATURES + TARGETS if c not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    if data[FEATURES + TARGETS].isnull().any().any():
        raise ValueError("Dataset contains missing values; clean it before training")
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGETS], test_size=0.2, random_state=42
    )
    model = MultiOutputRegressor(RandomForestRegressor(
        n_estimators=120, max_depth=10, random_state=42, n_jobs=-1
    ))
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    cpu_mae = mean_absolute_error(y_test["future_cpu"], pred[:, 0])
    mem_mae = mean_absolute_error(y_test["future_memory"], pred[:, 1])
    cpu_rmse = np.sqrt(mean_squared_error(y_test["future_cpu"], pred[:, 0]))
    cpu_r2 = r2_score(y_test["future_cpu"], pred[:, 0])

    # Naive baseline: assume next demand equals current demand.
    base_cpu_mae = mean_absolute_error(y_test["future_cpu"], x_test["cpu_now"])
    base_mem_mae = mean_absolute_error(y_test["future_memory"], x_test["memory_now"])
    comparison = pd.DataFrame([
        {"Method": "Random Forest ML", "CPU MAE (%)": cpu_mae, "Memory MAE (%)": mem_mae},
        {"Method": "Naive current-usage baseline", "CPU MAE (%)": base_cpu_mae, "Memory MAE (%)": base_mem_mae},
    ])
    return {
        "model": model,
        "metrics": {"cpu_mae": cpu_mae, "memory_mae": mem_mae,
                    "cpu_rmse": cpu_rmse, "cpu_r2": cpu_r2},
        "comparison": comparison
    }

def recommend_allocation(model, cpu_now, memory_now, requests, hour, trend, budget):
    """Predict demand and recommend a small, cost-aware simulated VM size."""
    vals = [cpu_now, memory_now, requests, hour, trend, budget]
    if not all(np.isfinite(float(v)) for v in vals):
        raise ValueError("All inputs must be finite numbers")
    if not 0 <= cpu_now <= 100:
        raise ValueError("CPU usage must be between 0 and 100")
    if not 0 <= memory_now <= 100:
        raise ValueError("Memory usage must be between 0 and 100")
    if not 0 <= requests <= 10000:
        raise ValueError("Requests per minute must be between 0 and 10,000")
    if not 0 <= hour <= 23:
        raise ValueError("Hour must be between 0 and 23")
    if trend not in (-1, 0, 1):
        raise ValueError("Trend must be -1 (decreasing), 0 (stable), or 1 (increasing)")
    if budget <= 0:
        raise ValueError("Budget must be greater than zero")
    x = pd.DataFrame([[cpu_now, memory_now, requests, hour, trend]], columns=FEATURES)
    predicted = np.clip(model.predict(x)[0], 0, 100)
    # Capacity targets keep expected utilization below ~70% for headroom.
    vcpu = max(1, int(np.ceil(predicted[0] / 70 * 2)))
    memory_gb = max(1, int(np.ceil(predicted[1] / 70 * 4)))
    cost = vcpu*CPU_RATE + memory_gb*MEMORY_RATE
    explanation = "Capacity includes headroom to reduce overload risk."
    if cost > budget:
        explanation = ("Warning: minimum recommended configuration exceeds the budget. "
                       "Do not blindly reduce capacity; review workload or budget.")
    return {"predicted_cpu": float(predicted[0]), "predicted_memory": float(predicted[1]),
            "vcpu": vcpu, "memory_gb": memory_gb, "cost": float(cost),
            "explanation": explanation}
