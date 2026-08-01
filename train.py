import os
import numpy as np
import pandas as pd
import joblib
from datasets import load_dataset
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

print("Loading dataset...")
ds = load_dataset("gvlassis/california_housing")
df = ds["train"].to_pandas()

print("Checking data quality...")
print(df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())

X = df.drop(columns=["MedHouseVal"])
y = df["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Running randomized hyperparameter search...")
param_grid = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", None],
}

rf_search = RandomizedSearchCV(
    RandomForestRegressor(random_state=42, n_jobs=-1),
    param_distributions=param_grid,
    n_iter=20,
    cv=3,
    scoring="r2",
    random_state=42,
    n_jobs=-1,
    verbose=1,
)

rf_search.fit(X_train, y_train)

print("Best params:", rf_search.best_params_)
print("Best CV R2:", rf_search.best_score_)

best_rf = rf_search.best_estimator_
y_pred_best = best_rf.predict(X_test)

mae = mean_absolute_error(y_test, y_pred_best)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_best))
r2 = r2_score(y_test, y_pred_best)

print(f"Test MAE: {mae:.3f}")
print(f"Test RMSE: {rmse:.3f}")
print(f"Test R2: {r2:.3f}")

os.makedirs("/app/output", exist_ok=True)
joblib.dump(best_rf, "/app/output/california_housing_rf.joblib")
print("Model saved to /app/output/california_housing_rf.joblib")
