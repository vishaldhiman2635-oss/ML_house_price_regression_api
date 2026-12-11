from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from features import PropertyFeatureEngineer


def make_synthetic_housing(n: int = 2000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sqft = rng.integers(650, 4200, size=n)
    bedrooms = np.clip((sqft // 650) + rng.integers(-1, 2, size=n), 1, 7)
    bathrooms = np.round(bedrooms * 0.75 + rng.uniform(0, 0.5, size=n), 1)
    year_built = rng.integers(1955, 2025, size=n)
    year_renovated = np.where(rng.random(n) < 0.3, rng.integers(2010, 2026, size=n), year_built)
    neighborhood = rng.choice(["Downtown", "Suburb", "Waterfront", "Midtown"], size=n, p=[0.25, 0.4, 0.15, 0.2])
    transit_km = np.round(rng.exponential(2.5, size=n), 2)

    base = {"Downtown": 320, "Waterfront": 390, "Midtown": 280, "Suburb": 210}
    ppsf = np.array([base[loc] for loc in neighborhood])
    price = (
        sqft * ppsf
        + bedrooms * 14000
        - (2026 - year_built) * 900
        - transit_km * 8500
        + rng.normal(0, 25000, size=n)
    )
    return pd.DataFrame({
        "sqft": sqft,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "year_built": year_built,
        "year_renovated": year_renovated,
        "neighborhood": neighborhood,
        "transit_km": transit_km,
        "price": np.maximum(85000, np.round(price, -2)),
    })


def main():
    df = make_synthetic_housing()
    X = df.drop(columns=["price"])
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    num_cols = ["sqft", "bedrooms", "bathrooms", "year_built", "year_renovated", "transit_km", "rooms_per_sqft", "is_renovated", "property_age"]
    cat_cols = ["neighborhood"]

    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])

    models = {
        "ridge": Ridge(alpha=10.0),
        "random_forest": RandomForestRegressor(n_estimators=180, random_state=42, n_jobs=-1),
        "hist_gb": HistGradientBoostingRegressor(max_iter=200, random_state=42),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    best_pipe, best_rmse, best_name = None, float("inf"), ""

    for name, est in models.items():
        pipe = Pipeline([("fe", PropertyFeatureEngineer()), ("prep", prep), ("reg", est)])
        cv_rmse = -cross_val_score(pipe, X_train, y_train, cv=kf, scoring="neg_root_mean_squared_error").mean()
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        rmse = root_mean_squared_error(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        print(f"[{name}] CV_RMSE=${cv_rmse:,.0f} | Test_RMSE=${rmse:,.0f} | MAE=${mae:,.0f} | R2={r2:.4f}")
        if rmse < best_rmse:
            best_rmse, best_pipe, best_name = rmse, pipe, name

    Path("artifacts").mkdir(exist_ok=True)
    joblib.dump(best_pipe, "artifacts/house_price_model.joblib")
    print(f"Saved best regressor: {best_name}")


if __name__ == "__main__":
    main()
