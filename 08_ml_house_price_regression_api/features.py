import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class PropertyFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        df["rooms_per_sqft"] = df["bedrooms"] / (df["sqft"] / 1000.0 + 1e-5)
        df["is_renovated"] = (df["year_renovated"] > df["year_built"]).astype(int)
        df["property_age"] = 2026 - df["year_built"]
        return df
