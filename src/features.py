import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_NUMERIC_COLS = [
    "tenure_months",
    "monthly_charges",
    "logins_prev_30d",
    "logins_last_30d",
    "avg_session_min",
    "features_used",
    "support_tickets_90d",
    "days_since_last_login",
    "failed_payments_6m",
    "nps_score",
]

ENGINEERED_NUMERIC_COLS = [
    "usage_ratio",
    "usage_delta",
    "spend_per_login",
    "tickets_per_month",
    "nps_missing",
    "high_friction_flag",
    "billing_risk_flag",
]

CATEGORICAL_COLS = [
    "plan_tier",
    "contract_type",
    "payment_method",
    "acquisition_channel",
]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        prev_logins = np.maximum(df["logins_prev_30d"].astype(float), 1.0)
        curr_logins = np.maximum(df["logins_last_30d"].astype(float), 1.0)

        df["usage_ratio"] = df["logins_last_30d"].astype(float) / prev_logins
        df["usage_delta"] = df["logins_last_30d"].astype(float) - df["logins_prev_30d"].astype(float)
        df["spend_per_login"] = df["monthly_charges"].astype(float) / curr_logins
        df["tickets_per_month"] = df["support_tickets_90d"].astype(float) / 3.0
        df["nps_missing"] = df["nps_score"].isna().astype(int)
        df["high_friction_flag"] = (
            (df["support_tickets_90d"] >= 3) & (df["usage_ratio"] < 0.6)
        ).astype(int)
        df["billing_risk_flag"] = (
            (df["failed_payments_6m"] >= 1) & (df["contract_type"] == "Month-to-Month")
        ).astype(int)
        return df


def build_preprocessor(use_engineered=True, scale_numeric=True):
    num_cols = RAW_NUMERIC_COLS + (ENGINEERED_NUMERIC_COLS if use_engineered else [])

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", cat_pipe, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )
