import os
import sys
import unittest

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.features import FeatureEngineer


def sample_records():
    return pd.DataFrame([
        {
            "plan_tier": "Pro",
            "contract_type": "Month-to-Month",
            "payment_method": "Invoice",
            "acquisition_channel": "Paid Search",
            "tenure_months": 3,
            "monthly_charges": 149.0,
            "logins_prev_30d": 25,
            "logins_last_30d": 6,
            "avg_session_min": 7.5,
            "features_used": 3,
            "support_tickets_90d": 4,
            "days_since_last_login": 24,
            "failed_payments_6m": 2,
            "nps_score": 4.0,
        },
        {
            "plan_tier": "Standard",
            "contract_type": "Two-Year",
            "payment_method": "Auto-Debit",
            "acquisition_channel": "Referral",
            "tenure_months": 36,
            "monthly_charges": 69.0,
            "logins_prev_30d": 18,
            "logins_last_30d": 20,
            "avg_session_min": 21.0,
            "features_used": 7,
            "support_tickets_90d": 0,
            "days_since_last_login": 2,
            "failed_payments_6m": 0,
            "nps_score": 9.0,
        },
    ])


class TestChurnPipeline(unittest.TestCase):
    def test_feature_engineer_creates_expected_columns(self):
        fe = FeatureEngineer()
        out = fe.transform(sample_records())
        for col in [
            "usage_ratio",
            "usage_delta",
            "spend_per_login",
            "tickets_per_month",
            "nps_missing",
            "high_friction_flag",
            "billing_risk_flag",
        ]:
            self.assertIn(col, out.columns)

        self.assertEqual(out.loc[0, "high_friction_flag"], 1)
        self.assertEqual(out.loc[0, "billing_risk_flag"], 1)
        self.assertEqual(out.loc[1, "high_friction_flag"], 0)
        self.assertEqual(out.loc[1, "billing_risk_flag"], 0)

    def test_feature_engineer_handles_zero_logins_without_inf(self):
        df = sample_records()
        df.loc[0, "logins_prev_30d"] = 0
        df.loc[0, "logins_last_30d"] = 0
        out = FeatureEngineer().transform(df)
        self.assertTrue(np.isfinite(out["usage_ratio"]).all())
        self.assertTrue(np.isfinite(out["spend_per_login"]).all())

    def test_trained_pipeline_handles_nulls_and_unseen_categories(self):
        model_path = os.path.join(ROOT, "models", "churn_pipeline.joblib")
        if not os.path.exists(model_path):
            self.skipTest("Model artifact not trained yet.")

        pipe = joblib.load(model_path)
        df = sample_records()
        df.loc[0, "nps_score"] = np.nan
        df.loc[0, "avg_session_min"] = np.nan
        df.loc[0, "payment_method"] = "Wire Transfer"  # unseen category

        probs = pipe.predict_proba(df)[:, 1]
        self.assertEqual(len(probs), 2)
        self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())
        # High-risk profile should score higher than healthy two-year account
        self.assertGreater(probs[0], probs[1])


if __name__ == "__main__":
    unittest.main()
