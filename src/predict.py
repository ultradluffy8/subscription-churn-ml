import argparse
import json
import os
import sys

import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODEL_PATH = "models/churn_pipeline.joblib"
META_PATH = "models/model_meta.json"


def load_artifacts(model_path=MODEL_PATH, meta_path=META_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"{model_path} not found. Run `python src/train.py` first.")
    model = joblib.load(model_path)
    threshold = 0.275
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
            threshold = float(meta["threshold_eval_test"]["optimal_threshold_oof"])
    return model, threshold


def score_dataframe(df, model, threshold):
    probs = model.predict_proba(df)[:, 1]
    out = pd.DataFrame({"churn_probability": probs.round(4)})
    if "customer_id" in df.columns:
        out.insert(0, "customer_id", df["customer_id"].values)
    out["risk_tier"] = pd.cut(
        probs,
        bins=[-0.01, threshold, 0.55, 1.01],
        labels=["Low", "Medium (Target)", "High (Priority)"],
    )
    out["trigger_retention_offer"] = probs >= threshold
    return out


def main():
    parser = argparse.ArgumentParser(description="Score subscription accounts for churn risk.")
    parser.add_argument("--input", type=str, help="Path to CSV of customer records")
    parser.add_argument("--output", type=str, default=None, help="Optional output CSV path")
    args = parser.parse_args()

    model, threshold = load_artifacts()

    if args.input:
        df = pd.read_csv(args.input)
        scored = score_dataframe(df, model, threshold)
        if args.output:
            scored.to_csv(args.output, index=False)
            print(f"Wrote {len(scored):,} predictions to {args.output}")
        else:
            print(scored.head(15).to_string(index=False))
    else:
        sample = pd.DataFrame([{
            "customer_id": "DEMO-001",
            "plan_tier": "Pro",
            "contract_type": "Month-to-Month",
            "payment_method": "Invoice",
            "acquisition_channel": "Paid Search",
            "tenure_months": 4,
            "monthly_charges": 159.0,
            "logins_prev_30d": 24,
            "logins_last_30d": 7,
            "avg_session_min": 8.5,
            "features_used": 3,
            "support_tickets_90d": 4,
            "days_since_last_login": 23,
            "failed_payments_6m": 1,
            "nps_score": 4.0,
        }])
        scored = score_dataframe(sample, model, threshold)
        print(f"Using OOF-optimized threshold: {threshold:.3f}\n")
        print(scored.to_string(index=False))


if __name__ == "__main__":
    main()
