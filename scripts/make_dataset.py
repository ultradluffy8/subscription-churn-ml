import os
import numpy as np
import pandas as pd


def generate_churn_data(output_path="data/subscriptions.csv", n_samples=15000, seed=42):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    rng = np.random.default_rng(seed)

    plan_tier = rng.choice(["Basic", "Standard", "Pro"], size=n_samples, p=[0.44, 0.38, 0.18])
    contract_type = rng.choice(
        ["Month-to-Month", "Annual", "Two-Year"], size=n_samples, p=[0.56, 0.30, 0.14]
    )
    payment_method = rng.choice(
        ["Credit Card", "Auto-Debit", "Invoice", "UPI / Wallet"],
        size=n_samples,
        p=[0.40, 0.28, 0.14, 0.18],
    )
    acquisition_channel = rng.choice(
        ["Organic", "Paid Search", "Referral", "Partner"],
        size=n_samples,
        p=[0.38, 0.32, 0.18, 0.12],
    )

    tenure_months = np.where(
        contract_type == "Month-to-Month",
        rng.integers(1, 30, size=n_samples),
        np.where(
            contract_type == "Annual",
            rng.integers(3, 48, size=n_samples),
            rng.integers(6, 60, size=n_samples),
        ),
    )

    base_price = np.where(plan_tier == "Basic", 29.0, np.where(plan_tier == "Standard", 69.0, 139.0))
    addons = rng.choice([0.0, 10.0, 20.0, 35.0], size=n_samples, p=[0.50, 0.25, 0.15, 0.10])
    monthly_charges = np.round(base_price + addons + rng.normal(0, 3.5, size=n_samples), 2)
    monthly_charges = np.clip(monthly_charges, 19.0, 210.0)

    baseline_logins = np.where(plan_tier == "Basic", 11, np.where(plan_tier == "Standard", 18, 26))
    logins_prev_30d = np.clip(rng.poisson(lam=baseline_logins), 1, 80)

    disengaged = rng.random(n_samples) < 0.26
    usage_multiplier = np.where(
        disengaged,
        rng.uniform(0.10, 0.65, size=n_samples),
        rng.uniform(0.80, 1.25, size=n_samples),
    )
    logins_last_30d = np.clip(np.round(logins_prev_30d * usage_multiplier).astype(int), 0, 90)

    avg_session_min = np.round(
        np.clip(rng.gamma(shape=3.2, scale=4.8, size=n_samples) * np.where(disengaged, 0.65, 1.0), 1.5, 65.0),
        1,
    )
    features_used = np.clip(
        rng.integers(1, 5, size=n_samples) + np.where(plan_tier == "Pro", 3, np.where(plan_tier == "Standard", 1, 0)),
        1,
        10,
    )
    support_tickets_90d = rng.poisson(lam=np.where(disengaged, 2.3, 0.7))
    days_since_last_login = np.where(
        disengaged,
        rng.integers(8, 45, size=n_samples),
        rng.integers(0, 14, size=n_samples),
    )
    failed_payments_6m = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.77, 0.14, 0.06, 0.03])
    nps_score = np.clip(
        np.round(rng.normal(loc=np.where(disengaged, 5.4, 8.1), scale=1.6)).astype(int),
        0,
        10,
    )

    usage_ratio = logins_last_30d / np.maximum(logins_prev_30d, 1)
    spend_per_login = monthly_charges / np.maximum(logins_last_30d, 1)

    # Nonlinear real-world SaaS churn mechanics:
    # - Onboarding cliff (tenure <= 3) and annual renewal window (months 11-12, 23-24)
    # - Pro accounts with low feature adoption churn sharply ("shelfware risk")
    # - Sharp inactivity cliff beyond 21 days without login
    onboarding_cliff = ((tenure_months <= 3) & (features_used <= 2)).astype(float)
    renewal_window = (
        ((contract_type == "Annual") & (tenure_months % 12 == 0))
        | ((contract_type == "Two-Year") & (tenure_months % 24 == 0))
    ).astype(float)
    pro_shelfware = ((plan_tier == "Pro") & (features_used <= 4) & (usage_ratio < 0.75)).astype(float)
    inactive_cliff = (days_since_last_login >= 21).astype(float)
    ticket_usage_interaction = ((support_tickets_90d >= 3) & (usage_ratio < 0.55)).astype(float)
    billing_m2m_interaction = ((failed_payments_6m >= 1) & (contract_type == "Month-to-Month")).astype(float)
    detractor_inactivity = ((nps_score <= 5) & (days_since_last_login >= 14)).astype(float)

    logit = (
        -2.75
        + np.where(contract_type == "Month-to-Month", 0.85, np.where(contract_type == "Annual", -0.35, -0.90))
        + np.where(payment_method == "Invoice", 0.25, np.where(payment_method == "Auto-Debit", -0.25, 0.0))
        - 0.028 * tenure_months
        + 1.35 * onboarding_cliff
        + 1.50 * renewal_window
        + 1.75 * pro_shelfware
        + 1.20 * inactive_cliff
        + 1.45 * np.maximum(0.0, 0.70 - usage_ratio)
        + 0.30 * np.minimum(support_tickets_90d, 6)
        + 0.45 * failed_payments_6m
        + 1.25 * ticket_usage_interaction
        + 0.95 * billing_m2m_interaction
        + 1.15 * detractor_inactivity
        + 0.015 * np.minimum(spend_per_login, 40.0)
        - 0.12 * (nps_score - 6.5)
        + rng.normal(0, 0.40, size=n_samples)
    )

    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    churned = (rng.random(n_samples) < churn_prob).astype(int)

    df = pd.DataFrame({
        "customer_id": [f"CUST-{i:06d}" for i in range(1, n_samples + 1)],
        "plan_tier": plan_tier,
        "contract_type": contract_type,
        "payment_method": payment_method,
        "acquisition_channel": acquisition_channel,
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "logins_prev_30d": logins_prev_30d,
        "logins_last_30d": logins_last_30d,
        "avg_session_min": avg_session_min,
        "features_used": features_used,
        "support_tickets_90d": support_tickets_90d,
        "days_since_last_login": days_since_last_login,
        "failed_payments_6m": failed_payments_6m,
        "nps_score": nps_score.astype(float),
        "churned": churned,
    })

    df.loc[rng.random(n_samples) < 0.18, "nps_score"] = np.nan
    df.loc[rng.random(n_samples) < 0.035, "avg_session_min"] = np.nan
    df.loc[rng.random(n_samples) < 0.02, "payment_method"] = None

    df.to_csv(output_path, index=False)
    print(f"Saved {output_path}: {len(df):,} rows | churn rate = {df['churned'].mean() * 100:.2f}%")


if __name__ == "__main__":
    generate_churn_data()
