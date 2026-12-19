# Subscription Churn Prediction & Retention Threshold Optimization

End-to-end scikit-learn modeling pipeline for predicting SaaS subscription churn across 15,000 accounts (22.68% churn rate), paired with probability calibration checks and business-cost threshold optimization.

Rather than stopping at ROC-AUC or using a default 0.50 cutoff, the project treats churn prediction as a retention budget allocation problem: deciding *which* accounts generate positive expected net value when targeted with a retention offer.

## Model Progression

All preprocessing (`SimpleImputer`, `OneHotEncoder`, `StandardScaler`) and custom behavioral feature engineering (`src/features.py`) run inside a scikit-learn `Pipeline` so CV folds have zero leakage. Models were evaluated with 5-fold stratified CV on 12,000 accounts and tested once on a held-out 3,000-account split.

| Iteration | Description | CV ROC-AUC | CV PR-AUC | CV Brier | Test ROC-AUC | Test PR-AUC | Test Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1_logreg_baseline` | Raw features + Logistic Regression | 0.8616 | 0.7082 | 0.1113 | 0.8697 | 0.7043 | 0.1098 |
| `v2_logreg_fe` | + Engineered usage & risk ratios | 0.8674 | 0.7216 | 0.1082 | 0.8786 | 0.7244 | 0.1059 |
| `v3_rf_balanced` | Random Forest (`class_weight='balanced'`) | 0.8635 | 0.7125 | 0.1345 | 0.8763 | 0.7178 | 0.1339 |
| `v4_histgb_tuned` | Tuned HistGradientBoosting (early stopping) | 0.8666 | 0.7220 | 0.1083 | 0.8799 | 0.7303 | 0.1049 |

![ROC and Precision-Recall Curves](figures/roc_pr_curves.png)

Two practical takeaways showed up across iterations:
- Adding behavioral ratios (`usage_ratio`, `spend_per_login`, `nps_missing`, plus ticket/billing interaction flags) gave the single biggest jump in CV PR-AUC (+0.0134 from `v1` to `v2`).
- Balancing class weights on the Random Forest (`v3`) pushed Brier score from ~0.108 up to 0.134 because upweighting minority examples inflates predicted probabilities. Since downstream ROI thresholding depends on well-calibrated probabilities, `v4_histgb_tuned` was selected—it led on both PR-AUC (0.7303 test) and calibration (0.1049 Brier).

![Calibration Curve](figures/calibration_curve.png)

## Threshold Optimization & Retention Economics

Assuming a $40 retention offer cost per targeted account, a 35% save rate on true churners, and $420 in retained 6-month LTV per saved customer, the analytical break-even churn probability is:

$$p^* = \frac{\text{Offer Cost}}{\text{Save Rate} \times \text{Retained LTV}} = \frac{40}{0.35 \times 420} \approx 0.272$$

Sweeping thresholds strictly on **training out-of-fold probabilities** (never peeking at the test set) picked **0.275**—almost identical to the theoretical break-even point, confirming the model's calibration.

Evaluated on the held-out 3,000-account test set (680 actual churners):

| Policy | Accounts Targeted | Precision | Recall | Test Expected Net Profit |
| :--- | :---: | :---: | :---: | :---: |
| Target everyone (`p >= 0.00`) | 3,000 | 22.7% | 100.0% | -$20,040 |
| Default cutoff (`p >= 0.50`) | 500 | 75.4% | 55.4% | $35,419 |
| OOF-optimized cutoff (`p >= 0.275`) | 866 | 58.2% | 74.1% | $39,448 |

Moving from the default 0.50 cutoff to 0.275 lifts net retention profit by **$4,029 (+11.4%)** on the 3,000-account test split (~**$20,145** scaled across the full 15,000-customer base).

![Threshold Profit Curve](figures/threshold_profit_curve.png)

## Top Risk Drivers

Permutation importance on the held-out test set shows churn risk is driven primarily by recent engagement drop-off (`logins_last_30d`, `days_since_last_login`), contract flexibility (`contract_type`), payment friction (`failed_payments_6m`), tenure, and support ticket volume.

![Permutation Feature Importance](figures/feature_importance.png)

## Caveats & Limitations

- The dataset is synthetically generated (`scripts/make_dataset.py`) with realistic missingness (~18% missing NPS scores, ~3.5% missing session duration) and nonlinear churn effects (onboarding cliff, annual renewal windows, low-adoption Pro accounts). Anyone can reproduce the exact numbers locally without external credentials.
- Expected profit assumes a uniform save rate (35%) and fixed retained LTV ($420). In production, uplift modeling (estimating *persuadables* vs. *sure things* and *lost causes*) would refine targeting further so offers aren't spent on churners who would leave regardless.

## Repo Layout

```text
.
├── scripts/make_dataset.py   # generates reproducible 15k-row subscription dataset
├── src/
│   ├── features.py           # custom FeatureEngineer + ColumnTransformer builder
│   ├── train.py              # 4-iteration CV training, OOF threshold tuning, charts
│   └── predict.py            # CLI batch/single-record risk scorer
├── app/app.py                # Streamlit interactive risk & ROI calculator
├── tests/test_pipeline.py    # unit tests for feature transforms & null/unseen safety
├── notebooks/modeling.ipynb  # interactive walkthrough with saved outputs
├── models/model_meta.json    # recorded metrics, threshold, and economics config
└── figures/                  # saved evaluation plots
```

## Running Locally

```bash
python -m venv venv
source venv/Scripts/activate    # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

# 1. Generate data, train all 4 iterations, and save model + plots
python scripts/make_dataset.py
python src/train.py

# 2. Run unit tests
python -m unittest discover -s tests -v

# 3. Score a sample account via CLI or launch the Streamlit app
python src/predict.py
streamlit run app/app.py
```
