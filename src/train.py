import json
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.features import FeatureEngineer, build_preprocessor

DATA_PATH = "data/subscriptions.csv"
MODEL_PATH = "models/churn_pipeline.joblib"
META_PATH = "models/model_meta.json"
FIG_DIR = "figures"

OFFER_COST = 40.0
SAVE_RATE = 0.35
RETAINED_LTV = 420.0


def expected_campaign_profit(y_true, y_prob, threshold, offer_cost=OFFER_COST, save_rate=SAVE_RATE, ltv=RETAINED_LTV):
    targeted = (y_prob >= threshold).astype(int)
    tp = int(((targeted == 1) & (y_true == 1)).sum())
    fp = int(((targeted == 1) & (y_true == 0)).sum())
    n_targeted = tp + fp
    gross_saved = tp * save_rate * ltv
    total_cost = n_targeted * offer_cost
    return gross_saved - total_cost, tp, fp, n_targeted


def find_optimal_threshold(y_true, y_prob):
    thresholds = np.linspace(0.05, 0.85, 161)
    profits = [expected_campaign_profit(y_true, y_prob, t)[0] for t in thresholds]
    best_idx = int(np.argmax(profits))
    return float(thresholds[best_idx]), thresholds, np.array(profits)


def build_candidate_models():
    return {
        "v1_logreg_baseline": Pipeline([
            ("prep", build_preprocessor(use_engineered=False, scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ]),
        "v2_logreg_fe": Pipeline([
            ("fe", FeatureEngineer()),
            ("prep", build_preprocessor(use_engineered=True, scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ]),
        "v3_rf_balanced": Pipeline([
            ("fe", FeatureEngineer()),
            ("prep", build_preprocessor(use_engineered=True, scale_numeric=False)),
            ("clf", RandomForestClassifier(
                n_estimators=250,
                max_depth=10,
                min_samples_leaf=12,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )),
        ]),
        "v4_histgb_tuned": Pipeline([
            ("fe", FeatureEngineer()),
            ("prep", build_preprocessor(use_engineered=True, scale_numeric=False)),
            ("clf", HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.035,
                max_leaf_nodes=15,
                min_samples_leaf=45,
                l2_regularization=3.0,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=15,
                random_state=42,
            )),
        ]),
    }


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"{DATA_PATH} not found. Run `python scripts/make_dataset.py` first.")

    os.makedirs("models", exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    sns.set_theme(style="whitegrid")

    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["customer_id", "churned"])
    y = df["churned"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = build_candidate_models()

    results = []
    fitted_models = {}
    oof_probs = {}
    test_probs = {}

    for name, pipe in candidates.items():
        oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        pipe.fit(X_train, y_train)
        prob_test = pipe.predict_proba(X_test)[:, 1]

        fitted_models[name] = pipe
        oof_probs[name] = oof
        test_probs[name] = prob_test

        results.append({
            "model": name,
            "cv_roc_auc": round(float(roc_auc_score(y_train, oof)), 4),
            "cv_pr_auc": round(float(average_precision_score(y_train, oof)), 4),
            "cv_brier": round(float(brier_score_loss(y_train, oof)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, prob_test)), 4),
            "test_pr_auc": round(float(average_precision_score(y_test, prob_test)), 4),
            "test_brier": round(float(brier_score_loss(y_test, prob_test)), 4),
        })

    results_df = pd.DataFrame(results)
    print("=== Model Iteration Results ===")
    print(results_df.to_string(index=False))

    best_name = results_df.sort_values("cv_pr_auc", ascending=False).iloc[0]["model"]
    best_pipe = fitted_models[best_name]
    best_oof = oof_probs[best_name]
    best_test = test_probs[best_name]

    opt_threshold, thr_grid, _ = find_optimal_threshold(y_train, best_oof)
    analytical_breakeven = OFFER_COST / (SAVE_RATE * RETAINED_LTV)

    test_profits_curve = np.array([expected_campaign_profit(y_test, best_test, t)[0] for t in thr_grid])
    prof_opt, tp_opt, fp_opt, targ_opt = expected_campaign_profit(y_test, best_test, opt_threshold)
    prof_def, tp_def, fp_def, targ_def = expected_campaign_profit(y_test, best_test, 0.50)
    prof_all, tp_all, fp_all, targ_all = expected_campaign_profit(y_test, best_test, 0.0)

    preds_opt = (best_test >= opt_threshold).astype(int)
    preds_def = (best_test >= 0.50).astype(int)

    print(f"\nSelected model: {best_name}")
    print(f"Analytical break-even threshold: {analytical_breakeven:.3f} | OOF optimal threshold: {opt_threshold:.3f}")
    print(f"Test set (n={len(y_test):,}, churners={int(y_test.sum())}):")
    print(
        f"  Default 0.50 -> targeted={targ_def}, precision={precision_score(y_test, preds_def):.3f}, "
        f"recall={recall_score(y_test, preds_def):.3f}, net profit=${prof_def:,.0f}"
    )
    print(
        f"  Optimal {opt_threshold:.2f} -> targeted={targ_opt}, precision={precision_score(y_test, preds_opt):.3f}, "
        f"recall={recall_score(y_test, preds_opt):.3f}, net profit=${prof_opt:,.0f}"
    )
    print(f"  Target all   -> targeted={targ_all}, net profit=${prof_all:,.0f}")

    perm = permutation_importance(
        best_pipe, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42, n_jobs=-1
    )
    imp_df = (
        pd.DataFrame({
            "feature": X_test.columns,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        })
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    joblib.dump(best_pipe, MODEL_PATH)

    meta = {
        "selected_model": best_name,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "churn_rate_pct": round(float(y.mean() * 100), 2),
        "iterations": results,
        "unit_economics": {
            "offer_cost": OFFER_COST,
            "save_rate": SAVE_RATE,
            "retained_ltv": RETAINED_LTV,
            "analytical_breakeven_threshold": round(float(analytical_breakeven), 4),
        },
        "threshold_eval_test": {
            "optimal_threshold_oof": round(opt_threshold, 4),
            "optimal": {
                "targeted": targ_opt,
                "tp": tp_opt,
                "fp": fp_opt,
                "precision": round(float(precision_score(y_test, preds_opt)), 4),
                "recall": round(float(recall_score(y_test, preds_opt)), 4),
                "f1": round(float(f1_score(y_test, preds_opt)), 4),
                "net_profit": round(float(prof_opt), 2),
            },
            "default_050": {
                "targeted": targ_def,
                "tp": tp_def,
                "fp": fp_def,
                "precision": round(float(precision_score(y_test, preds_def)), 4),
                "recall": round(float(recall_score(y_test, preds_def)), 4),
                "f1": round(float(f1_score(y_test, preds_def)), 4),
                "net_profit": round(float(prof_def), 2),
            },
            "target_all": {
                "targeted": targ_all,
                "net_profit": round(float(prof_all), 2),
            },
        },
        "top_features_perm_auc": imp_df.head(8).to_dict(orient="records"),
    }

    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    palette = {
        "v1_logreg_baseline": "#718096",
        "v2_logreg_fe": "#3182ce",
        "v3_rf_balanced": "#dd6b20",
        "v4_histgb_tuned": "#1a365d",
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for name, probs in test_probs.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        prec, rec, _ = precision_recall_curve(y_test, probs)
        roc_v = roc_auc_score(y_test, probs)
        pr_v = average_precision_score(y_test, probs)
        lw = 2.4 if name == best_name else 1.5
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_v:.3f})", color=palette[name], lw=lw)
        axes[1].plot(rec, prec, label=f"{name} (AP={pr_v:.3f})", color=palette[name], lw=lw)

    axes[0].plot([0, 1], [0, 1], "--", color="#a0aec0", lw=1)
    axes[0].set_title("Test ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")

    base_rate = y_test.mean()
    axes[1].axhline(base_rate, ls="--", color="#a0aec0", lw=1, label=f"Baseline ({base_rate:.2f})")
    axes[1].set_title("Test Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper right")

    for ax in axes:
        sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "roc_pr_curves.png"), dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.plot(thr_grid, test_profits_curve / 1000.0, color="#1a365d", lw=2.2, label="Test Expected Net Profit")
    ax.axvline(opt_threshold, color="#2f855a", ls="--", lw=1.8,
               label=f"OOF Optimal ({opt_threshold:.2f}) -> ${prof_opt:,.0f}")
    ax.axvline(0.50, color="#c53030", ls=":", lw=1.8,
               label=f"Default (0.50) -> ${prof_def:,.0f}")
    ax.axhline(0, color="#718096", lw=0.9)
    ax.set_xlabel("Churn Probability Threshold")
    ax.set_ylabel("Expected Net Profit ($ Thousands, Test Set)")
    ax.set_title("Retention Campaign Profit vs. Probability Cutoff")
    ax.legend(frameon=False, loc="lower left")
    sns.despine()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "threshold_profit_curve.png"), dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ax.plot([0, 1], [0, 1], "--", color="#a0aec0", lw=1, label="Perfectly calibrated")
    for name in ["v2_logreg_fe", "v3_rf_balanced", "v4_histgb_tuned"]:
        frac_pos, mean_pred = calibration_curve(y_test, test_probs[name], n_bins=10, strategy="quantile")
        brier = brier_score_loss(y_test, test_probs[name])
        ax.plot(mean_pred, frac_pos, marker="o", ms=4.5, color=palette[name],
                label=f"{name} (Brier={brier:.4f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Churn Fraction")
    ax.set_title("Probability Calibration (Test Set)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    sns.despine()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "calibration_curve.png"), dpi=150)
    plt.close()

    top10 = imp_df.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.barh(top10["feature"], top10["importance_mean"], xerr=top10["importance_std"],
            color="#2b6cb0", capsize=3)
    ax.set_xlabel("Mean ROC-AUC Drop When Permuted (Test Set)")
    ax.set_title(f"Top Drivers of Churn Risk ({best_name})")
    sns.despine()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "feature_importance.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
